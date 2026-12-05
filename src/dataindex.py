#!/usr/bin/env python3
"""
Build the frame index that FCalibNet's dataloader trains from.

The index is a list of camera/LiDAR frame pairs. Each entry carries the file
paths, the ground-truth LiDAR->camera transform, the camera projection matrix,
the LiDAR range-projection parameters, a train/val/test split and a seeded
random de-calibration. No images or projections are generated here: the
dataloader builds the training sample from the raw files at run time.

Supported datasets (one or more per run):
    kitti     KITTI odometry      <root>/sequences/XX/{velodyne,image_2,calib.txt}
    nuscenes  nuScenes            <root>/<version>/*.json + samples/ sweeps/
    lyft      Lyft Level 5        <root>/<version>/*.json + images/ lidar/ (or train_images/ train_lidar/)
    waymo     Waymo Open (v1)     <root>/**/*.tfrecord   (frames are extracted to disk)

Paths in the index are stored relative to a data root (--data-root, default
$FCALIB_DATA_ROOT, else the folder that holds all the dataset folders). The
dataloader joins them with $FCALIB_DATA_ROOT at load time, so one index works on
the host, in Docker and in Apptainer (both mount the datasets at /datasets) as
long as the layout under the data root is the same.

Examples:
    # on the host: data root is /mnt/data, entries look like kitti/sequences/00/...
    python dataindex.py -d kitti -p /mnt/data/kitti -d nuscenes -p /mnt/data/nuscenes \
                        --test-scenes kitti/00 --anglim 20 --translim 0.1

    # in the container (FCALIB_DATA_ROOT=/datasets): -p is relative to the data root
    python src/dataprep/src/dataindex.py -d kitti -p kitti -d nuscenes -p nuscenes

Entries in each split are de-calibrated by a random rotation (each Euler angle
uniform in +-anglim degrees) and translation (each axis uniform in +-translim
metres), drawn from a seeded generator so the index is reproducible.

Temporal offsets (KITTI only, --max-frame-offset N): besides the image taken
with the scan, each LiDAR frame i is also paired with --offsets-per-frame
images j picked at random from frames i-N .. i+N (j != i). The ground-truth
transform of such a pair carries the motion between the two frames, from the
ground-truth poses in <kitti>/poses/XX.txt (left camera cam0 poses, one 3x4 per
frame, in the cam0 frame of frame 0):

    alignTransMat = inv(pose_j) @ pose_i @ Tr      (LiDAR at i -> cam0 at j)

Only sequences 00-10 ship poses; the others keep the offset-0 pairing only.
Entries record 'frame' (the LiDAR frame), 'imageFrame' and 'frameOffset'.

    python dataindex.py -d kitti -p kitti --max-frame-offset 5 --offsets-per-frame 3
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
DEFAULT_OUT = os.path.join(REPO_ROOT, 'data', 'dataIndex.json')

DATASETS = ('kitti', 'nuscenes', 'lyft', 'waymo')
SPLITS = ('train', 'val', 'test')

# Range-projection parameters of each dataset's LiDAR (degrees, metres).
# None means the sensor varies across the fleet and is estimated from the data.
LIDAR_PARAMS = {
    'kitti':    dict(fovUp=3.0,  fovDown=-24.8, maxRange=80.0),   # Velodyne HDL-64E
    'nuscenes': dict(fovUp=10.0, fovDown=-30.0, maxRange=70.0),   # Velodyne HDL-32E
    'waymo':    dict(fovUp=2.4,  fovDown=-17.6, maxRange=75.0),   # Waymo top LiDAR
    'lyft':     None,
}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def quat_to_rot(q):
    """Rotation matrix from a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def make_tf(translation, rotation_wxyz):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(rotation_wxyz)
    T[:3, 3] = translation
    return T


def inv_tf(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def random_decalibration(rng, anglim_deg, translim_m):
    """Random SE(3) with each Euler angle in +-anglim and each axis in +-translim."""
    ax, ay, az = np.deg2rad(rng.uniform(-anglim_deg, anglim_deg, 3))
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = rng.uniform(-translim_m, translim_m, 3)
    return T


def projection_from_intrinsics(K):
    P = np.zeros((3, 4))
    P[:3, :3] = K
    return P


def make_entry(dataset, scene, frame, image, lidar, dims, Tr, P, split=None, image_frame=None):
    entry = {
        'dataset': dataset,
        'scene': f'{dataset}/{scene}',
        'frame': str(frame),               # LiDAR frame
        'imageFrame': str(frame if image_frame is None else image_frame),
        'frameOffset': 0 if image_frame is None else int(image_frame) - int(frame),
        'leftImageFP': image,
        'pointCldFP': lidar,
        'ptCldDims': dims,                 # float32 values per point in the LiDAR file
        'alignTransMat': Tr.tolist(),      # ground truth LiDAR -> camera
        'leftProjMat': P.tolist(),         # camera projection (3x4)
    }
    if split:
        entry['split'] = split
    return entry


# --------------------------------------------------------------------------- #
# KITTI odometry
# --------------------------------------------------------------------------- #
def read_kitti_calib(path):
    calib = {}
    with open(path) as f:
        for line in f:
            if ':' in line:
                key, val = line.split(':', 1)
                calib[key.strip()] = np.array(val.split(), dtype=float)
    return calib


def read_kitti_poses(path):
    """4x4 cam0 poses (cam0 at frame k -> cam0 at frame 0), one per frame."""
    rows = np.loadtxt(path, dtype=float).reshape(-1, 12)
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :4] = rows.reshape(-1, 3, 4)
    return poses


def find_kitti_poses_dir(root, seq_root):
    for d in (os.path.join(root, 'poses'), os.path.join(os.path.dirname(seq_root), 'poses')):
        if os.path.isdir(d):
            return d
    return None


def pick_offsets(fid, n_frames, has_image, args, rng):
    """Frame offsets for LiDAR frame fid: 0 plus up to offsets_per_frame random ones in +-max_frame_offset."""
    i = int(fid)
    candidates = [o for o in range(-args.max_frame_offset, args.max_frame_offset + 1)
                  if o != 0 and 0 <= i + o < n_frames and has_image(i + o)]
    k = len(candidates) if args.offsets_per_frame <= 0 else min(args.offsets_per_frame, len(candidates))
    chosen = rng.choice(candidates, size=k, replace=False) if k else []
    return [0] + sorted(int(o) for o in chosen)


def index_kitti(root, args, stats):
    seq_root = os.path.join(root, 'sequences') if os.path.isdir(os.path.join(root, 'sequences')) else root
    poses_dir = find_kitti_poses_dir(root, seq_root) if args.max_frame_offset > 0 else None
    if args.max_frame_offset > 0 and poses_dir is None:
        log(f'  kitti: no poses/ folder next to {seq_root}; temporal offsets disabled')
    offset_rng = np.random.default_rng([args.seed, 1])     # separate stream: splits and de-calibrations stay as without offsets
    for seq in sorted(os.listdir(seq_root)):
        seq_dir = os.path.join(seq_root, seq)
        calib_fp = os.path.join(seq_dir, 'calib.txt')
        velo_dir = os.path.join(seq_dir, 'velodyne')
        img_dir = os.path.join(seq_dir, 'image_2')
        if not (os.path.isfile(calib_fp) and os.path.isdir(velo_dir) and os.path.isdir(img_dir)):
            log(f'  kitti: skipping {seq_dir} (needs calib.txt, velodyne/ and image_2/)')
            continue

        calib = read_kitti_calib(calib_fp)
        tr_key = next((k for k in ('Tr', 'Tr_velo_to_cam') if k in calib), None)
        if tr_key is None or 'P2' not in calib:
            sys.exit(f'kitti: {calib_fp} has no LiDAR->camera transform (Tr) or no P2.\n'
                     f'  The calib.txt files shipped inside data_odometry_color.zip / data_odometry_gray.zip only\n'
                     f'  hold P0-P3. Unpack data_odometry_calib.zip over them (unzip -o data_odometry_calib.zip).')
        P = calib['P2'].reshape(3, 4)
        Tr = np.eye(4)
        Tr[:3, :4] = calib[tr_key].reshape(3, 4)    # velodyne -> rectified cam0; P2 maps cam0 -> image_2

        poses = None
        pose_fp = os.path.join(poses_dir, seq + '.txt') if poses_dir else None
        if pose_fp and os.path.isfile(pose_fp):
            poses = read_kitti_poses(pose_fp)
        elif poses_dir:
            stats['sequences without poses (offset 0 only)'] += 1

        width = len(next((f for f in os.listdir(img_dir) if f.endswith('.png')), '000000.png')) - 4
        image_fp = lambda k: os.path.join(img_dir, f'{k:0{width}d}.png')

        for fname in sorted(os.listdir(velo_dir)):
            if not fname.endswith('.bin'):
                continue
            fid = fname[:-4]
            img_fp = os.path.join(img_dir, fid + '.png')
            if not os.path.isfile(img_fp):
                stats['missing files'] += 1
                continue
            lidar_fp = os.path.join(velo_dir, fname)
            yield make_entry('kitti', seq, fid, img_fp, lidar_fp, 4, Tr, P)

            if poses is None:
                continue
            if int(fid) >= len(poses):
                stats['frames without a pose'] += 1
                continue
            i = int(fid)
            for o in pick_offsets(fid, len(poses), lambda k: os.path.isfile(image_fp(k)), args, offset_rng)[1:]:
                j = i + o
                # LiDAR at frame i -> cam0 at frame i -> world (cam0 at frame 0) -> cam0 at frame j
                Tr_ij = inv_tf(poses[j]) @ poses[i] @ Tr
                yield make_entry('kitti', seq, fid, image_fp(j), lidar_fp, 4, Tr_ij, P,
                                 image_frame=f'{j:0{width}d}')


# --------------------------------------------------------------------------- #
# nuScenes and Lyft Level 5 (same table schema)
# --------------------------------------------------------------------------- #
def load_table(table_dir, name):
    with open(os.path.join(table_dir, name + '.json')) as f:
        return json.load(f)


def resolve_file(root, filename):
    """Find a sample_data file. Lyft ships images/ and lidar/ as train_images/ and train_lidar/."""
    candidates = [os.path.join(root, filename)]
    head, _, tail = filename.partition('/')
    for prefix in ('train_', 'test_'):
        candidates.append(os.path.join(root, prefix + head, tail))
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def index_nuscenes_format(dataset, root, version, lidar_channel, cam_channel, stats):
    table_dir = os.path.join(root, version)
    if not os.path.isdir(table_dir):
        sys.exit(f'{dataset}: table folder {table_dir} not found (set --{dataset}-version)')

    log(f'  {dataset}: loading tables from {table_dir}')
    sensors = {s['token']: s['channel'] for s in load_table(table_dir, 'sensor')}
    calibs = {c['token']: c for c in load_table(table_dir, 'calibrated_sensor')}
    poses = {p['token']: p for p in load_table(table_dir, 'ego_pose')}
    scenes = {s['token']: s['name'] for s in load_table(table_dir, 'scene')}
    samples = load_table(table_dir, 'sample')

    keyframes = {}
    for sd in load_table(table_dir, 'sample_data'):
        if not sd.get('is_key_frame', False):
            continue
        channel = sensors[calibs[sd['calibrated_sensor_token']]['sensor_token']]
        if channel in (lidar_channel, cam_channel):
            keyframes[(sd['sample_token'], channel)] = sd

    for sample in samples:
        lid = keyframes.get((sample['token'], lidar_channel))
        cam = keyframes.get((sample['token'], cam_channel))
        if lid is None or cam is None:
            stats['missing sensors'] += 1
            continue
        lidar_fp = resolve_file(root, lid['filename'])
        img_fp = resolve_file(root, cam['filename'])
        if lidar_fp is None or img_fp is None:
            stats['missing files'] += 1
            continue

        cs_lid = calibs[lid['calibrated_sensor_token']]
        cs_cam = calibs[cam['calibrated_sensor_token']]
        # LiDAR and camera fire at slightly different times, so go through the
        # global frame using each sensor's own ego pose.
        Tr = (inv_tf(make_tf(cs_cam['translation'], cs_cam['rotation']))
              @ inv_tf(make_tf(**_pose(poses[cam['ego_pose_token']])))
              @ make_tf(**_pose(poses[lid['ego_pose_token']]))
              @ make_tf(cs_lid['translation'], cs_lid['rotation']))
        P = projection_from_intrinsics(np.array(cs_cam['camera_intrinsic']))

        yield make_entry(dataset, scenes[sample['scene_token']], sample['token'],
                         img_fp, lidar_fp, 5, Tr, P)


def _pose(p):
    return dict(translation=p['translation'], rotation_wxyz=p['rotation'])


# --------------------------------------------------------------------------- #
# Waymo Open Dataset (v1 TFRecords)
# --------------------------------------------------------------------------- #
WAYMO_FOLDER_SPLITS = {'training': 'train', 'validation': 'val', 'testing': 'test'}

# Waymo camera frame (x forward, y left, z up) -> optical frame (x right, y down, z forward)
WAYMO_TO_OPTICAL = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)


def index_waymo(root, args, stats):
    try:
        import tensorflow as tf
        from waymo_open_dataset import dataset_pb2
        from waymo_open_dataset.utils import frame_utils
    except ImportError:
        sys.exit('waymo: needs the tensorflow and waymo-open-dataset packages '
                 '(pip install waymo-open-dataset-tf-2-12-0)')

    # Extracted frames live under the data root so their index paths stay relative
    extract_root = args.waymo_extract_dir or os.path.join(args.data_root, 'waymo_extracted')
    records = sorted(glob.glob(os.path.join(root, '**', '*.tfrecord'), recursive=True))
    if not records:
        sys.exit(f'waymo: no .tfrecord files under {root}')
    log(f'  waymo: {len(records)} segments, extracting frames to {extract_root}')

    FRONT = dataset_pb2.CameraName.FRONT
    TOP = dataset_pb2.LaserName.TOP

    for rec in records:
        segment = os.path.splitext(os.path.basename(rec))[0]
        split = next((WAYMO_FOLDER_SPLITS[p] for p in rec.split(os.sep) if p in WAYMO_FOLDER_SPLITS), None)
        seg_dir = os.path.join(extract_root, segment)
        os.makedirs(os.path.join(seg_dir, 'lidar'), exist_ok=True)
        os.makedirs(os.path.join(seg_dir, 'image'), exist_ok=True)

        for i, raw in enumerate(tf.data.TFRecordDataset(rec, compression_type='')):
            frame = dataset_pb2.Frame()
            frame.ParseFromString(bytearray(raw.numpy()))

            cam_cal = next(c for c in frame.context.camera_calibrations if c.name == FRONT)
            laser_cal = next(c for c in frame.context.laser_calibrations if c.name == TOP)
            T_cam2veh = np.array(cam_cal.extrinsic.transform).reshape(4, 4)
            T_lid2veh = np.array(laser_cal.extrinsic.transform).reshape(4, 4)
            fu, fv, cu, cv = cam_cal.intrinsic[:4]
            P = projection_from_intrinsics(np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]]))
            Tr = WAYMO_TO_OPTICAL @ inv_tf(T_cam2veh) @ T_lid2veh

            lidar_fp = os.path.join(seg_dir, 'lidar', f'{i:06d}.bin')
            img_fp = os.path.join(seg_dir, 'image', f'{i:06d}.jpg')

            if args.overwrite or not os.path.isfile(lidar_fp):
                parsed = frame_utils.parse_range_image_and_camera_projection(frame)
                range_images, cam_proj, top_pose = parsed[0], parsed[1], parsed[-1]
                clouds = frame_utils.convert_range_image_to_point_cloud(
                    frame, range_images, cam_proj, top_pose, ri_index=0, keep_polar_features=True)
                order = [c.name for c in sorted(frame.context.laser_calibrations, key=lambda c: c.name)]
                pts = clouds[order.index(TOP)]      # columns: range, intensity, elongation, x, y, z
                xyz_veh = np.hstack([pts[:, 3:6], np.ones((len(pts), 1))])
                xyz_lid = (inv_tf(T_lid2veh) @ xyz_veh.T).T[:, :3]   # range projection needs sensor-centred points
                np.hstack([xyz_lid, pts[:, 1:2]]).astype(np.float32).tofile(lidar_fp)

            if args.overwrite or not os.path.isfile(img_fp):
                image = next(im for im in frame.images if im.name == FRONT)
                with open(img_fp, 'wb') as f:
                    f.write(image.image)

            yield make_entry('waymo', segment, i, img_fp, lidar_fp, 4, Tr, P, split=split)


# --------------------------------------------------------------------------- #
# LiDAR parameters, splits, de-calibration
# --------------------------------------------------------------------------- #
def estimate_lidar_params(entries, n=20):
    """Vertical field of view and range from a sample of scans (for mixed-sensor fleets)."""
    picks = entries[:: max(1, len(entries) // n)][:n]
    pitch, rng = [], []
    for e in picks:
        pts = np.fromfile(e['pointCldFP'], dtype=np.float32).reshape(-1, e['ptCldDims'])[:, :3]
        r = np.linalg.norm(pts, axis=1)
        pts, r = pts[r > 0], r[r > 0]
        pitch.append(np.degrees(np.arcsin(pts[:, 2] / r)))
        rng.append(r)
    pitch, rng = np.concatenate(pitch), np.concatenate(rng)
    return dict(fovUp=round(float(np.percentile(pitch, 99.5)), 1),
                fovDown=round(float(np.percentile(pitch, 0.5)), 1),
                maxRange=round(float(np.percentile(rng, 99.5)), 1))


def matches(scene, names):
    return scene in names or scene.split('/', 1)[1] in names


def assign_splits(entries, args, rng):
    """Assign whole scenes to splits so neighbouring frames never straddle train and test."""
    scenes = sorted({e['scene'] for e in entries if 'split' not in e})
    test = [s for s in scenes if matches(s, args.test_scenes)]
    val = [s for s in scenes if matches(s, args.val_scenes) and s not in test]
    rest = [s for s in scenes if s not in test and s not in val]
    rng.shuffle(rest)

    # Scenes named on the command line replace the ratio split only for the dataset they belong to
    if len(rest) >= 3:
        if not test:
            k = max(1, round(len(rest) * args.test_ratio))
            test, rest = rest[:k], rest[k:]
        if not val:
            k = max(1, round(len(rest) * args.val_ratio))
            val, rest = rest[:k], rest[k:]
    elif rest and not (test and val):
        log(f'  only {len(scenes)} scene(s): ratio split skipped, unassigned scenes go to train')

    split_of = {**{s: 'train' for s in rest}, **{s: 'val' for s in val}, **{s: 'test' for s in test}}
    for e in entries:
        e.setdefault('split', split_of.get(e['scene'], 'train'))


def resolve_data_root(args):
    """Absolute dataset folders plus the data root that index paths are relative to."""
    data_root = args.data_root
    roots = []
    for p in args.path:
        if os.path.isabs(p):
            roots.append(os.path.normpath(p))
        elif data_root:
            roots.append(os.path.normpath(os.path.join(data_root, p)))
        else:
            roots.append(os.path.abspath(p))
    if not data_root:
        # The folder that holds the dataset folders, e.g. /mnt/data for /mnt/data/kitti
        data_root = os.path.commonpath([os.path.dirname(r) for r in roots])
    data_root = os.path.abspath(data_root)
    for r in roots:
        if os.path.commonpath([r, data_root]) != data_root:
            sys.exit(f'{r} is not inside the data root {data_root}; put all datasets under one folder '
                     'or pass --data-root')
    return data_root, roots


def relative_to_root(entry, data_root):
    for key in ('leftImageFP', 'pointCldFP'):
        rel = os.path.relpath(entry[key], data_root)
        if rel.startswith('..'):
            sys.exit(f'{entry[key]} is outside the data root {data_root} (check --waymo-extract-dir)')
        entry[key] = rel


def build_index(args):
    rng = np.random.default_rng(args.seed)
    samples = []
    summary = {}
    args.data_root, roots = resolve_data_root(args)
    log(f'Data root: {args.data_root} (index paths are relative to it)')

    for dataset, root in zip(args.dataset, roots):
        if not os.path.isdir(root):
            sys.exit(f'{dataset}: path {root} does not exist')
        log(f'Indexing {dataset} at {root}')
        stats = Counter()
        t0 = time.time()

        if dataset == 'kitti':
            entries = list(index_kitti(root, args, stats))
        elif dataset == 'nuscenes':
            entries = list(index_nuscenes_format('nuscenes', root, args.nuscenes_version, 'LIDAR_TOP', 'CAM_FRONT', stats))
        elif dataset == 'lyft':
            entries = list(index_nuscenes_format('lyft', root, args.lyft_version, 'LIDAR_TOP', 'CAM_FRONT', stats))
        else:
            entries = list(index_waymo(root, args, stats))

        if not entries:
            sys.exit(f'{dataset}: no frames found under {root}')

        lidar = LIDAR_PARAMS[dataset] or estimate_lidar_params(entries)
        for e in entries:
            e['lidar'] = lidar

        assign_splits(entries, args, rng)
        for e in entries:
            relative_to_root(e, args.data_root)

        for e in entries:
            for k in range(args.perturbations):
                s = dict(e)
                s['perturbation'] = k
                s['deAlignTransMat'] = random_decalibration(rng, args.anglim, args.translim).tolist()
                samples.append(s)

        counts = Counter(e['split'] for e in entries)
        offset_pairs = sum(e['frameOffset'] != 0 for e in entries)
        summary[dataset] = {
            'path': os.path.relpath(root, args.data_root),
            'frames': len(entries),
            'temporalOffsetPairs': offset_pairs,      # entries whose image is from another frame (included in frames)
            'scenes': {sp: sorted({e['scene'] for e in entries if e['split'] == sp}) for sp in SPLITS},
            'framesPerSplit': {sp: counts.get(sp, 0) for sp in SPLITS},
            'lidar': lidar,
            'skipped': dict(stats),
        }
        log(f'  {len(entries)} frames in {len({e["scene"] for e in entries})} scenes '
            f'({", ".join(f"{sp} {counts.get(sp, 0)}" for sp in SPLITS)}), '
            f'{offset_pairs} with a temporal offset, skipped {dict(stats) or 0}, {time.time() - t0:.1f}s')

    return {
        'meta': {
            'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'dataRoot': args.data_root,        # file paths below are relative to this (override: FCALIB_DATA_ROOT)
            'anglimDeg': args.anglim,
            'translimM': args.translim,
            'perturbationsPerFrame': args.perturbations,
            'maxFrameOffset': args.max_frame_offset,
            'offsetsPerFrame': args.offsets_per_frame,
            'seed': args.seed,
            'datasets': summary,
        },
        'samples': samples,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Build the FCalibNet training index from one or more datasets.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-d', '--dataset', action='append', required=True, choices=DATASETS,
                   help='dataset type; repeat together with -p for several datasets')
    p.add_argument('-p', '--path', action='append', required=True,
                   help='dataset folder, one per -d, in the same order; relative paths are taken '
                        'relative to the data root')
    p.add_argument('--data-root', default=os.environ.get('FCALIB_DATA_ROOT'),
                   help='folder holding the datasets; index paths are stored relative to it '
                        '(default: $FCALIB_DATA_ROOT, else the parent folder of the -p folders)')
    p.add_argument('-o', '--output', default=DEFAULT_OUT, help=f'index file (default: {DEFAULT_OUT})')
    p.add_argument('-a', '--anglim', type=float, default=20.0, help='max de-calibration angle per axis, degrees (default 20)')
    p.add_argument('-l', '--translim', type=float, default=0.1, help='max de-calibration translation per axis, metres (default 0.1)')
    p.add_argument('-k', '--perturbations', type=int, default=1, help='random de-calibrations per frame (default 1)')
    p.add_argument('--max-frame-offset', type=int, default=0,
                   help='KITTI: also pair each scan with images up to this many frames earlier or later, '
                        'using the ground-truth poses (default 0 = off)')
    p.add_argument('--offsets-per-frame', type=int, default=3,
                   help='KITTI: random offset images per scan, on top of the scan\'s own image; '
                        '0 = every offset in range (default 3)')
    p.add_argument('--seed', type=int, default=0, help='random seed for splits and de-calibrations (default 0)')
    p.add_argument('--val-ratio', type=float, default=0.1, help='share of scenes for validation (default 0.1)')
    p.add_argument('--test-ratio', type=float, default=0.1, help='share of scenes for test (default 0.1)')
    p.add_argument('--val-scenes', nargs='+', default=[], help='scenes forced into val, e.g. kitti/08')
    p.add_argument('--test-scenes', nargs='+', default=[], help='scenes forced into test, e.g. kitti/00')
    p.add_argument('--nuscenes-version', default='v1.0-trainval', help='nuScenes table folder (default v1.0-trainval)')
    p.add_argument('--lyft-version', default='train_data', help='Lyft table folder (default train_data)')
    p.add_argument('--waymo-extract-dir', help='where Waymo frames are extracted, inside the data root '
                                               '(default: <data root>/waymo_extracted)')
    p.add_argument('--overwrite', action='store_true', help='re-extract Waymo frames that already exist')
    args = p.parse_args(argv)

    if len(args.dataset) != len(args.path):
        p.error('give one -p/--path for every -d/--dataset')
    if args.perturbations < 1:
        p.error('--perturbations must be at least 1')
    if args.max_frame_offset < 0 or args.offsets_per_frame < 0:
        p.error('--max-frame-offset and --offsets-per-frame must not be negative')
    if args.max_frame_offset > 0 and 'kitti' not in args.dataset:
        log('--max-frame-offset only applies to KITTI; ignored for the other datasets')
    return args


def to_readable_json(obj):
    """Indented JSON, with each innermost list of numbers (a matrix row) kept on one line."""
    text = json.dumps(obj, indent=2)
    return re.sub(r'\[\s+([^\[\]{}"]*?)\s+\]',
                  lambda m: '[' + ', '.join(v.strip() for v in m.group(1).split(',')) + ']', text) + '\n'


def main(argv=None):
    args = parse_args(argv)
    index = build_index(args)

    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        f.write(to_readable_json(index))
    os.replace(tmp, out)

    counts = Counter(s['split'] for s in index['samples'])
    log(f'Wrote {len(index["samples"])} samples to {out} '
        f'({", ".join(f"{sp} {counts.get(sp, 0)}" for sp in SPLITS)})')


if __name__ == '__main__':
    main()
