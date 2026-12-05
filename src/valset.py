#!/usr/bin/env python3
"""
Build the FCalibNet KITTI validation index from the right colour camera (image_3).

The training index (dataindex.py, default <repo>/data/dataIndex.json) pairs each
LiDAR scan with the left colour camera, image_2. This validation set instead
pairs each scan with the right colour camera, image_3, and uses only the KITTI
sequences that are not in the training index's train split (read from its
meta.datasets.kitti.scenes.train). With the default index these are sequences
05 and 10.

For image_3 the projection matrix is P3 from calib.txt. As with P2, P3 maps
rectified cam0 coordinates to pixels; the stereo baseline is in its last column.
So the ground truth LiDAR -> camera transform is the same Tr as for image_2:

    pixel ~ P3 @ Tr @ p_velodyne

Each frame gets --perturbations random de-calibrations, drawn from a seeded
generator. By default they use the training index's anglim/translim. The output
has the same format as dataIndex.json, with every sample in split 'val', so the
dataloader reads it with mode='val'. Paths are relative to the same data root
and KITTI folder that the training index uses, unless --data-root or -p is given.

By default there are no temporal-offset pairs: each image is from the scan's own
frame, so no pose error enters the ground truth.

Examples:
    # on the host (the training index was built in the container with data root /datasets)
    python src/dataprep/src/valset.py --data-root /mnt/external_data

    # in the container (FCALIB_DATA_ROOT=/datasets)
    python src/dataprep/src/valset.py -k 2
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataindex import (LIDAR_PARAMS, REPO_ROOT, log, make_entry, random_decalibration,  # noqa: E402
                       read_kitti_calib, to_readable_json)

DEFAULT_TRAIN_INDEX = os.path.join(REPO_ROOT, 'data', 'dataIndex.json')
DEFAULT_OUT = os.path.join(REPO_ROOT, 'data', 'valIndex.json')
CAMERA = 'image_3'
PROJ_KEY = 'P3'


def load_train_meta(path):
    with open(path) as f:
        index = json.load(f)
    if not isinstance(index, dict) or 'meta' not in index:
        sys.exit(f'{path} has no meta section: rebuild it with dataindex.py')
    meta = index['meta']
    kitti = meta.get('datasets', {}).get('kitti')
    if kitti is None:
        sys.exit(f'{path} holds no KITTI data')
    train_scenes = set(kitti['scenes']['train'])
    if not train_scenes:
        # A training index from samples without a meta scene list: read the scenes from the samples
        train_scenes = {s['scene'] for s in index['samples'] if s['dataset'] == 'kitti' and s['split'] == 'train'}
    return meta, kitti, train_scenes


def index_kitti_right(seq_root, sequences, stats):
    for seq in sequences:
        seq_dir = os.path.join(seq_root, seq)
        calib_fp = os.path.join(seq_dir, 'calib.txt')
        velo_dir = os.path.join(seq_dir, 'velodyne')
        img_dir = os.path.join(seq_dir, CAMERA)
        if not (os.path.isfile(calib_fp) and os.path.isdir(velo_dir) and os.path.isdir(img_dir)):
            log(f'  skipping {seq_dir} (needs calib.txt, velodyne/ and {CAMERA}/)')
            stats['sequences skipped'] += 1
            continue

        calib = read_kitti_calib(calib_fp)
        tr_key = next((k for k in ('Tr', 'Tr_velo_to_cam') if k in calib), None)
        if tr_key is None or PROJ_KEY not in calib:
            sys.exit(f'{calib_fp} has no LiDAR->camera transform (Tr) or no {PROJ_KEY}; '
                     f'unpack data_odometry_calib.zip over the sequences')
        P = calib[PROJ_KEY].reshape(3, 4)
        Tr = np.eye(4)
        Tr[:3, :4] = calib[tr_key].reshape(3, 4)

        n = 0
        for fname in sorted(os.listdir(velo_dir)):
            if not fname.endswith('.bin'):
                continue
            fid = fname[:-4]
            img_fp = os.path.join(img_dir, fid + '.png')
            if not os.path.isfile(img_fp):
                stats['missing files'] += 1
                continue
            entry = make_entry('kitti', seq, fid, img_fp, os.path.join(velo_dir, fname), 4, Tr, P, split='val')
            entry['camera'] = CAMERA
            n += 1
            yield entry
        log(f'  kitti/{seq}: {n} frames')


def build(args):
    meta, kitti, train_scenes = load_train_meta(args.train_index)
    data_root = os.path.abspath(args.data_root or meta['dataRoot'])
    kitti_rel = args.path or kitti['path']
    kitti_root = kitti_rel if os.path.isabs(kitti_rel) else os.path.join(data_root, kitti_rel)
    seq_root = os.path.join(kitti_root, 'sequences') if os.path.isdir(os.path.join(kitti_root, 'sequences')) else kitti_root
    if not os.path.isdir(seq_root):
        sys.exit(f'KITTI sequences folder {seq_root} not found (set --data-root or -p)')

    available = sorted(d for d in os.listdir(seq_root) if os.path.isdir(os.path.join(seq_root, d)))
    unseen = [s for s in available if f'kitti/{s}' not in train_scenes]
    if args.sequences:
        seen = [s for s in args.sequences if f'kitti/{s}' in train_scenes]
        if seen:
            sys.exit(f'sequences {seen} are in the training split of {args.train_index}')
        missing = [s for s in args.sequences if s not in available]
        if missing:
            sys.exit(f'sequences {missing} not found under {seq_root}')
        unseen = args.sequences
    if not unseen:
        sys.exit('every KITTI sequence is in the training split: nothing left for validation')
    log(f'Data root: {data_root}')
    log(f'Validation sequences (not in training): {", ".join(unseen)}  camera: {CAMERA}')

    stats = Counter()
    entries = list(index_kitti_right(seq_root, unseen, stats))
    if not entries:
        sys.exit('no frames found')

    lidar = LIDAR_PARAMS['kitti']
    for e in entries:
        e['lidar'] = lidar
        for key in ('leftImageFP', 'pointCldFP'):
            e[key] = os.path.relpath(e[key], data_root)
            if e[key].startswith('..'):
                sys.exit(f'{e[key]} is outside the data root {data_root}')

    anglim = meta['anglimDeg'] if args.anglim is None else args.anglim
    translim = meta['translimM'] if args.translim is None else args.translim
    rng = np.random.default_rng(args.seed)
    samples = []
    for e in entries:
        for k in range(args.perturbations):
            s = dict(e)
            s['perturbation'] = k
            s['deAlignTransMat'] = random_decalibration(rng, anglim, translim).tolist()
            samples.append(s)

    scenes = sorted({e['scene'] for e in entries})
    return {
        'meta': {
            'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'purpose': 'validation',
            'camera': CAMERA,
            'trainIndex': os.path.relpath(os.path.abspath(args.train_index), REPO_ROOT),
            'dataRoot': data_root,
            'anglimDeg': anglim,
            'translimM': translim,
            'perturbationsPerFrame': args.perturbations,
            'maxFrameOffset': 0,
            'seed': args.seed,
            'datasets': {'kitti': {
                'path': os.path.relpath(kitti_root, data_root),
                'frames': len(entries),
                'temporalOffsetPairs': 0,
                'scenes': {'train': [], 'val': scenes, 'test': []},
                'framesPerSplit': {'train': 0, 'val': len(entries), 'test': 0},
                'lidar': lidar,
                'skipped': dict(stats),
            }},
        },
        'samples': samples,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Build the KITTI image_3 validation index from the sequences the training index does not train on.',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-t', '--train-index', default=DEFAULT_TRAIN_INDEX,
                   help=f'training index built by dataindex.py (default: {DEFAULT_TRAIN_INDEX})')
    p.add_argument('-o', '--output', default=DEFAULT_OUT, help=f'validation index file (default: {DEFAULT_OUT})')
    p.add_argument('--data-root', default=os.environ.get('FCALIB_DATA_ROOT'),
                   help="folder the paths are relative to (default: $FCALIB_DATA_ROOT, else the training index's dataRoot)")
    p.add_argument('-p', '--path', help="KITTI odometry folder, relative to the data root "
                                        "(default: the training index's KITTI path)")
    p.add_argument('-s', '--sequences', nargs='+',
                   help='use only these sequences, e.g. 10 (default: every sequence not in the training split)')
    p.add_argument('-k', '--perturbations', type=int, default=1, help='random de-calibrations per frame (default 1)')
    p.add_argument('-a', '--anglim', type=float, help="max de-calibration angle per axis, degrees (default: the training index's)")
    p.add_argument('-l', '--translim', type=float, help="max de-calibration translation per axis, metres (default: the training index's)")
    p.add_argument('--seed', type=int, default=1, help='random seed for the de-calibrations (default 1)')
    args = p.parse_args(argv)
    if args.perturbations < 1:
        p.error('--perturbations must be at least 1')
    return args


def main(argv=None):
    args = parse_args(argv)
    index = build(args)
    out = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp'
    with open(tmp, 'w') as f:
        f.write(to_readable_json(index))
    os.replace(tmp, out)
    log(f'Wrote {len(index["samples"])} validation samples to {out}')


if __name__ == '__main__':
    main()
