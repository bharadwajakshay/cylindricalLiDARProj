#!/usr/bin/env python3
"""
Visually verify a dataIndex.json built by src/dataindex.py.

Picks a few random frames from every dataset in the index, projects the LiDAR
scan into the camera image with the ground-truth transform (alignTransMat) and
the projection matrix (leftProjMat), and saves the overlays. If a dataset's
calibration is read correctly, the coloured points line up with the edges of
cars, poles and buildings in the image.

With --decalib each overlay also gets a second panel using the stored random
de-calibration, which should look visibly misaligned.

Outputs, in --out (default <repo>/data/verification):
    <dataset>/<scene>_<frame>.png   one overlay per frame
    <dataset>.png                   all overlays of that dataset stacked

Example:
    python tests/verifyIndex.py                      # 4 frames per dataset
    python tests/verifyIndex.py -n 3 --split test --decalib
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
from matplotlib import colormaps

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
DEFAULT_INDEX = os.path.join(REPO_ROOT, 'data', 'dataIndex.json')
DEFAULT_OUT = os.path.join(REPO_ROOT, 'data', 'verification')

MIN_DEPTH = 0.5        # metres in front of the camera
LOW_HIT_RATE = 0.01    # warn when fewer than 1% of the scan lands in the image


def load_points(sample, data_root):
    pts = np.fromfile(os.path.join(data_root, sample['pointCldFP']), dtype=np.float32).reshape(-1, sample.get('ptCldDims', 4))
    return pts[:, :3].astype(np.float64)


def project(points, T, P, width, height, max_range):
    """Project LiDAR points with LiDAR->camera transform T and 3x4 projection P."""
    in_range = np.linalg.norm(points, axis=1) < max_range
    cam = (T[:3, :3] @ points[in_range].T).T + T[:3, 3]
    cam = cam[cam[:, 2] > MIN_DEPTH]
    uvw = (P @ np.hstack([cam, np.ones((len(cam), 1))]).T).T
    uv = uvw[:, :2] / uvw[:, 2:3]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv[inside], cam[inside, 2], inside.sum() / max(1, in_range.sum())


def draw_overlay(image, uv, depth, max_range, title):
    out = image.copy()
    colours = (colormaps['turbo_r'](np.clip(depth / max_range, 0, 1))[:, :3] * 255).astype(np.uint8)
    radius = max(1, round(image.shape[1] / 900))
    for (u, v), c in zip(uv.astype(int), colours):
        cv2.circle(out, (u, v), radius, (int(c[2]), int(c[1]), int(c[0])), -1)    # RGB -> BGR

    scale = image.shape[1] / 1242
    cv2.putText(out, title, (int(10 * scale), int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * scale, (0, 0, 0), max(2, int(4 * scale)), cv2.LINE_AA)
    cv2.putText(out, title, (int(10 * scale), int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * scale, (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    return out


def stack(images, width=1242):
    resized = [cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1]))) for im in images]
    gap = np.full((6, width, 3), 255, np.uint8)
    out = [resized[0]]
    for im in resized[1:]:
        out += [gap, im]
    return np.vstack(out)


def pick_frames(samples, n, split, rng):
    """n random frames per dataset; perturbed copies of one frame count once."""
    frames = defaultdict(dict)
    for s in samples:
        if split and s.get('split') != split:
            continue
        frames[s['dataset']].setdefault((s['scene'], s['frame'], s.get('imageFrame', s['frame'])), s)
    picks = {}
    for dataset, by_frame in sorted(frames.items()):
        keys = list(by_frame)
        chosen = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
        picks[dataset] = [by_frame[keys[i]] for i in sorted(chosen)]
    return picks


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='Render ground-truth LiDAR/camera overlays from a dataIndex.json.',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('-i', '--index', default=DEFAULT_INDEX, help=f'index file (default: {DEFAULT_INDEX})')
    p.add_argument('-o', '--out', default=DEFAULT_OUT, help=f'output folder (default: {DEFAULT_OUT})')
    p.add_argument('-n', '--num', type=int, default=4, help='frames per dataset (default 4)')
    p.add_argument('--split', choices=('train', 'val', 'test'), help='only pick frames from this split')
    p.add_argument('--offset-only', action='store_true', help='only pick pairs whose image is from another frame')
    p.add_argument('--decalib', action='store_true', help='add a panel with the stored random de-calibration')
    p.add_argument('--seed', type=int, help='random seed (default: different every run)')
    p.add_argument('--data-root', default=os.environ.get('FCALIB_DATA_ROOT'),
                   help="folder the index paths are relative to (default: $FCALIB_DATA_ROOT, else the index's dataRoot)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not os.path.isfile(args.index):
        sys.exit(f'Index not found: {args.index} (build it with src/dataindex.py)')
    with open(args.index) as f:
        index = json.load(f)
    samples = index['samples'] if isinstance(index, dict) else index
    data_root = args.data_root or (index.get('meta', {}).get('dataRoot', '') if isinstance(index, dict) else '')

    if args.offset_only:
        samples = [s for s in samples if s.get('frameOffset')]
    picks = pick_frames(samples, args.num, args.split, np.random.default_rng(args.seed))
    if not picks:
        sys.exit('No frames to verify' + (f' in split {args.split}' if args.split else ''))

    problems = 0
    for dataset, chosen in picks.items():
        os.makedirs(os.path.join(args.out, dataset), exist_ok=True)
        panels = []
        for s in chosen:
            label = f'{s["scene"]} {s["frame"]}'
            if s.get('frameOffset'):
                label += f' -> image {s["imageFrame"]} ({s["frameOffset"]:+d})'
            image = cv2.imread(os.path.join(data_root, s['leftImageFP']), cv2.IMREAD_COLOR)
            if image is None or not os.path.isfile(os.path.join(data_root, s['pointCldFP'])):
                print(f'FAIL  {label}: missing image or point cloud under data root {data_root!r}')
                problems += 1
                continue

            h, w = image.shape[:2]
            points = load_points(s, data_root)
            max_range = s.get('lidar', {}).get('maxRange', 80.0)
            T_gt = np.array(s['alignTransMat'])
            P = np.array(s['leftProjMat'])

            uv, depth, hit = project(points, T_gt, P, w, h, max_range)
            overlay = draw_overlay(image, uv, depth, max_range,
                                   f'{dataset} {label}  GT  ({len(uv)} pts)')
            if args.decalib and 'deAlignTransMat' in s:
                T_bad = np.array(s['deAlignTransMat']) @ T_gt
                uv_b, depth_b, _ = project(points, T_bad, P, w, h, max_range)
                bad = draw_overlay(image, uv_b, depth_b, max_range, f'{dataset} {label}  de-calibrated')
                overlay = np.vstack([overlay, np.full((6, w, 3), 255, np.uint8), bad])

            name = f'{s["scene"].split("/", 1)[1]}_{s["frame"]}'
            if s.get('frameOffset'):
                name += f'_img{s["imageFrame"]}'
            name = (name + '.png').replace('/', '_')
            cv2.imwrite(os.path.join(args.out, dataset, name), overlay)
            panels.append(overlay)

            status = 'WARN' if hit < LOW_HIT_RATE else 'ok  '
            problems += status == 'WARN'
            print(f'{status}  {dataset:9s} {label}: {len(uv)} points in image '
                  f'({hit:.1%} of scan){"  <- check calibration" if status == "WARN" else ""}')

        if panels:
            cv2.imwrite(os.path.join(args.out, f'{dataset}.png'), stack(panels))

    print(f'\nOverlays written to {args.out}' + (f'  ({problems} problem(s))' if problems else ''))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
