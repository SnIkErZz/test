#!/usr/bin/env python3
"""
prepare_s2ships_chips.py
------------------------
Extract Sentinel-2 ship-centered chips from the S2-SHIPS dataset for STAGE 1
validation (real-domain LR) and discriminator anchoring.

The S2-SHIPS dataset provides:
  - True-color RGB images (.png or .tiff) at ~10m GSD
  - COCO-style annotations with ship segmentation + bboxes

Usage:
    python prepare_s2ships_chips.py \
        --images_dir /raw/s2ships/images \
        --coco_json /raw/s2ships/annotations.json \
        --out_dir /data/stage1/val/lr \
        --chip_size 64
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def load_coco(coco_json: Path):
    with open(coco_json) as f:
        coco = json.load(f)
    images = {im['id']: im for im in coco['images']}
    by_img = defaultdict(list)
    for ann in coco['annotations']:
        by_img[ann['image_id']].append(ann)
    return images, by_img


def crop_chip(img, cx, cy, size):
    h, w = img.shape[:2]
    half = size // 2
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = x0 + size, y0 + size
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images_dir', required=True, type=Path)
    ap.add_argument('--coco_json', required=True, type=Path)
    ap.add_argument('--out_dir', required=True, type=Path)
    ap.add_argument('--chip_size', type=int, default=64,
                    help='Chip side @ 10m GSD. 64 = 640m on ground (covers large ship + sea).')
    ap.add_argument('--min_area_px', type=float, default=2.0,
                    help='Min annotated area in pixels^2.')
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    images, by_img = load_coco(args.coco_json)
    print(f'Loaded {len(images)} S2 images, {sum(len(v) for v in by_img.values())} ship annotations')

    n = 0
    for img_id, anns in tqdm(by_img.items(), desc='Chipping S2-SHIPS'):
        im_info = images[img_id]
        img_path = args.images_dir / im_info['file_name']
        if not img_path.exists():
            cand = list(args.images_dir.glob(f"*{Path(im_info['file_name']).stem}*"))
            if not cand:
                continue
            img_path = cand[0]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        for ann in anns:
            if ann.get('area', 0) < args.min_area_px:
                continue
            x, y, w, h = ann['bbox']
            cx, cy = x + w / 2, y + h / 2
            chip = crop_chip(img, cx, cy, args.chip_size)
            if chip is None:
                continue
            out = args.out_dir / f"s2ships_{img_id}_{int(cx)}_{int(cy)}.png"
            cv2.imwrite(str(out), chip)
            n += 1

    print(f'Saved {n} real Sentinel-2 ship chips to {args.out_dir}')


if __name__ == '__main__':
    main()
