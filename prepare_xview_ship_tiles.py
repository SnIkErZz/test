#!/usr/bin/env python3
"""
prepare_xview_ship_tiles.py
---------------------------
Crop ship-centered tiles from the xView dataset for STAGE 2 HR training.

xView labels are GeoJSON. Ship-related TYPE_IDs we care about:
   17 = Maritime Vessel (parent)
   18 = Motorboat
   19 = Sailboat
   20 = Tugboat
   21 = Barge
   23 = Fishing Vessel  (note: 22 is some non-ship in original)
   24 = Ferry
   25 = Yacht
   26 = Container Ship
   27 = Oil Tanker
   28 = Maritime Vessel (sometimes a separate entry)
(Reference: https://challenge.xviewdataset.org/data-format)

Usage:
    python prepare_xview_ship_tiles.py \
        --images_dir /raw/xview/train_images \
        --labels_json /raw/xview/xView_train.geojson \
        --out_dir /data/stage2/hr_xview \
        --tile_size 512 \
        --padding 64
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SHIP_TYPE_IDS = {17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28}


def load_ship_annotations(labels_json: Path):
    """Group bbox annotations by image_id, filtering for ships only."""
    with open(labels_json) as f:
        gj = json.load(f)
    by_image = defaultdict(list)
    feats = gj['features'] if 'features' in gj else gj
    for feat in feats:
        props = feat.get('properties', feat)
        type_id = int(props['type_id']) if 'type_id' in props else int(props.get('TYPE_ID', -1))
        if type_id not in SHIP_TYPE_IDS:
            continue
        bounds = props.get('bounds_imcoords') or props.get('BOUNDS_IMCOORDS')
        if not bounds:
            continue
        try:
            xmin, ymin, xmax, ymax = [float(x) for x in bounds.split(',')]
        except Exception:
            continue
        img_id = props.get('image_id') or props.get('IMAGE_ID')
        by_image[img_id].append((xmin, ymin, xmax, ymax, type_id))
    return by_image


def crop_tile(img: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray | None:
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
    ap.add_argument('--labels_json', required=True, type=Path)
    ap.add_argument('--out_dir', required=True, type=Path)
    ap.add_argument('--tile_size', type=int, default=512,
                    help='Tile side in pixels @ 0.3m GSD. 512 = 153m on ground.')
    ap.add_argument('--min_ship_px', type=int, default=20,
                    help='Skip ships smaller than this in pixels (likely mislabels).')
    ap.add_argument('--max_per_image', type=int, default=50)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_image = load_ship_annotations(args.labels_json)
    print(f"Images with ships: {len(by_image)}")

    n_tiles = 0
    for img_id, boxes in tqdm(by_image.items(), desc='Cropping'):
        img_path = args.images_dir / f'{img_id}'
        if not img_path.exists():
            # try common alternative naming
            cand = list(args.images_dir.glob(f'*{img_id}*'))
            if not cand:
                continue
            img_path = cand[0]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue

        used = 0
        for (xmin, ymin, xmax, ymax, tid) in boxes:
            ship_w, ship_h = xmax - xmin, ymax - ymin
            if max(ship_w, ship_h) < args.min_ship_px:
                continue
            cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
            tile = crop_tile(img, cx, cy, args.tile_size)
            if tile is None:
                continue
            out = args.out_dir / f'{Path(img_id).stem}_t{tid}_{int(cx)}_{int(cy)}.png'
            cv2.imwrite(str(out), tile)
            n_tiles += 1
            used += 1
            if used >= args.max_per_image:
                break

    print(f'Saved {n_tiles} HR ship tiles to {args.out_dir}')


if __name__ == '__main__':
    main()
