#!/usr/bin/env python3
"""
degrade_to_sentinel2.py
-----------------------
Convert high-resolution ship imagery (e.g. 1.5-2.5m Airbus/MASATI) into
synthetic Sentinel-2-like LR (10m GSD) for STAGE 1 training pairs.

Physics-informed steps:
  1. Sensor MTF blur (Gaussian sigma matched to S2 ~0.3 MTF @ Nyquist)
  2. Area downsample to target GSD
  3. Atmospheric haze (additive low-frequency offset, small)
  4. Signal-dependent shot noise + Gaussian read noise
  5. 10-bit -> 8-bit quantization
  6. Optional JPEG-2000-like compression artifact (approximated via JPEG)

Usage:
    python degrade_to_sentinel2.py \
        --hr_dir /data/stage1/hr \
        --lr_dir /data/stage1/lr \
        --hr_gsd 2.0 \
        --target_gsd 10.0
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def sensor_mtf_blur(img: np.ndarray, scale: float) -> np.ndarray:
    """Apply Gaussian blur tuned to Sentinel-2 sensor MTF (~0.3 at Nyquist)."""
    # sigma derived empirically: scale * 0.35 matches S2 PSF FWHM well
    sigma = scale * 0.35
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def area_downsample(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    new_h, new_w = max(1, int(round(h / scale))), max(1, int(round(w / scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def add_atmospheric_haze(img: np.ndarray, max_strength: float = 0.08) -> np.ndarray:
    """Add slight low-frequency offset (haze) -- modeled as small additive."""
    strength = np.random.uniform(0.0, max_strength)
    haze = np.random.uniform(0.4, 0.7)  # haze brightness
    out = img.astype(np.float32) / 255.0
    out = out * (1 - strength) + haze * strength
    return np.clip(out * 255.0, 0, 255).astype(np.float32)


def add_shot_and_read_noise(img: np.ndarray) -> np.ndarray:
    """Signal-dependent shot noise + small Gaussian read noise."""
    f = img.astype(np.float32) / 255.0
    # shot noise: stddev proportional to sqrt(signal)
    shot_sigma = np.sqrt(np.clip(f, 1e-6, 1.0)) * np.random.uniform(0.01, 0.04)
    shot = np.random.normal(0, shot_sigma, f.shape).astype(np.float32)
    # read noise (sensor floor)
    read_sigma = np.random.uniform(0.002, 0.008)
    read = np.random.normal(0, read_sigma, f.shape).astype(np.float32)
    out = np.clip(f + shot + read, 0, 1) * 255.0
    return out.astype(np.float32)


def quantize_10bit_to_8bit(img: np.ndarray) -> np.ndarray:
    """S2 native is 12-bit (often delivered as 10-bit-scaled). Round-trip to 8-bit."""
    img = np.clip(img, 0, 255)
    q = np.round(img / 4.0) * 4.0  # 10-bit-like coarse quantization
    return np.clip(q, 0, 255).astype(np.uint8)


def jpeg2k_like_compression(img: np.ndarray) -> np.ndarray:
    """Approximate JPEG-2000 artifact via JPEG with quality 75-95 (cheap proxy)."""
    q = int(np.random.uniform(75, 95))
    _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def degrade(img: np.ndarray, hr_gsd: float, target_gsd: float) -> np.ndarray:
    if target_gsd <= hr_gsd:
        raise ValueError(f"target_gsd ({target_gsd}) must be > hr_gsd ({hr_gsd})")

    scale = target_gsd / hr_gsd

    out = sensor_mtf_blur(img, scale)
    out = area_downsample(out, scale)
    out = add_atmospheric_haze(out)
    out = add_shot_and_read_noise(out)
    out = quantize_10bit_to_8bit(out)
    out = jpeg2k_like_compression(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hr_dir', required=True, type=Path)
    parser.add_argument('--lr_dir', required=True, type=Path)
    parser.add_argument('--hr_gsd', type=float, required=True,
                        help='Source HR GSD in meters (e.g. 2.0 for Airbus, 0.3 for xView)')
    parser.add_argument('--target_gsd', type=float, required=True,
                        help='Target LR GSD in meters (e.g. 10.0 for S2, 2.5 for stage1 HR)')
    parser.add_argument('--exts', default='.png,.jpg,.jpeg,.tif,.tiff')
    args = parser.parse_args()

    args.lr_dir.mkdir(parents=True, exist_ok=True)
    valid_exts = tuple(args.exts.lower().split(','))

    paths = sorted(p for p in args.hr_dir.rglob('*') if p.suffix.lower() in valid_exts)
    print(f"Found {len(paths)} HR images. Scale factor: {args.target_gsd / args.hr_gsd:.2f}x")

    for p in tqdm(paths, desc='Degrading'):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f'! Skipping unreadable {p}')
            continue
        lr = degrade(img, args.hr_gsd, args.target_gsd)
        out_path = args.lr_dir / p.relative_to(args.hr_dir).with_suffix('.png')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), lr)


if __name__ == '__main__':
    main()
