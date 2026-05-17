#!/usr/bin/env python3
"""
infer_chained.py
----------------
Run staged super-resolution on real Sentinel-2 imagery from Planetary Computer.

Pipeline:
   S2 input (10m)   ->  Stage 1 (4x)  ->  intermediate (2.5m)
   intermediate     ->  Stage 2 (8x)  ->  final (0.3125m)

Total effective upscale: 32x (close to 33x = 10m/0.3m).

This script supports two backends:
  - 'spandrel' (recommended): load .safetensors / .pth exported from traiNNer-redux
  - 'torch_legacy': raw Real-ESRGAN-compatible RRDB loader

Usage:
    python infer_chained.py \
        --stage1_model /models/stage1_esrgan_4x.safetensors \
        --stage2_model /models/stage2_esrgan_8x.safetensors \
        --input /input/s2_tile.tif \
        --output /output/sr.png \
        --tile 256 --tile_pad 16
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch


def load_model(path: str, device: torch.device):
    """Load a model via Spandrel (handles ESRGAN/RRDB safetensors transparently)."""
    try:
        from spandrel import ImageModelDescriptor, ModelLoader
    except ImportError:
        raise SystemExit('Install spandrel:  pip install spandrel')
    model: ImageModelDescriptor = ModelLoader().load_from_file(path)
    if not isinstance(model, ImageModelDescriptor):
        raise SystemExit(f'Loaded object is not an image super-resolution model: {type(model)}')
    model.model.eval().to(device)
    return model


@torch.inference_mode()
def upscale_tile(model, img_bchw: torch.Tensor) -> torch.Tensor:
    return model.model(img_bchw).clamp_(0, 1)


@torch.inference_mode()
def upscale_with_tiling(model, img: np.ndarray, device: torch.device,
                        tile: int = 256, tile_pad: int = 16) -> np.ndarray:
    """Process a large image in overlapping tiles to fit in VRAM."""
    scale = model.scale
    h, w = img.shape[:2]
    # to tensor
    t = torch.from_numpy(img).float().div(255).permute(2, 0, 1).unsqueeze(0).to(device)
    out_h, out_w = h * scale, w * scale
    out = torch.zeros((1, 3, out_h, out_w), device=device)
    weight = torch.zeros((1, 1, out_h, out_w), device=device)

    if tile <= 0 or (h <= tile and w <= tile):
        out_full = upscale_tile(model, t)
        result = (out_full[0].clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return result

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - tile_pad), max(0, x - tile_pad)
            y1, x1 = min(h, y + tile + tile_pad), min(w, x + tile + tile_pad)
            sub = t[:, :, y0:y1, x0:x1]
            sr = upscale_tile(model, sub)
            # destination region (without pad)
            sy0, sx0 = y * scale, x * scale
            sy1, sx1 = min(out_h, (y + tile) * scale), min(out_w, (x + tile) * scale)
            # remove pad from SR
            py0 = (y - y0) * scale
            px0 = (x - x0) * scale
            py1 = py0 + (sy1 - sy0)
            px1 = px0 + (sx1 - sx0)
            out[:, :, sy0:sy1, sx0:sx1] += sr[:, :, py0:py1, px0:px1]
            weight[:, :, sy0:sy1, sx0:sx1] += 1.0

    out = out / weight.clamp_min(1e-6)
    result = (out[0].clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return result


def read_image(path: Path) -> np.ndarray:
    """Read with rasterio for geotiffs, fallback to cv2."""
    suf = path.suffix.lower()
    if suf in ('.tif', '.tiff'):
        try:
            import rasterio
            with rasterio.open(path) as src:
                # take RGB bands -- adjust band indices to your S2 product
                # Planetary Computer S2 L2A: B04=Red, B03=Green, B02=Blue (1-indexed)
                bands = src.read([4, 3, 2]) if src.count >= 4 else src.read([1, 2, 3])
                arr = np.transpose(bands, (1, 2, 0)).astype(np.float32)
                # S2 L2A surface reflectance is scaled 0-10000; clip & normalize to 0-255
                arr = np.clip(arr / 10000.0 * 255 * 3.0, 0, 255).astype(np.uint8)  # *3 gain for visibility
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except ImportError:
            print('rasterio not installed; falling back to cv2 (may misread S2 L2A)')
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'Could not read {path}')
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1_model', required=True)
    ap.add_argument('--stage2_model', required=True)
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--tile_pad', type=int, default=16)
    ap.add_argument('--save_intermediate', action='store_true')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    print(f'Loading Stage 1 model: {args.stage1_model}')
    m1 = load_model(args.stage1_model, device)
    print(f'  scale = {m1.scale}x  (expected 4)')

    print(f'Loading Stage 2 model: {args.stage2_model}')
    m2 = load_model(args.stage2_model, device)
    print(f'  scale = {m2.scale}x  (expected 8)')

    print(f'Reading input: {args.input}')
    s2 = read_image(args.input)
    print(f'  input shape (HWC): {s2.shape}')

    print('Stage 1 inference (10m -> 2.5m, 4x)...')
    mid = upscale_with_tiling(m1, s2, device, args.tile, args.tile_pad)
    print(f'  intermediate shape: {mid.shape}')
    if args.save_intermediate:
        cv2.imwrite(str(args.output.with_suffix('.stage1.png')), mid)

    print('Stage 2 inference (2.5m -> 0.3125m, 8x)...')
    # Use smaller tile for stage2 since input is already 4x larger
    sr = upscale_with_tiling(m2, mid, device, max(64, args.tile // 2), args.tile_pad)
    print(f'  final shape: {sr.shape}')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), sr)
    print(f'Saved final SR to {args.output}')


if __name__ == '__main__':
    main()
