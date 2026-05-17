# Ship Super-Resolution Kit: Sentinel-2 (10m) → ~0.3m via staged ESRGAN

This kit trains two ESRGAN models with **traiNNer-redux** that chain together to
upscale Sentinel-2 imagery enough to visually identify ship type and structure.

```
Sentinel-2 (10m) ─[Stage 1: 4x]─→ ~2.5m ─[Stage 2: 8x]─→ ~0.3m
```

## Folder layout

```
ship_sr_kit/
├── configs/
│   ├── stage1_s2_to_2p5m.yml
│   └── stage2_2p5m_to_0p3m.yml
├── scripts/
│   ├── degrade_to_sentinel2.py     # HR -> S2-like LR synthesis
│   ├── prepare_xview_ship_tiles.py # crop ship tiles from xView (HR for stage 2)
│   ├── prepare_s2ships_chips.py    # crop chips from S2-SHIPS (real LR for stage 1 val)
│   ├── fetch_s2_pc.py              # pull a S2 chip from Planetary Computer
│   └── infer_chained.py            # run staged inference on a real S2 image
└── docs/
    └── (this file)
```

## 0. Prerequisites

```bash
# Clone trainer
git clone https://github.com/the-database/traiNNer-redux.git
cd traiNNer-redux
# Linux:
chmod +x install.sh && ./install.sh
# Windows: double-click install.bat
```

Extra tools used by this kit:
```bash
pip install opencv-python tqdm pyproj rasterio rioxarray \
            pystac-client planetary-computer spandrel
```

## 1. Gather raw datasets

| Stage | Role | Dataset | Approx GSD | Link |
|-------|------|---------|-----------|------|
| 1 | HR | Airbus Ship Detection | 1.5m | kaggle.com/c/airbus-ship-detection |
| 1 | HR | MASATI-v2 | ~2m | iuii.ua.es/datasets/masati/ |
| 1 | HR | ShipRSImageNet (filter 2–3m) | mixed | github.com/zzndream/ShipRSImageNet |
| 1 | LR (real, val) | S2-SHIPS | 10m | drive (see Manesis list) |
| 2 | HR | xView | 0.3m | challenge.xviewdataset.org |
| 2 | HR | FGSD (filter ≤0.5m) | 0.12–1.93m | request via paper authors |
| 2 | HR | VHRShips | 0.43m | github.com/radres333/VHRShips |

## 2. Build Stage 1 dataset

```bash
mkdir -p /data/stage1/{hr,lr,val/hr,val/lr}

# Copy your filtered HR ship tiles (Airbus + MASATI + ShipRSImageNet 2-3m) -> /data/stage1/hr

# Synthesize matching S2-like LR
python scripts/degrade_to_sentinel2.py \
    --hr_dir /data/stage1/hr \
    --lr_dir /data/stage1/lr \
    --hr_gsd 2.0 \
    --target_gsd 10.0

# Validation: use REAL Sentinel-2 chips from S2-SHIPS
python scripts/prepare_s2ships_chips.py \
    --images_dir /raw/s2ships/images \
    --coco_json  /raw/s2ships/annotations.json \
    --out_dir    /data/stage1/val/lr \
    --chip_size  64

# Pair real S2 chips with matching HR tiles from your sources for /data/stage1/val/hr
# (Manual step: find Airbus/MASATI tiles in roughly the same scene/region as S2-SHIPS ports.)
```

## 3. Train Stage 1

```bash
cd traiNNer-redux
cp /path/to/ship_sr_kit/configs/stage1_s2_to_2p5m.yml options/train/ESRGAN/

# Download pretrain (saves ~50% training time):
mkdir -p /models/pretrain
wget -P /models/pretrain https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

python train.py --auto_resume -opt options/train/ESRGAN/stage1_s2_to_2p5m.yml
```

Expected training time on 1× RTX 4090: **~24–36 hours** for 200k iters.
Watch tensorboard: `tensorboard --logdir traiNNer-redux/tb_logger`.

When done, the model lives at:
```
traiNNer-redux/experiments/ship_sr_stage1_s2_to_2p5m_esrgan/models/net_g_<iter>.safetensors
```

## 4. Build Stage 2 dataset

```bash
mkdir -p /data/stage2/{hr,lr,val/hr,val/lr}

# Crop ship tiles from xView (0.3m)
python scripts/prepare_xview_ship_tiles.py \
    --images_dir /raw/xview/train_images \
    --labels_json /raw/xview/xView_train.geojson \
    --out_dir /data/stage2/hr \
    --tile_size 512

# Optionally append FGSD and VHRShips tiles into /data/stage2/hr

# Synthesize ~2.5m LR (8x downscale + light degradations)
python scripts/degrade_to_sentinel2.py \
    --hr_dir /data/stage2/hr \
    --lr_dir /data/stage2/lr \
    --hr_gsd 0.3 \
    --target_gsd 2.5
```

## 5. Train Stage 2

For Stage 2 the official Real-ESRGAN repo doesn't ship an 8× weight, so either:
- **A:** Pretrain Stage 2 with **only L1Loss** for ~50k iters first (PSNR pretrain), then enable GAN.
- **B:** Use a community 8× RRDB pretrain from OpenModelDB (https://openmodeldb.info/, filter scale=8 RRDB).

```bash
cp /path/to/ship_sr_kit/configs/stage2_2p5m_to_0p3m.yml options/train/ESRGAN/
python train.py --auto_resume -opt options/train/ESRGAN/stage2_2p5m_to_0p3m.yml
```

Training time: **~36–60 hours** on 1× RTX 4090 (8× is heavier).

## 6. Inference on real Sentinel-2

```bash
# Fetch a Sentinel-2 chip over a port from Microsoft Planetary Computer
python scripts/fetch_s2_pc.py \
    --lon 4.40 --lat 51.91 \
    --size_m 2048 \
    --date_start 2024-06-01 --date_end 2024-09-30 \
    --max_cloud 10 \
    --out /input/antwerp_s2.tif

# Chain the two trained models
python scripts/infer_chained.py \
    --stage1_model traiNNer-redux/experiments/ship_sr_stage1_s2_to_2p5m_esrgan/models/net_g_latest.safetensors \
    --stage2_model traiNNer-redux/experiments/ship_sr_stage2_2p5m_to_0p3m_esrgan/models/net_g_latest.safetensors \
    --input /input/antwerp_s2.tif \
    --output /output/antwerp_sr.png \
    --tile 256 --tile_pad 16 \
    --save_intermediate
```

Output: a **32× upscaled** PNG at effective ~0.3125m GSD.

## Honest expectations

What you **will** see reliably:
- Ship hull length and orientation
- Tanker vs container vs bulk carrier (gross type)
- Bow vs stern direction
- Approximate bridge/superstructure position

What you **won't** see reliably:
- Exact deck equipment
- Specific ship names/markings (these don't exist in the input — the model
  cannot invent them faithfully)
- Tiny boats < ~30m (only 3 pixels wide in S2; recovery is mostly guesswork)

The model is performing **prior-guided hallucination at 32×**. Output is great
for *visual classification* of large vessels, not for legal/measurement use.

## Tips for better results

1. **Train longer.** 300k iters for stage 1 and 500k for stage 2 will outperform the defaults.
2. **Use BF16** (`amp_bf16: true`) on RTX 3000/4000+ for more stable AMP training.
3. **Quality > quantity.** 5,000 clean HR ship tiles beats 50,000 noisy ones.
4. **Sanity-check OTF degradations** with `otf_debug: true` in stage 1 yml — open
   the saved LR images and confirm they look like real S2 (they shouldn't be too
   clean or too garbled).
5. **For domain-aware training (advanced):** modify the discriminator dataloader
   to also pull from `/data/stage1/val/lr` (real S2 chips). This is unpaired
   anchoring — the discriminator sees real S2 statistics, pushing G to match.


python train.py --auto_resume -opt options\train\ESRGAN\stage1_s2_to_2p5m.yml