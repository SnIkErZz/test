"""Regenerate Stage 1 pairs so HR/LR = exact 4x ratio.

Existing pairs are 768@1.5m HR vs 115@10m LR -- a 6.67x ratio that
breaks ESRGAN scale=4 training. We downsample HR to 460@2.5m so the
pair becomes 460/115 = 4x, matching the model's scale setting and the
kit's intent ("10m -> 2.5m" Stage 1).
"""
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, r"C:\Users\User\Desktop\my_lab\satellite_exp\ship_sr_kit")
from degrade_to_sentinel2 import degrade

ROOT = Path(r"C:\Users\User\Desktop\my_lab\satellite_exp\ship_sr_kit\data\stage1")

# 768 * 1.5/2.5 = 460.8  ->  460 (divisible by 4: 460/4 = 115)
NEW_HR_SIZE = 460


def process_split(hr_in: Path, hr_out: Path, lr_out: Path) -> None:
    hr_out.mkdir(parents=True, exist_ok=True)
    lr_out.mkdir(parents=True, exist_ok=True)
    paths = sorted(hr_in.glob("*.jpg"))
    for p in tqdm(paths, desc=f"{hr_in.parent.name}/{hr_in.name}"):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print(f"!! unreadable: {p}")
            continue
        # 1) Downsample HR: 768@1.5m -> 460@2.5m (Lanczos)
        img_hr = cv2.resize(img, (NEW_HR_SIZE, NEW_HR_SIZE), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(hr_out / p.name), img_hr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        # 2) Synthesize matching LR via S2 degradation: 2.5m -> 10m (4x)
        lr = degrade(img_hr, hr_gsd=2.5, target_gsd=10.0)
        cv2.imwrite(str(lr_out / (p.stem + ".png")), lr)


def main() -> int:
    # Train split
    process_split(
        hr_in=ROOT / "hr",
        hr_out=ROOT / "hr_2p5m",
        lr_out=ROOT / "lr_2p5m",
    )
    # Val split
    process_split(
        hr_in=ROOT / "val" / "hr",
        hr_out=ROOT / "val" / "hr_2p5m",
        lr_out=ROOT / "val" / "lr_2p5m",
    )
    print("Done. New folders:")
    print(f"  {ROOT/'hr_2p5m'}        (HR @ 2.5m, 460x460)")
    print(f"  {ROOT/'lr_2p5m'}        (LR @ 10m,  115x115)")
    print(f"  {ROOT/'val'/'hr_2p5m'}")
    print(f"  {ROOT/'val'/'lr_2p5m'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
