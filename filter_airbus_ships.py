"""Filter Airbus train_v2 to ship-bearing tiles for Stage 1 HR.

Reads train_ship_segmentations_v2.csv, collects unique ImageIds whose
EncodedPixels field is non-empty (i.e. tile contains >=1 ship), and hard-links
those JPEGs into data/stage1/hr/. Hard links share storage with the source,
so this costs ~0 additional disk space.
"""
import csv
import os
import shutil
import sys
from pathlib import Path

CSV_PATH = Path(r"C:\Users\User\Desktop\my_lab\satellite_exp\ship_sr_kit\datasets\train_ship_segmentations_v2.csv")
SRC_DIR  = Path(r"C:\Users\User\Desktop\my_lab\satellite_exp\ship_sr_kit\datasets\airbus_train_labeled\train_image_labeled")
DST_DIR  = Path(r"C:\Users\User\Desktop\my_lab\satellite_exp\ship_sr_kit\data\stage1\hr")


def main() -> int:
    if not CSV_PATH.exists():
        print(f"Missing CSV: {CSV_PATH}", file=sys.stderr); return 1
    if not SRC_DIR.exists():
        print(f"Missing source dir: {SRC_DIR}", file=sys.stderr); return 1

    ship_ids: set[str] = set()
    total_rows = 0
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            if row["EncodedPixels"].strip():
                ship_ids.add(row["ImageId"])
    print(f"CSV rows scanned : {total_rows:,}")
    print(f"Unique ship IDs  : {len(ship_ids):,}")

    DST_DIR.mkdir(parents=True, exist_ok=True)
    linked = skipped = missing = copied = 0

    for i, img_id in enumerate(sorted(ship_ids), 1):
        src = SRC_DIR / img_id
        dst = DST_DIR / img_id
        if not src.exists():
            missing += 1; continue
        if dst.exists():
            skipped += 1; continue
        try:
            os.link(src, dst)  # hard link, no extra disk
            linked += 1
        except OSError:
            shutil.copy2(src, dst)  # fallback (different drive, etc.)
            copied += 1
        if i % 5000 == 0:
            print(f"  progress: {i:,}/{len(ship_ids):,}")

    print("---")
    print(f"Linked  : {linked:,}")
    print(f"Copied  : {copied:,}  (fallback)")
    print(f"Skipped : {skipped:,}  (already existed)")
    print(f"Missing : {missing:,}  (in CSV but not on disk)")
    print(f"Output  : {DST_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
