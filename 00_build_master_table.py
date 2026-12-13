"""Step 0 - build master_table.csv from scratch.

Needs (in the same folder as this script, i.e. your DATASET folder):
  corrected_metadata.csv                    (metadata for all 3,477 images)
  the four image folders: healthy, esca, Black rot, leaf blight
"""
import pandas as pd

from common import MASTER, ROOT

FOLDER_TO_LABEL = {"healthy": "Healthy", "esca": "Esca",
                   "black rot": "Black Rot", "leaf blight": "Leaf Blight"}

meta_file = ROOT / "corrected_metadata.csv"
if not meta_file.exists():
    raise SystemExit(f"Not found: {meta_file}")
meta = pd.read_csv(meta_file)

index, folder_label = {}, {}
for d in ROOT.iterdir():
    if d.is_dir() and d.name.lower() in FOLDER_TO_LABEL:
        for p in d.iterdir():
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg"):
                key = p.name.lower()
                if key in index:
                    raise SystemExit(f"Duplicate filename in image folders: {p.name}")
                index[key] = str(p)
                folder_label[key] = FOLDER_TO_LABEL[d.name.lower()]
print(f"Indexed {len(index)} images from {len(set(folder_label.values()))} class folders")

key = meta["image_filename"].str.lower()
meta["image_path"] = key.map(index)
meta["folder_derived_label"] = key.map(folder_label)

missing = meta["image_path"].isna().sum()
if missing:
    print(meta.loc[meta["image_path"].isna(), "image_filename"].head(10).tolist())
    raise SystemExit(f"{missing} metadata rows have no image file")
extra = set(index) - set(key)
if extra:
    print(f"Warning: {len(extra)} image files have no metadata row (ignored)")
mism = (meta["folder_derived_label"] != meta["Verified_Folder_Label"]).sum()
if mism:
    raise SystemExit(f"{mism} rows: image folder disagrees with Verified_Folder_Label")

meta.to_csv(MASTER, index=False)
print(f"Saved {MASTER}  ({len(meta)} rows)")
print(meta["Verified_Folder_Label"].value_counts().to_string())
