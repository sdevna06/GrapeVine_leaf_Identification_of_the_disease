"""Step 7 - gallery of images that the models misclassify most consistently
(for the error-analysis figure; mainly Esca <-> Leaf Blight).

Usage:  python 07_error_gallery.py                 (first backbone found)
        python 07_error_gallery.py --backbone efficientnetb0 --n 12
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import CLASSES, OUT, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default=None)
ap.add_argument("--n", type=int, default=12)
args = ap.parse_args()

pred = pd.read_csv(OUT / "cv_predictions.csv")
pred = pred[(pred["protocol"] == "vineyard") & (pred["model"] == "image_only")]
bb = args.backbone or sorted(pred["backbone"].unique())[0]
pred = pred[pred["backbone"] == bb]
df = load_all().set_index("image_filename")

pred = pred.assign(wrong=(pred["true"] != pred["pred"]).astype(int))
agg = pred.groupby("image_filename").agg(err=("wrong", "mean"), true=("true", "first"),
                                         pred=("pred", lambda s: s.mode().iloc[0]))
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
pairs = [(1, 3), (3, 1)]            # Esca->Leaf Blight, Leaf Blight->Esca
fig, axes = plt.subplots(2, args.n // 2, figsize=(2.6 * (args.n // 2), 6.4))
fig.suptitle(f"Most consistent errors ({bb}); title = true / predicted", fontsize=11)
for r, (t, p) in enumerate(pairs):
    sel = agg[(agg["true"] == t) & (agg["pred"] == p)].sort_values("err", ascending=False).head(args.n // 2)
    for c in range(args.n // 2):
        ax = axes[r, c]
        ax.axis("off")
        if c < len(sel):
            fn = sel.index[c]
            with Image.open(df.loc[fn, "image_path"]) as im:
                ax.imshow(im.convert("RGB").resize((256, 256)))
            ax.set_title(f"{CLASSES[t]} / {CLASSES[p]}\nwrong in {sel.iloc[c]['err']:.0%} of runs", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / f"error_gallery_{bb}.png", dpi=170)
print(f"saved {FIG / f'error_gallery_{bb}.png'}")
