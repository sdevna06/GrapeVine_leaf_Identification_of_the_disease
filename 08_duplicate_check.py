"""Step 8 - verify near-duplicate images and build duplicate GROUPS.

Why: 01_audit.py found thousands of image pairs with (almost) identical 8x8 hashes, many in
different "vineyards". If real, copies of one photo sit in both training and test sets
(leakage). This script
  1. finds candidate pairs with a coarse 64-bit hash that also catches flipped/rotated copies,
  2. CONFIRMS them with a finer 256-bit hash (removes false alarms),
  3. builds groups (connected copies), and
  4. draws montage pictures so you can LOOK at the groups.

Outputs (research_results/final_pipeline/audit/):
  duplicate_groups.csv        one row per image, with group_id (used by 03 --drop-duplicates)
  duplicate_pairs_confirmed.csv
  duplicate_report.md         numbers for the paper
  duplicate_montage_*.png     visual check - please open these!

Usage:  python 08_duplicate_check.py
        python 08_duplicate_check.py --strict 16     (stricter: fewer pairs confirmed)
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from common import LABEL_COL, OUT, VINEYARD, df_to_md, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--coarse", type=int, default=3, help="max Hamming distance on 64-bit hash (candidates)")
ap.add_argument("--strict", type=int, default=24, help="max Hamming distance on 256-bit hash (confirmed)")
args = ap.parse_args()

AUD = OUT / "audit"
AUD.mkdir(parents=True, exist_ok=True)
df = load_all()
N = len(df)

TRANS = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_180]


def dhash(g, size):
    a = np.asarray(g.resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())          # size*size bits as bytes


H64 = np.zeros((N, 4, 8), dtype=np.uint8)
H256 = np.zeros((N, 4, 32), dtype=np.uint8)
for i, p in enumerate(df["image_path"]):
    with Image.open(p) as im:
        g = im.convert("L")
        for t, tr in enumerate(TRANS):
            gt = g if tr is None else g.transpose(tr)
            H64[i, t] = dhash(gt, 8)
            H256[i, t] = dhash(gt, 16)
    if (i + 1) % 500 == 0:
        print(f"  hashed {i + 1}/{N}")


def ham(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


# ---- 1. candidates (orig image i vs every transform of image j)
H64u = H64.view(np.uint64).reshape(N, 4)
cands = []
for i in range(N - 1):
    x = H64u[i + 1:] ^ H64u[i, 0]
    d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1).reshape(-1, 4)
    dmin, tbest = d.min(1), d.argmin(1)
    for j in np.where(dmin <= args.coarse)[0]:
        cands.append((i, i + 1 + int(j), int(tbest[j]), int(dmin[j])))
print(f"candidate pairs (coarse hash): {len(cands)}")

# ---- 2. confirm with fine hash
rows = []
for i, j, t, dc in cands:
    df256 = ham(H256[i, 0], H256[j, t])
    if df256 <= args.strict:
        rows.append({"idx_a": i, "idx_b": j, "transform": ["none", "hflip", "vflip", "rot180"][t],
                     "dist64": dc, "dist256": df256, "file_a": df.loc[i, "image_filename"],
                     "file_b": df.loc[j, "image_filename"], "vineyard_a": df.loc[i, VINEYARD],
                     "vineyard_b": df.loc[j, VINEYARD], "label_a": df.loc[i, LABEL_COL],
                     "label_b": df.loc[j, LABEL_COL]})
pairs = pd.DataFrame(rows, columns=["idx_a", "idx_b", "transform", "dist64", "dist256", "file_a",
                                    "file_b", "vineyard_a", "vineyard_b", "label_a", "label_b"])
pairs.to_csv(AUD / "duplicate_pairs_confirmed.csv", index=False)

# ---- 3. groups
par = list(range(N))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for a, b in zip(pairs["idx_a"], pairs["idx_b"]):
    par[find(a)] = find(b)
df["group_id"] = [find(i) for i in range(N)]
g = df.groupby("group_id").agg(group_size=("Image_ID", "size"), n_labels=(LABEL_COL, "nunique"),
                               n_vineyards=(VINEYARD, "nunique"))
df = df.merge(g, left_on="group_id", right_index=True)
df = df.sort_values("Image_ID").reset_index(drop=True)
df[["Image_ID", "image_filename", LABEL_COL, VINEYARD, "group_id", "group_size", "n_labels",
    "n_vineyards"]].rename(columns={LABEL_COL: "folder_label", VINEYARD: "vineyard"}).to_csv(
    AUD / "duplicate_groups.csv", index=False)

# ---- 4. report
multi = g[g["group_size"] > 1]
first = df.drop_duplicates("group_id")
per_class = pd.DataFrame({
    "images": df[LABEL_COL].value_counts(),
    "unique_after_grouping": first[LABEL_COL].value_counts()}).reset_index()
per_class.columns = ["class", "images", "unique_groups"]
per_class["images_in_multi_image_groups"] = [
    int(((df[LABEL_COL] == c) & (df["group_size"] > 1)).sum()) for c in per_class["class"]]
rep = ["# Duplicate verification\n",
       f"Candidate pairs (coarse 64-bit hash, incl. flips/rotation): {len(cands)}; "
       f"confirmed with 256-bit hash (<= {args.strict} bits): **{len(pairs)}**.\n",
       f"Groups of 2+ images: **{len(multi)}** (containing {int(multi['group_size'].sum())} images). "
       f"Unique images (one per group): **{len(g)}** of {N}.",
       f"Group size distribution: {g['group_size'].value_counts().sort_index().to_dict()}",
       f"Groups spanning more than one 'vineyard': **{int(((g['group_size'] > 1) & (g['n_vineyards'] > 1)).sum())}** "
       f"of {len(multi)} - the same photo cannot be taken in two vineyards.",
       f"Groups whose copies sit in more than one class folder: **{int((g['n_labels'] > 1).sum())}** "
       f"({int(g.loc[g['n_labels'] > 1, 'group_size'].sum())} images).\n",
       df_to_md(per_class, "{:.0f}"), ""]
(AUD / "duplicate_report.md").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))


# ---- 5. montages
def montage(group_ids, title, fname, per_row=8):
    if not len(group_ids):
        return
    fig, axes = plt.subplots(len(group_ids), per_row, figsize=(2.0 * per_row, 2.3 * len(group_ids)),
                             squeeze=False)
    fig.suptitle(title, fontsize=11)
    for r, gid in enumerate(group_ids):
        members = df[df["group_id"] == gid].head(per_row)
        for c in range(per_row):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(members):
                m = members.iloc[c]
                with Image.open(m["image_path"]) as im:
                    ax.imshow(im.convert("RGB").resize((200, 200)))
                ax.set_title(f"{m['image_filename'][:18]}\n{m[LABEL_COL]} | {m[VINEYARD]}", fontsize=6)
    fig.tight_layout()
    fig.savefig(AUD / fname, dpi=150)
    plt.close(fig)


rng = np.random.RandomState(0)
big = list(g.sort_values("group_size", ascending=False).index[:5])
small = list(rng.permutation(g[g["group_size"].between(2, 3)].index)[:5])
mixed = list(rng.permutation(g[g["n_labels"] > 1].index)[:5])
montage(big, "Largest duplicate groups (title: file / folder label | 'vineyard')", "duplicate_montage_largest.png")
montage(small, "Random pairs/triples", "duplicate_montage_small.png")
montage(mixed, "Groups whose copies are in DIFFERENT class folders", "duplicate_montage_mixed_labels.png")
print(f"\nSaved to {AUD}. Please open the duplicate_montage_*.png files and check that the images in a row "
      "really are the same photo (possibly brightened/flipped).")
