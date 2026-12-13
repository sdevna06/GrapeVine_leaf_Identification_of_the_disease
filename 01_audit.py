"""Step 1 - dataset audit (also exports corrected_labels.csv for your paper's supplement).

A. Is lighting/weather metadata related to disease class, vineyard or time of day?
B. Where do JSON and folder labels disagree (Image_ID blocks)?
C. Near-duplicate images (dHash) - possible leakage across vineyards.
D. Does the 'Lighting' label match how bright the image really is?
E. Basic dataset facts (devices, capture dates per vineyard).

Usage:  python 01_audit.py                (reads every image once)
        python 01_audit.py --skip-images  (A, B, E only)
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, spearmanr

from common import (DEVICE, JSON_COL, LABEL_COL, LIGHT, OUT, TIME, VINEYARD, WEATHER,
                    capture_hour, df_to_md, load_all)

ap = argparse.ArgumentParser()
ap.add_argument("--skip-images", action="store_true")
ap.add_argument("--dup-threshold", type=int, default=3, help="max Hamming distance (64-bit dHash)")
args = ap.parse_args()

AUD = OUT / "audit"
AUD.mkdir(parents=True, exist_ok=True)
df = load_all()
df["hour"] = capture_hour(df)
report = ["# Dataset audit report\n"]

# corrected label table for the supplement
corr = df[["Image_ID", "image_filename", VINEYARD, LABEL_COL, JSON_COL, "Label_Disagreement"]].copy()
corr.columns = ["Image_ID", "image_filename", "vineyard", "corrected_label_folder",
                "original_json_label", "labels_disagree"]
corr.to_csv(AUD / "corrected_labels.csv", index=False)

# ---------------------------------------------------------------- A
rows = []
for a, b in [(LIGHT, LABEL_COL), (WEATHER, LABEL_COL), (LIGHT, JSON_COL), (LIGHT, VINEYARD),
             (WEATHER, VINEYARD), (LIGHT, WEATHER), (LIGHT, "hour"), (WEATHER, "hour")]:
    t = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = chi2_contingency(t)
    n = t.values.sum()
    rows.append({"variable_a": a.split(".")[-1], "variable_b": b.split(".")[-1], "chi2": chi2,
                 "dof": dof, "p_value": p,
                 "cramers_v": float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))})
ind = pd.DataFrame(rows)
ind.to_csv(AUD / "metadata_independence.csv", index=False)
report += ["## A. Is the metadata related to anything?\n",
           "Chi-square tests of independence; Cramer's V near 0 = no association.\n",
           df_to_md(ind, "{:.3f}"), "",
           "If lighting/weather are independent of the disease class (p > 0.05, V < 0.1), a fusion "
           "model cannot gain disease information from them.\n"]

# ---------------------------------------------------------------- B
dis = df[df["Label_Disagreement"].astype(str).str.lower() == "true"].copy()
dis["id_num"] = dis["Image_ID"].str.extract(r"(\d+)")[0].astype(int)
blocks = (dis.groupby([LABEL_COL, JSON_COL])
          .agg(images=("Image_ID", "size"), first_id=("id_num", "min"), last_id=("id_num", "max"))
          .reset_index())
blocks.to_csv(AUD / "label_swap_blocks.csv", index=False)
report += [f"## B. Where do JSON and folder labels disagree? ({len(dis)} images)\n",
           df_to_md(blocks, "{:.0f}"), ""]

# ---------------------------------------------------------------- E
dates = df.groupby(VINEYARD)[TIME].apply(lambda s: s.astype(str).str.slice(0, 10).nunique())
report += ["## E. Dataset facts\n",
           f"- Images: {len(df)}; vineyards: {df[VINEYARD].nunique()}",
           f"- Distinct capture devices: {df[DEVICE].nunique()} ({', '.join(map(str, df[DEVICE].unique()))})",
           f"- Capture dates per vineyard: min {dates.min()}, max {dates.max()} "
           f"(1 means every vineyard was photographed on a single day)",
           "- Consequence: 'unseen vineyard' also means unseen day/location; "
           "leave-device-out evaluation is impossible (single device).\n"]

# ---------------------------------------------------------------- C, D
if not args.skip_images:
    from PIL import Image

    def process(path):
        with Image.open(path) as im:
            im = im.convert("RGB")
            g = im.convert("L").resize((9, 8), Image.BILINEAR)
            a = np.asarray(g, dtype=np.int16)
            bits = (a[:, 1:] > a[:, :-1]).flatten()
            h = int(np.packbits(bits).view(">u8")[0])
            small = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
            lum = float((0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]).mean())
            return h, lum

    hashes, lums = [], []
    for i, p in enumerate(df["image_path"]):
        h, l = process(p)
        hashes.append(h)
        lums.append(l)
        if (i + 1) % 500 == 0:
            print(f"  processed {i + 1}/{len(df)} images")
    df["brightness"] = lums

    H = np.array(hashes, dtype=np.uint64)
    found = []
    for i in range(len(H) - 1):
        x = H[i + 1:] ^ H[i]
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.where(d <= args.dup_threshold)[0]:
            jj = i + 1 + int(j)
            found.append({"idx_a": i, "idx_b": jj, "distance": int(d[j]),
                          "file_a": df.loc[i, "image_filename"], "file_b": df.loc[jj, "image_filename"],
                          "vineyard_a": df.loc[i, VINEYARD], "vineyard_b": df.loc[jj, VINEYARD],
                          "label_a": df.loc[i, LABEL_COL], "label_b": df.loc[jj, LABEL_COL]})
    dup = pd.DataFrame(found, columns=["idx_a", "idx_b", "distance", "file_a", "file_b",
                                       "vineyard_a", "vineyard_b", "label_a", "label_b"])
    dup.to_csv(AUD / "duplicate_pairs.csv", index=False)
    n_cross = int((dup["vineyard_a"] != dup["vineyard_b"]).sum())
    n_lab = int((dup["label_a"] != dup["label_b"]).sum())
    report += ["## C. Near-duplicate images\n",
               f"Pairs with dHash Hamming distance <= {args.dup_threshold}: **{len(dup)}** "
               f"(across different vineyards: **{n_cross}**; with different labels: **{n_lab}**).\n",
               "Cross-vineyard duplicates leak between training and test vineyards; "
               "`03_cv_experiments.py --drop-duplicates` removes them.\n"]

    kw = kruskal(*[g["brightness"].values for _, g in df.groupby(LIGHT)])
    summ = df.groupby(LIGHT)["brightness"].agg(["count", "mean", "std"]).reset_index()
    rho, rp = spearmanr(df["hour"], df["brightness"], nan_policy="omit")
    summ.to_csv(AUD / "lighting_vs_brightness.csv", index=False)
    report += ["## D. Does the Lighting label match the image?\n", df_to_md(summ),
               f"\nKruskal-Wallis across lighting categories: H = {kw.statistic:.2f}, p = {kw.pvalue:.3g}. "
               f"Spearman(hour, brightness): rho = {rho:.3f}, p = {rp:.3g}.\n",
               "If brightness does not differ across the lighting categories, the lighting field "
               "does not describe the photographed scene.\n"]

(AUD / "audit_report.md").write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
print(f"\nSaved to {AUD}")
