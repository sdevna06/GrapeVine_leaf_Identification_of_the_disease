"""Step 6 - analyse the blind annotations: who is right, the folder label or the JSON label?

Reads research_results/final_pipeline/annotations/annotations_*.csv and blind_kit_KEY/key.csv.
Reports: inter-rater agreement (Cohen's kappa), and for the images where folder and JSON
disagree, how often the (majority) human label equals the folder label vs the JSON label,
with 95% Wilson confidence intervals. Controls (labels agree) check annotator quality.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUT, df_to_md

key = pd.read_csv(OUT / "blind_kit_KEY" / "key.csv")
files = sorted((OUT / "annotations").glob("annotations_*.csv"))
if len(files) < 1:
    raise SystemExit("No annotation files found in the annotations folder.")
ann = {f.stem.replace("annotations_", ""): pd.read_csv(f).drop_duplicates("sample_id").set_index("sample_id")["label"]
       for f in files}
rep = ["# Blind label verification\n", f"Annotators: {', '.join(ann)}\n"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# inter-rater agreement
if len(ann) > 1:
    rows = []
    for a, b in itertools.combinations(ann, 2):
        ids = ann[a].index.intersection(ann[b].index)
        ok = [i for i in ids if ann[a][i] != "Unsure" and ann[b][i] != "Unsure"]
        rows.append({"rater_a": a, "rater_b": b, "images": len(ok),
                     "percent_agreement": float(np.mean([ann[a][i] == ann[b][i] for i in ok])) if ok else np.nan,
                     "cohens_kappa": cohen_kappa_score([ann[a][i] for i in ok], [ann[b][i] for i in ok]) if ok else np.nan})
    rep += ["## Inter-rater agreement\n", df_to_md(pd.DataFrame(rows)), ""]

# majority vote (ignoring 'Unsure'); ties -> 'tie'
def majority(sid):
    votes = [ann[r][sid] for r in ann if sid in ann[r].index and ann[r][sid] != "Unsure"]
    if not votes:
        return "none"
    vc = pd.Series(votes).value_counts()
    return "tie" if len(vc) > 1 and vc.iloc[0] == vc.iloc[1] else vc.index[0]


key["human_majority"] = key["sample_id"].map(majority)
key.to_csv(OUT / "blind_annotation_results.csv", index=False)
valid = key[~key["human_majority"].isin(["none", "tie"])]

out = []
for grp, g in valid.groupby("group"):
    n = len(g)
    kf, kj = int((g["human_majority"] == g["folder_label"]).sum()), int((g["human_majority"] == g["json_label"]).sum())
    other = n - kf - kj if grp.startswith("disagree") else 0
    lo, hi = wilson(kf, n)
    out.append({"group": grp, "images": n, "human = folder label": kf, "human = JSON label": kj
                if grp.startswith("disagree") else "-", "neither": other,
                "folder-correct rate": kf / n, "95% CI low": lo, "95% CI high": hi})
rep += ["## Human label vs folder / JSON label\n", df_to_md(pd.DataFrame(out)), ""]

d = valid[valid["group"].str.startswith("disagree")]
if len(d):
    k = int((d["human_majority"] == d["folder_label"]).sum())
    lo, hi = wilson(k, len(d))
    rep += [f"**Overall on disagreeing images: humans sided with the folder label for {k}/{len(d)} "
            f"({k / len(d):.1%}, 95% CI {lo:.1%}-{hi:.1%}).**\n"]
rep += [f"Images with no usable majority (ties/unsure): {len(key) - len(valid)}\n"]
(OUT / "blind_annotation_report.md").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep))
