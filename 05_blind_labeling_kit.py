"""Step 5 - build a BLIND labeling kit to verify which label (folder or JSON) is correct.

Creates two folders:
  research_results/final_pipeline/blind_kit_for_annotators/   <- give THIS to annotators
        annotate.html (works offline, double-click it) + images/s001.jpg ...
  research_results/final_pipeline/blind_kit_KEY/key.csv        <- keep this secret
Sample: N images where folder and JSON labels disagree (half Healthy->LeafBlight, half the
reverse) plus control images where they agree. Annotators see neither label.

Usage:  python 05_blind_labeling_kit.py            (200 disagreeing + 60 control images)
        python 05_blind_labeling_kit.py --n-disagree 120 --n-control 40
"""
import argparse
import json
import shutil

import numpy as np
import pandas as pd
from PIL import Image

from common import CLASSES, JSON_COL, LABEL_COL, OUT, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--n-disagree", type=int, default=200)
ap.add_argument("--n-control", type=int, default=60)
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()

df = load_all()
rng = np.random.RandomState(args.seed)
dis = df[df[LABEL_COL] != df[JSON_COL]]
a = dis[(dis[LABEL_COL] == "Healthy") & (dis[JSON_COL] == "Leaf Blight")]
b = dis[(dis[LABEL_COL] == "Leaf Blight") & (dis[JSON_COL] == "Healthy")]
half = args.n_disagree // 2
parts = [a.sample(min(half, len(a)), random_state=args.seed).assign(group="disagree_H_to_LB"),
         b.sample(min(half, len(b)), random_state=args.seed).assign(group="disagree_LB_to_H")]
agree = df[df[LABEL_COL] == df[JSON_COL]]
per = args.n_control // 4
for c in CLASSES:
    parts.append(agree[agree[LABEL_COL] == c].sample(min(per, (agree[LABEL_COL] == c).sum()),
                                                      random_state=args.seed).assign(group=f"control_{c}"))
sample = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)
sample["sample_id"] = [f"s{i + 1:03d}" for i in range(len(sample))]

kit = OUT / "blind_kit_for_annotators"
keydir = OUT / "blind_kit_KEY"
for d in (kit, keydir):
    if d.exists():
        shutil.rmtree(d)
(kit / "images").mkdir(parents=True)
keydir.mkdir(parents=True)

for _, r in sample.iterrows():
    with Image.open(r["image_path"]) as im:
        im = im.convert("RGB")
        im.thumbnail((900, 900))
        im.save(kit / "images" / f"{r['sample_id']}.jpg", quality=88)

sample[["sample_id", "Image_ID", "image_filename", LABEL_COL, JSON_COL, "group"]].rename(
    columns={LABEL_COL: "folder_label", JSON_COL: "json_label"}).to_csv(keydir / "key.csv", index=False)

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Grape leaf labeling</title>
<style>body{font-family:sans-serif;max-width:900px;margin:20px auto;text-align:center}
img{max-width:100%;max-height:70vh;border:1px solid #888}
button{font-size:18px;margin:4px;padding:10px 16px;cursor:pointer}
#bar{height:8px;background:#ddd}#fill{height:8px;background:#2a9d8f;width:0}</style></head><body>
<h2>Grape leaf disease labeling</h2>
<p>Name/initials: <input id="who" placeholder="e.g. AB"> <button onclick="start()">Start / resume</button></p>
<div id="app" style="display:none"><div id="bar"><div id="fill"></div></div>
<p id="prog"></p><img id="img"><p>Choose the class (keys 1-5):</p><div id="btns"></div>
<p><button onclick="back()">&larr; Back</button> <button onclick="exportCsv()">Export my answers (CSV)</button></p>
<p id="cur"></p></div>
<script>
const IDS=__IDS__; const CL=["Black Rot","Esca","Healthy","Leaf Blight","Unsure"];
let who="",ans={},i=0;
function key(){return "grape_labels_"+who}
function start(){who=document.getElementById("who").value.trim();if(!who){alert("Enter your name/initials");return}
 ans=JSON.parse(localStorage.getItem(key())||"{}");i=IDS.findIndex(x=>!(x in ans));if(i<0)i=IDS.length-1;
 document.getElementById("app").style.display="block";show()}
function show(){const id=IDS[i];document.getElementById("img").src="images/"+id+".jpg";
 document.getElementById("prog").textContent="Image "+(i+1)+" of "+IDS.length+"  |  answered: "+Object.keys(ans).length;
 document.getElementById("fill").style.width=(100*Object.keys(ans).length/IDS.length)+"%";
 document.getElementById("cur").textContent=ans[id]?"Your answer: "+ans[id]:""}
const b=document.getElementById("btns");CL.forEach((c,k)=>{const e=document.createElement("button");e.textContent=(k+1)+". "+c;e.onclick=()=>pick(c);b.appendChild(e)});
function pick(c){ans[IDS[i]]=c;localStorage.setItem(key(),JSON.stringify(ans));if(i<IDS.length-1)i++;show()}
function back(){if(i>0)i--;show()}
function exportCsv(){let s="sample_id,label\\n";IDS.forEach(id=>{if(ans[id])s+=id+","+ans[id]+"\\n"});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([s],{type:"text/csv"}));a.download="annotations_"+who+".csv";a.click()}
document.addEventListener("keydown",e=>{if(document.getElementById("app").style.display==="block"&&e.key>="1"&&e.key<="5"&&document.activeElement.tagName!=="INPUT")pick(CL[+e.key-1])});
</script></body></html>"""
(kit / "annotate.html").write_text(HTML.replace("__IDS__", json.dumps(list(sample["sample_id"]))), encoding="utf-8")

print(f"Sample: {len(sample)} images  ({sample['group'].value_counts().to_dict()})")
print(f"\nGive annotators the folder:\n  {kit}\n(zip it; they open annotate.html in Chrome/Edge, label, click 'Export my answers')")
print(f"Keep secret:\n  {keydir / 'key.csv'}")
print(f"\nPut each annotator's CSV (annotations_NAME.csv) into:\n  {OUT / 'annotations'}\nthen run: python 06_label_agreement.py")
(OUT / "annotations").mkdir(exist_ok=True)
