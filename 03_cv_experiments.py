"""Step 3 - cross-validated experiments on frozen features.

Protocol "vineyard": repeated leave-vineyards-out CV (28 vineyards -> 7 folds of 4 test
  vineyards, 20 train / 4 validation vineyards). Models:
    image_only            features only, trained on corrected (folder) labels
    fusion                features + one-hot lighting/weather
    fusion_shuffled       features + randomly permuted lighting/weather (negative control)
    image_only_jsontrain  features only, trained on the ORIGINAL JSON labels (label-noise experiment)
Protocol "random": ordinary stratified image-level 7-fold CV, image_only only
  (shows how optimistic random splitting is compared with vineyard splitting).

Usage:  python 03_cv_experiments.py --quick           (mobilenetv2, 2 seeds)
        python 03_cv_experiments.py                   (3 backbones, 3 seeds)
        python 03_cv_experiments.py --seeds 5
        python 03_cv_experiments.py --drop-duplicates (after 08_duplicate_check.py; writes cv_predictions_dedup.csv)
        python 03_cv_experiments.py --head logreg     (no TensorFlow needed)
Interrupted? Just run the same command again - finished (protocol, backbone, seed) runs are skipped.
"""
import argparse
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from common import (CLASSES, JSON_COL, LABEL_COL, OUT, VINEYARD, encode, feature_path,
                    load_all, make_splits, meta_matrix, metrics)

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["mobilenetv2", "efficientnetb0", "convnexttiny"])
ap.add_argument("--img-size", type=int, default=224)
ap.add_argument("--flip-tta", action="store_true")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--folds", type=int, default=7)
ap.add_argument("--protocols", nargs="+", default=["vineyard", "random"],
                choices=["vineyard", "random"])
ap.add_argument("--head", choices=["keras", "logreg"], default="keras")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--drop-duplicates", action="store_true",
                help="use one image per duplicate group (run 08_duplicate_check.py first)")
ap.add_argument("--quick", action="store_true", help="mobilenetv2 only, 2 seeds")
args = ap.parse_args()
if args.quick:
    args.backbones, args.seeds = ["mobilenetv2"], 2

df = load_all()
y_all = encode(df[LABEL_COL])        # corrected (folder) labels
y_json = encode(df[JSON_COL])        # original JSON labels
vineyard = df[VINEYARD].values
M_all = meta_matrix(df)
keep = np.ones(len(df), dtype=bool)

if args.drop_duplicates:
    grp_file = OUT / "audit" / "duplicate_groups.csv"
    if not grp_file.exists():
        raise SystemExit("Run 08_duplicate_check.py first (duplicate_groups.csv not found).")
    grp = pd.read_csv(grp_file).set_index("Image_ID").reindex(df["Image_ID"]).reset_index()
    first_in_group = ~grp["group_id"].duplicated().values           # keep one image per group
    conflict = (grp["n_labels"] > 1).values                         # copies in different class folders
    keep = first_in_group & ~conflict
    print(f"Duplicate removal: keeping {int(keep.sum())} of {len(df)} images "
          f"({int((~first_in_group).sum())} copies dropped, {int((conflict & first_in_group).sum())} "
          f"conflicting-label groups dropped)")
    print(pd.Series(df.loc[keep, LABEL_COL]).value_counts().to_string())

if args.head == "keras":
    import tensorflow as tf


def keras_head(feat_dim, meta_dim, use_meta):
    L = tf.keras.layers
    img_in = L.Input((feat_dim,), name="image_features")
    x = L.Dense(64, activation="relu")(L.Dropout(0.3)(img_in))
    inputs = [img_in]
    if use_meta:
        meta_in = L.Input((meta_dim,), name="metadata")
        x = L.Concatenate()([x, L.Dense(16, activation="relu")(meta_in)])
        inputs.append(meta_in)
    out = L.Dense(len(CLASSES), activation="softmax")(L.Dropout(0.3)(x))
    model = tf.keras.Model(inputs, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit_predict(use_meta, Xtr, Mtr, ytr, Xva, Mva, yva, Xte, Mte, seed):
    sc = StandardScaler().fit(Xtr)                       # fitted on training data only
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    if args.head == "logreg":
        from sklearn.linear_model import LogisticRegression
        f = (lambda X, M: np.hstack([X, M])) if use_meta else (lambda X, M: X)
        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
        clf.fit(f(Xtr, Mtr), ytr)
        return clf.predict(f(Xte, Mte))
    tf.keras.utils.set_random_seed(seed)
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(CLASSES)), y=ytr)))
    model = keras_head(Xtr.shape[1], Mtr.shape[1], use_meta)
    pick = (lambda X, M: [X, M]) if use_meta else (lambda X, M: [X])
    model.fit(pick(Xtr, Mtr), ytr, validation_data=(pick(Xva, Mva), yva), epochs=args.epochs,
              batch_size=64, class_weight=cw, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                                          restore_best_weights=True)])
    return model.predict(pick(Xte, Mte), verbose=0).argmax(1)


def vineyard_folds(seed):
    for fold, tr_v, va_v, te_v in make_splits(df[VINEYARD].unique(), seed, args.folds):
        yield (fold, np.isin(vineyard, tr_v) & keep, np.isin(vineyard, va_v) & keep,
               np.isin(vineyard, te_v) & keep)


def random_folds(seed):
    idx = np.where(keep)[0]
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
    for fold, (a, b) in enumerate(skf.split(idx, y_all[idx])):
        tr_all, te = idx[a], idx[b]
        tr, va = train_test_split(tr_all, test_size=0.15, stratify=y_all[tr_all], random_state=seed)
        mask = lambda ii: np.isin(np.arange(len(df)), ii)
        yield fold, mask(tr), mask(va), mask(te)


MODELS = {"vineyard": ["image_only", "fusion", "fusion_shuffled", "image_only_jsontrain"],
          "random": ["image_only"]}

pred_file = OUT / ("cv_predictions_dedup.csv" if args.drop_duplicates else "cv_predictions.csv")
done = set()
if pred_file.exists():
    prev = pd.read_csv(pred_file, usecols=["protocol", "backbone", "seed"]).drop_duplicates()
    done = set(map(tuple, prev.values))
    print(f"Resuming: {len(done)} finished (protocol, backbone, seed) runs found")

for backbone in args.backbones:
    fp = feature_path(backbone, args.img_size, args.flip_tta)
    if not fp.exists():
        raise SystemExit(f"Missing {fp.name}; run 02_extract_features.py first.")
    z = np.load(fp, allow_pickle=True)
    X_all = z["X"]
    assert list(z["filenames"]) == list(df["image_filename"]), "feature order mismatch - rerun step 2"

    for protocol in args.protocols:
        for seed in range(args.seeds):
            if (protocol, backbone, seed) in done:
                continue
            print(f"\n=== {protocol} | {backbone} | seed {seed} ===")
            M_shuf = M_all[np.random.RandomState(1000 + seed).permutation(len(df))]
            folds = vineyard_folds(seed) if protocol == "vineyard" else random_folds(seed)
            rows = []
            for fold, tr, va, te in folds:
                for kind in MODELS[protocol]:
                    M = M_shuf if kind == "fusion_shuffled" else M_all
                    ytr, yva = (y_json[tr], y_json[va]) if kind == "image_only_jsontrain" \
                        else (y_all[tr], y_all[va])
                    pred = fit_predict(kind in ("fusion", "fusion_shuffled"), X_all[tr], M[tr], ytr,
                                       X_all[va], M[va], yva, X_all[te], M[te], seed * 100 + fold)
                    m = metrics(y_all[te], pred)
                    print(f"  fold {fold} {kind:<22} acc={m['accuracy']:.4f}  f1={m['macro_f1']:.4f}")
                    rows.append(pd.DataFrame({
                        "protocol": protocol, "backbone": backbone, "seed": seed, "fold": fold,
                        "model": kind, "image_filename": df.loc[te, "image_filename"].values,
                        "vineyard": vineyard[te], "true": y_all[te], "true_json": y_json[te],
                        "pred": pred}))
            pd.concat(rows, ignore_index=True).to_csv(
                pred_file, mode="a", header=not pred_file.exists(), index=False)

print(f"\nPredictions saved to {pred_file}\nNext: python 04_analysis.py")
