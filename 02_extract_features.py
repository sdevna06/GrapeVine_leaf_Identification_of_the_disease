"""Step 2 - extract frozen ImageNet features once (CPU is fine).

Usage:  python 02_extract_features.py
        python 02_extract_features.py --backbones mobilenetv2 --img-size 320
        python 02_extract_features.py --flip-tta        (average of image + mirror image; 2x slower)
Weights for each backbone are downloaded on first use (internet needed once).
"""
import argparse
import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
from PIL import Image

from common import feature_path, load_all

ap = argparse.ArgumentParser()
ap.add_argument("--backbones", nargs="+", default=["mobilenetv2", "efficientnetb0", "convnexttiny"],
                choices=["mobilenetv2", "efficientnetb0", "resnet50", "convnexttiny"])
ap.add_argument("--img-size", type=int, default=224)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--flip-tta", action="store_true")
args = ap.parse_args()

K = tf.keras.applications
BUILD = {  # EfficientNet and ConvNeXt contain their own input scaling -> identity preprocessing
    "mobilenetv2": (K.MobileNetV2, K.mobilenet_v2.preprocess_input),
    "efficientnetb0": (K.EfficientNetB0, lambda x: x),
    "resnet50": (K.ResNet50, K.resnet50.preprocess_input),
    "convnexttiny": (K.ConvNeXtTiny, lambda x: x),
}

df = load_all()
missing = [p for p in df["image_path"] if not os.path.isfile(p)]
if missing:
    raise FileNotFoundError(f"{len(missing)} image files not found, e.g. {missing[:3]}")
paths = df["image_path"].astype(str).tolist()
S = args.img_size


def load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((S, S), Image.BILINEAR), dtype=np.float32)


for name in args.backbones:
    out_file = feature_path(name, S, args.flip_tta)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        print(f"{out_file.name} exists - skipping")
        continue
    cls, prep = BUILD[name]
    model = cls(include_top=False, weights="imagenet", input_shape=(S, S, 3), pooling="avg")
    model.trainable = False
    feats, t0 = [], time.time()
    print(f"\nExtracting {name} features at {S}px for {len(paths)} images ...")
    for start in range(0, len(paths), args.batch_size):
        batch = np.stack([load(p) for p in paths[start:start + args.batch_size]])
        f = np.asarray(model.predict_on_batch(prep(batch.copy())))
        if args.flip_tta:
            f = (f + np.asarray(model.predict_on_batch(prep(batch[:, :, ::-1, :].copy())))) / 2
        feats.append(f)
        done = min(start + args.batch_size, len(paths))
        if (start // args.batch_size) % 10 == 0 or done == len(paths):
            el = time.time() - t0
            print(f"  {done}/{len(paths)}  elapsed {el / 60:.1f} min  (eta {el / done * (len(paths) - done) / 60:.1f} min)")
    X = np.concatenate(feats).astype("float32")
    np.savez_compressed(out_file, X=X, filenames=df["image_filename"].values)
    print(f"saved {out_file}  shape={X.shape}")
