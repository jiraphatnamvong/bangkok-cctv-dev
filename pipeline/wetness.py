"""Step 3b — Is the road wet / is it raining in this photo? (zero-shot CLIP)

Why: the Open-Meteo archive is a ~9 km reanalysis grid that smears convective storms into hours of light
drizzle (25 % of image-week hours show >= 0.5 mm). It cannot say whether *this junction* is wet *now*.
The photo can: wet asphalt reflects lights, puddles shine, umbrellas and raincoats appear.

How: CLIP (OpenCLIP ViT-B-16, LAION-2B weights) scores each frame against two sets of text prompts.
p_wet = softmax over (wet prompts, dry prompts), averaged over the prompt ensemble. No training needed;
validated against hand labels in notebook 04.

Output: data/interim/wetness.parquet  (image_id, p_wet)
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

from pipeline import config

OUT = config.INTERIM / "wetness.parquet"
MODEL, PRETRAINED = "ViT-B-16", "laion2b_s34b_b88k"
WET = ["a traffic camera photo of a wet road in the rain",
       "a CCTV image of a rainy street with puddles and reflections",
       "a road shining with rain water, raindrops on the camera",
       "a street at night with wet asphalt reflecting lights"]
DRY = ["a traffic camera photo of a dry road on a clear day",
       "a CCTV image of a dry street",
       "a road with dry grey asphalt",
       "a street at night with dry asphalt"]
BATCH = 256


@torch.no_grad()
def score(paths: list[str], device: str) -> np.ndarray:
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device=device)
    model.eval()
    tok = open_clip.get_tokenizer(MODEL)
    text = model.encode_text(tok(WET + DRY).to(device))
    text = text / text.norm(dim=-1, keepdim=True)
    out = []
    for i in range(0, len(paths), BATCH):
        ims = []
        for p in paths[i:i + BATCH]:
            bgr = cv2.imdecode(np.fromfile(str(config.RAW / p), dtype=np.uint8), cv2.IMREAD_COLOR)
            ims.append(preprocess(Image.fromarray(bgr[..., ::-1])))
        x = model.encode_image(torch.stack(ims).to(device))
        x = x / x.norm(dim=-1, keepdim=True)
        logits = 100.0 * x @ text.T                       # (n, 8)
        k = len(WET)
        pair = torch.stack([logits[:, :k], logits[:, k:]], dim=-1)   # wet_i vs dry_i, prompt by prompt
        p = pair.softmax(dim=-1)[..., 0].mean(dim=1)
        out.append(p.float().cpu().numpy())
        if (i // BATCH) % 40 == 0:
            print(f"  {min(i + BATCH, len(paths)):,}/{len(paths):,}")
    return np.concatenate(out)


def run(limit: int | None = None) -> pd.DataFrame:
    cat = pd.read_parquet(config.CATALOG, columns=["image_id", "path", "readable"])
    cat = cat[cat.readable]
    if limit:
        cat = cat.sample(limit, random_state=config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cat["p_wet"] = score(cat.path.tolist(), device)
    out = cat[["image_id", "p_wet"]]
    if not limit:
        out.to_parquet(OUT, index=False)
        print(f"wetness: {len(out):,} images, mean p_wet {out.p_wet.mean():.3f} -> {OUT}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    run(ap.parse_args().limit)
