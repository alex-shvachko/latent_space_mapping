"""Score every level-1 picture with names.py and test it against the blind eye labels. Loads CLIP only."""
import json, os, shutil
from pathlib import Path
ROOT = Path(__file__).parent
os.environ.setdefault("HF_HOME", str(ROOT / "models"))
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import torch
from names import Namer, namedness

B = ROOT / "borders"
CLIP = "openai/clip-vit-large-patch14"
namer = Namer(CLIPModel.from_pretrained(CLIP, dtype=torch.float16, local_files_only=True).to("cuda").eval(),
              CLIPProcessor.from_pretrained(CLIP, local_files_only=True))
rs = [json.loads(l) for l in (B / "log.jsonl").read_text().splitlines()]
for r in rs:
    r.update(namer(Image.open(ROOT / r["path"]).convert("RGB")))
ctrl = [r for r in rs if r["level"] == -1]
norm = {k: [float(np.mean([r[k] for r in ctrl])), float(np.std([r[k] for r in ctrl]))] for k in ("vs_lost", "ent")}
for r in rs:
    r["named"] = namedness(r, norm)
shutil.copy(B / "log.jsonl", B / "log_before_rescore.jsonl")
(B / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
(B / "norm.json").write_text(json.dumps(norm))

by = {r["id"]: r for r in rs}
key = json.loads((B / "blind_key.json").read_text())
unnamed = set(json.loads((B / "blind_labels.json").read_text()))
y = np.array([i in unnamed for i in range(len(key))])
border = np.array([by[k]["level"] == 1 for k in key])
for field in ("named", "vs_lost", "ent", "peak"):
    v = np.array([by[k][field] for k in key])
    auc = np.mean([[(a > b) + 0.5 * (a == b) for b in v[y]] for a in v[~y]])
    print(f"{field:8s} chance a nameable picture scores higher than an unnameable one: {auc:.2f}")
print("by eye, unnameable: borders", int(y[border].sum()), "of", int(border.sum()),
      "| plain", int(y[~border].sum()), "of", int((~border).sum()))
for name, lv in (("plain", -1), ("landmarks", 0), ("all walk points", 1)):
    v = [r["named"] for r in rs if r["level"] == lv]
    print(f"{name:16s} n {len(v):3d} median named {np.median(v):+.2f}  share below -0.5: {np.mean(np.array(v) < -0.5):.2f}")
v = np.array([by[k]["named"] for k, b in zip(key, border) if b])
print(f"{'walk borders':16s} n {len(v):3d} median named {np.median(v):+.2f}  share below -0.5: {np.mean(v < -0.5):.2f}")
