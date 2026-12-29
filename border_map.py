"""borders/map.html: the border search drawn as it happened. One self-contained file. Safe to run while searching.

Floor position = between which two pictures, and how far along the walk. Height = how hard to name.
"""
import base64, io, json, random
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
B = ROOT / "borders"
recs = {}
for line in (B / "log.jsonl").read_text().splitlines():
    try:
        r = json.loads(line)
        recs[r["id"]] = r
    except ValueError:
        pass  # the search may be writing this line right now
emb = {k: np.load((ROOT / r["path"]).with_suffix(".npy")) for k, r in recs.items()}

# trained areas on the floor, placed so that look-alikes are near
land = [k for k, r in recs.items() if r["level"] == 0]
M = np.array([emb[k] for k in land])
M = M - M.mean(0)
P = M @ np.linalg.svd(M, full_matrices=False)[2][:2].T
P *= (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9) ** -0.5
P *= 3.4 / np.linalg.norm(P, axis=1).max()
for _ in range(300):  # push apart the ones that overlap
    d = P[:, None] - P[None]
    n = np.linalg.norm(d, axis=2) + np.eye(len(P))
    P += 0.05 * (d / n[..., None] * np.clip(0.9 - n, 0, None)[..., None]).sum(1)
pos = {k: (float(x), 0.0, float(z)) for k, (x, z) in zip(land, P)}

walks = {}
for k, r in recs.items():
    if r["level"] > 0:
        walks.setdefault(k.rsplit("_", 1)[0], []).append(k)
for key in sorted(walks, key=lambda w: recs[walks[w][0]]["level"]):
    for k in walks[key]:
        a, b = (pos[s] for s in recs[k]["sides"])
        t = recs[k]["t"]
        pos[k] = ((1 - t) * a[0] + t * b[0], float(np.clip(-recs[k]["named"] / 2, 0, 1)) * 2.6,
                  (1 - t) * a[2] + t * b[2])


def jpg(k):
    b = io.BytesIO()
    Image.open(ROOT / recs[k]["path"]).convert("RGB").resize((256, 256), Image.LANCZOS).save(b, "JPEG", quality=74)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


borders = [ks[-1] for ks in walks.values()]  # last step of each bisection, all levels
plain = [k for k, r in recs.items() if r["level"] == -1]
rng = random.Random(3)
shown_plain, shown_border = rng.sample(plain, min(8, len(plain))), rng.sample(borders, min(8, len(borders)))
ids = land + [k for ks in walks.values() for k in ks] + shown_plain
index = {k: i for i, k in enumerate(ids)}
points = [dict(lv=recs[k]["level"], p=[round(v, 3) for v in pos.get(k, (0, 0, 0))], img=jpg(k), named=recs[k]["named"],
               name=recs[k]["name"], t=recs[k].get("t")) for k in ids]
walk_list = []
for ks in walks.values():
    a, b = recs[ks[0]]["sides"]
    order = [a, *sorted(ks, key=lambda k: recs[k]["t"]), b]
    walk_list.append(dict(lv=recs[ks[0]]["level"], ids=[index[k] for k in order], border=index[ks[-1]]))

def thumb(k):
    v = np.asarray(Image.open(ROOT / recs[k]["path"]).convert("L").resize((24, 24), Image.LANCZOS), float).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


hardest, used = [], set()
for k in sorted((k for ks in walks.values() for k in ks), key=lambda k: recs[k]["named"]):
    w = k.rsplit("_", 1)[0]
    if len(hardest) < 40 and w not in used and all(float(emb[k] @ emb[h]) < 0.6 and float(thumb(k) @ thumb(h)) < 0.6 for h in hardest):
        hardest.append(k)
        used.add(w)

def eye(plain_group):
    """Unnameable by eye, from both shuffled tests."""
    hit = total = 0
    for n in ("", "2"):
        key, un = (json.loads((B / f"blind{n}_{f}.json").read_text()) for f in ("key", "labels"))
        for i, k in enumerate(key):
            if (recs[k]["level"] == -1) == plain_group:
                total += 1
                hit += i in un
    return [hit, total]


def scenes(lv):
    """How many different scenes the borders of one level really hold."""
    group = [ks[-1] for ks in walks.values() if recs[ks[-1]]["level"] == lv]
    kept = []
    for k in group:
        if all(float(emb[k] @ emb[h]) < 0.6 and float(thumb(k) @ thumb(h)) < 0.6 for h in kept):
            kept.append(k)
    return [len(kept), len(group)]


share = lambda ks: round(100 * float(np.mean([recs[k]["named"] < -0.5 for k in ks])))
data = dict(points=points, walks=walk_list, hardest=[index[k] for k in hardest],
            plain=[index[k] for k in shown_plain], borders=[index[k] for k in shown_border],
            eye=dict(border=eye(False), plain=eye(True)), scenes=scenes(3), score=dict(border=share(borders), plain=share(plain)),
            counts={str(v): sum(r["level"] == v for r in recs.values()) for v in (-1, 0, 1, 2, 3)})
def small(r):
    b = io.BytesIO()
    Image.open(ROOT / r["path"]).convert("RGB").resize((220, 220), Image.LANCZOS).save(b, "JPEG", quality=76)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def log(name):
    f = ROOT / name / "log.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


bent, faded = log("bend"), {(r["base"], r["amount"]): r for r in log("fade")}
pushed = {(r["base"], r["axis"], r["sigma"]): r for r in bent}
data["bend"] = []
for kind, base in dict.fromkeys((r["kind"], r["base"]) for r in bent):
    if (base, 1.0) in faded:
        cells = [recs[base], pushed[base, 0, -15], pushed[base, 0, 15], pushed[base, 1, 15], faded[base, 1.0]]
        data["bend"].append(dict(kind=kind, imgs=[small(c) for c in cells]))
page = (ROOT / "border_map.html").read_text(encoding="utf-8")
html = (page.replace("/*THREE*/", (ROOT / "vendor" / "three.min.js").read_text(encoding="utf-8"))
        .replace("/*DATA*/null", json.dumps(data)))
(B / "map.html").write_text(html, encoding="utf-8")
print(data["counts"], len(walk_list), "walks", len(html) // 1024, "KB")
