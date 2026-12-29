"""Systematic hunt for places between trained areas. The only text input is the empty prompt.

The sampler is deterministic, so noise -> picture is a fixed map. With the empty prompt each noise falls into one of the
model's own areas (a car, a house, a crowd). Walk from one area to another and the picture flips somewhere: that flip is
the border. Bisection finds it, and the picture there belongs to neither side.

level 0  landmarks: plain noises, the trained areas
level 1  borders between distant landmarks
level 2+ borders between the least nameable borders of the level before (between the betweens)
control  plain noises, same count as one level, to check that borders really are less nameable

Every point is an exact mix of landmark noises, stored as {landmark: weight}, so it can be revisited and mapped.
python borders.py [smoke | level1]
"""
import json, sys, time
import numpy as np, torch
from names import Namer, namedness
from offgrid import Lab, ROOT

SMOKE = "smoke" in sys.argv
OUT = ROOT / ("borders_smoke" if SMOKE else "borders")
(OUT / "images").mkdir(parents=True, exist_ok=True)
LOG = OUT / "log.jsonl"
N_LAND, DEGREE, BISECT = (4, 1, 3) if SMOKE else (24, 3, 4)
SEEDS_PER_LEVEL, LEVELS, N_CONTROL = (4, 1, 2) if SMOKE else (16, 3, 100)
if "level1" in sys.argv:  # level 1 does not depend on the naming score
    LEVELS = 1
STEPS = 20


class Explorer:
    def __init__(self):
        self.lab = Lab()
        self.done = {r["id"]: r for r in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else {}
        self.namer = Namer(self.lab.clip, self.lab.cp)
        self.norm = json.loads((ROOT / "borders" / "norm.json").read_text())  # from plain samples, see rescore.py

    def noise(self, mix):
        z = sum(w * torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(int(k))) for k, w in mix.items())
        return z / np.sqrt(sum(w * w for w in mix.values()))  # stays an ordinary Gaussian sample

    @torch.no_grad()
    def visit(self, rid, level, mix, **extra):
        if rid not in self.done:
            t0 = time.time()
            pipe = self.lab.pipe
            img = pipe(prompt_embeds=self.lab.empty[None].half(), latents=self.noise(mix).half().cuda(),
                       num_inference_steps=STEPS, guidance_scale=1.0).images[0]
            s, e = self.lab.score(img)
            name = self.namer(img)
            path = OUT / "images" / f"{rid}.png"
            img.save(path)
            np.save(path.with_suffix(".npy"), e)
            rec = dict(id=rid, level=level, mix=mix, named=namedness(name, self.norm), **name, path=path.relative_to(ROOT).as_posix(), steps=STEPS,
                       scheduler="DPMSolverMultistep", versions=self.lab.versions, contrast=s["contrast"],
                       p_junk=s["p_junk"], broken=s["reject"] in ("blank", "noise"),
                       seconds=round(time.time() - t0, 1), **extra)
            with LOG.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.done[rid] = rec
            print(rid, rec["named"], rec["name"], rec["seconds"], flush=True)
        return self.done[rid]


def emb(r):
    return np.load(OUT / "images" / f"{r['id']}.npy")


def blend(a, b, t):
    """Great-circle walk between two mixes."""
    keys = set(a) | set(b)
    va, vb = (np.array([m.get(k, 0.0) for k in keys]) for m in (a, b))
    va, vb = va / np.linalg.norm(va), vb / np.linalg.norm(vb)
    th = np.arccos(np.clip(va @ vb, -1, 1))
    v = va if th < 1e-6 else (np.sin((1 - t) * th) * va + np.sin(t * th) * vb) / np.sin(th)
    return {k: float(x) for k, x in zip(keys, v) if abs(x) > 1e-9}


def distant_pairs(recs, degree):
    """Most different pairs first, each point used at most `degree` times."""
    E = np.array([emb(r) for r in recs])
    D = 1 - E @ E.T
    used, pairs = [0] * len(recs), []
    for i, j in sorted(zip(*np.triu_indices(len(recs), 1)), key=lambda p: -D[p]):
        if used[i] < degree and used[j] < degree:
            pairs.append((recs[i], recs[j]))
            used[i] += 1
            used[j] += 1
    return pairs


def find_border(x, a, b, level, n):
    """Coarse walk, then keep halving the step where the picture changes most."""
    def at(t):
        return x.visit(f"L{level}_{n:02d}_{round(t * 1024):04d}", level, blend(a["mix"], b["mix"], t),
                       t=t, sides=[a["id"], b["id"]])
    line = [(0.0, a), *[(t, at(t)) for t in (0.25, 0.5, 0.75)], (1.0, b)]
    jumps = [1 - float(emb(p[1]) @ emb(q[1])) for p, q in zip(line, line[1:])]
    k = int(np.argmax(jumps))
    lo, hi = line[k], line[k + 1]
    for _ in range(BISECT):
        t = (lo[0] + hi[0]) / 2
        mid = (t, at(t))
        left, right = (1 - float(emb(p[1]) @ emb(mid[1])) for p in (lo, hi))
        lo, hi = (lo, mid) if left > right else (mid, hi)
    return [lo[1], hi[1]]


def least_nameable(recs, n):
    """One per walk, and no look-alikes: unrelated pictures score about 0.1, near-identical ones about 0.75."""
    kept, walks = [], set()
    for r in sorted(recs, key=lambda r: r["named"]):
        walk = r["id"].rsplit("_", 1)[0]
        if len(kept) < n and walk not in walks and not r["broken"] and all(float(emb(r) @ emb(k)) < 0.6 for k in kept):
            kept.append(r)
            walks.add(walk)
    return kept


if __name__ == "__main__":
    x = Explorer()
    front = [x.visit(f"L0_{s}", 0, {str(s): 1.0}) for s in range(9000, 9000 + N_LAND)]
    for level in range(1, LEVELS + 1):
        for n, (a, b) in enumerate(distant_pairs(front, DEGREE)):
            find_border(x, a, b, level, n)
        found = [r for r in x.done.values() if r["level"] == level]
        front = least_nameable(found, SEEDS_PER_LEVEL)
        print(f"== level {level}: {len(found)} visited, median named {np.median([r['named'] for r in found]):+.2f}", flush=True)
    for s in range(N_CONTROL):
        x.visit(f"control_{s:03d}", -1, {str(20000 + s): 1.0})
    for level in sorted({r["level"] for r in x.done.values()}):
        p = [r["named"] for r in x.done.values() if r["level"] == level]
        print("level", level, "n", len(p), "median named", round(float(np.median(p)), 3))
