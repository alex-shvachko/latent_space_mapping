"""Push the model's inner activations along its own main axes, in fixed steps, at borders and at plain samples.

The axes are principal components of the UNet's middle block over plain samples (h-space PCA, after Haas et al. 2023):
no words and no random directions. Strength is in standard deviations; ordinary samples mostly stay within about 2.
python bend.py [smoke]
"""
import json, sys, time
import numpy as np, torch
from PIL import Image, ImageDraw
from borders import Explorer
from names import namedness
from offgrid import ROOT

SMOKE = "smoke" in sys.argv
OUT = ROOT / ("bend_smoke" if SMOKE else "bend")
(OUT / "images").mkdir(parents=True, exist_ok=True)
LOG = OUT / "log.jsonl"
N_PCA, N_BASE, COMPS, SIGMAS = (6, 1, 1, [-40, -15, 15, 40]) if SMOKE else (48, 6, 4, [-15, -6, 6, 15])
STEPS = 20

x = Explorer()
pipe = x.lab.pipe
src = [json.loads(l) for l in (ROOT / "borders" / "log.jsonl").read_text().splitlines()]
state = dict(step=0, push=None, record=None)


def hook(module, inputs, out):
    i = state["step"]
    state["step"] += 1
    if state["record"] is not None:
        state["record"].append(out[0].float().cpu())
    if state["push"] is not None:
        return out + state["push"][i].to(out)


pipe.unet.mid_block.register_forward_hook(hook)


@torch.no_grad()
def render(mix, push=None, record=None):
    state.update(step=0, push=push, record=record)
    img = pipe(prompt_embeds=x.lab.empty[None].half(), latents=x.noise(mix).half().cuda(),
               num_inference_steps=STEPS, guidance_scale=1.0).images[0]
    assert state["step"] == STEPS
    return img


def axes():
    """Top components of the whole 20-step activation path, each scaled to one standard deviation."""
    path = OUT / "axes.pt"
    if path.exists():
        return torch.load(path)
    H = []
    for s in range(N_PCA):
        rec = []
        render({str(30000 + s): 1.0}, record=rec)
        H.append(torch.stack(rec))
        print("axis sample", s, flush=True)
    H = torch.stack(H)
    shape = H.shape[1:]
    H = H.flatten(1)
    H -= H.mean(0)
    val, vec = torch.linalg.eigh(H @ H.T)
    out = []
    for k in range(COMPS):
        i = len(val) - 1 - k
        v = H.T @ vec[:, i] / val[i].sqrt()
        out.append((v * (val[i] / (len(H) - 1)).sqrt()).reshape(shape))
    print("share of variation per axis:", [round(float(val[-1 - k] / val.sum()), 3) for k in range(COMPS)], flush=True)
    torch.save(out, path)
    return out


def thumb(r):
    v = np.asarray(Image.open(ROOT / r["path"]).convert("L").resize((24, 24), Image.LANCZOS), float).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-9)


def emb(r):
    return np.load((ROOT / r["path"]).with_suffix(".npy"))


def bases():
    """The least nameable borders that are different scenes, and as many plain samples taken in order."""
    last = {}
    for r in src:
        if r["level"] > 0:
            last[r["id"].rsplit("_", 1)[0]] = r
    kept = []
    for r in sorted(last.values(), key=lambda r: r["named"]):
        if len(kept) < N_BASE and not r["broken"] and all(
                float(emb(r) @ emb(k)) < 0.6 and float(thumb(r) @ thumb(k)) < 0.6 for k in kept):
            kept.append(r)
    plain = sorted((r for r in src if r["level"] == -1), key=lambda r: r["id"])[:N_BASE]
    return [("border", r) for r in kept] + [("plain", r) for r in plain]


done = {r["id"]: r for r in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else {}
V, B = axes(), bases()
for kind, base in B:
    for k in range(len(V)):
        for s in SIGMAS:
            rid = f"{base['id']}_a{k}_{s:+d}"
            if rid in done:
                continue
            t0 = time.time()
            img = render(base["mix"], push=s * V[k])
            score, e = x.lab.score(img)
            name = x.namer(img)
            path = OUT / "images" / f"{rid}.png"
            img.save(path)
            np.save(path.with_suffix(".npy"), e)
            rec = dict(id=rid, base=base["id"], kind=kind, axis=k, sigma=s, mix=base["mix"],
                       named=namedness(name, x.norm), **name, broken=score["reject"] in ("blank", "noise"),
                       path=path.relative_to(ROOT).as_posix(), seconds=round(time.time() - t0, 1))
            with LOG.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done[rid] = rec
            print(rid, rec["named"], rec["name"], rec["broken"], rec["seconds"], flush=True)

for kind in ("border", "plain"):
    for a in [0, *sorted({abs(s) for s in SIGMAS})]:
        rs = [r for k, r in B if k == kind] if a == 0 else [r for r in done.values() if r["kind"] == kind and abs(r["sigma"]) == a]
        v = np.array([r["named"] for r in rs])
        print(f"{kind:6s} strength {a}: n {len(v):3d} median named {np.median(v):+.2f}  below -0.5: {np.mean(v < -.5):.0%}  broken {sum(r['broken'] for r in rs)}")

cols = sorted([*SIGMAS, 0])
for k in range(len(V)):
    sheet = Image.new("RGB", (len(cols) * 256, len(B) * 256))
    draw = ImageDraw.Draw(sheet)
    for y, (kind, base) in enumerate(B):
        for c, s in enumerate(cols):
            r = base if s == 0 else done[f"{base['id']}_a{k}_{s:+d}"]
            sheet.paste(Image.open(ROOT / r["path"]).resize((256, 256)), (c * 256, y * 256))
            draw.rectangle((c * 256, y * 256, c * 256 + 90, y * 256 + 13), fill="black")
            draw.text((c * 256 + 3, y * 256 + 1), f"{kind} {s:+d}", fill="yellow")
    sheet.save(OUT / f"sheet_axis{k}.jpg", quality=88)
print("done", flush=True)
