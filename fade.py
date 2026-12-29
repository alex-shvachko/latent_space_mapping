"""Turn the UNet's middle block down in steps (1 removes it, 2 reverses it) on the same 12 pictures as bend.py.

Checks whether a strong bend in any direction is just drowning that block out.
"""
import json
import numpy as np, torch
from borders import Explorer
from names import namedness
from offgrid import ROOT

OUT = ROOT / "fade"
(OUT / "images").mkdir(parents=True, exist_ok=True)
LOG = OUT / "log.jsonl"
x = Explorer()
pipe = x.lab.pipe
src = {r["id"]: r for r in map(json.loads, (ROOT / "borders" / "log.jsonl").read_text().splitlines())}
bent = [json.loads(l) for l in (ROOT / "bend" / "log.jsonl").read_text().splitlines()]
bases = list(dict.fromkeys((r["kind"], r["base"]) for r in bent))
amount = [0.0]
pipe.unet.mid_block.register_forward_hook(lambda module, inputs, out: out * (1 - amount[0]))
done = {r["id"] for r in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else set()

for kind, base in bases:
    for a in (0.5, 1.0, 1.5, 2.0):
        rid = f"{base}_fade{a}"
        if rid in done:
            continue
        amount[0] = a
        with torch.no_grad():
            img = pipe(prompt_embeds=x.lab.empty[None].half(), latents=x.noise(src[base]["mix"]).half().cuda(),
                       num_inference_steps=20, guidance_scale=1.0).images[0]
        score, e = x.lab.score(img)
        name = x.namer(img)
        path = OUT / "images" / f"{rid}.png"
        img.save(path)
        np.save(path.with_suffix(".npy"), e)
        rec = dict(id=rid, base=base, kind=kind, amount=a, named=namedness(name, x.norm), **name,
                   broken=score["reject"] in ("blank", "noise"), path=path.relative_to(ROOT).as_posix())
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rid, rec["named"], rec["name"], flush=True)

rs = [json.loads(l) for l in LOG.read_text().splitlines()]
E = lambda p: np.load((ROOT / p).with_suffix(".npy"))
for a in (0.5, 1.0, 1.5, 2.0):
    v = [r for r in rs if r["amount"] == a]
    like = np.median([float(E(r["path"]) @ E(b["path"])) for r in v for b in bent
                      if b["base"] == r["base"] and abs(b["sigma"]) == 15])
    print(f"fade {a}: looks like a strong bend {like:.2f} | median named {np.median([r['named'] for r in v]):+.2f} "
          f"| broken {sum(r['broken'] for r in v)}")
