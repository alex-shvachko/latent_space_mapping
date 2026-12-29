"""Off-grid: search SD 1.5 latent space for unusual coherent abstract forms.

python offgrid.py download | baselines | search | confirm | gallery
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).parent
os.environ.setdefault("HF_HOME", str(ROOT / "models"))

import numpy as np
import torch
from PIL import Image

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP = "openai/clip-vit-large-patch14"
DINO = "facebook/dinov2-small"
STEPS, CFG, SIZE = 20, 7.5, 512
# Six fixed directions: empty prompt -> one word. (Random directions did not steer the model at all.)
WORDS = ["chrome", "filigree", "fractal", "liquid", "geometry", "ornament"]
NOISE_SEED, SOBOL_SEED = 1234, 0
FRESH_SEEDS = [2001, 2002, 2003]
N_INIT, ROUNDS, BATCH, N_EXPLORE = 64, 6, 16, 3
ANGLE = (30.0, 110.0)  # degrees from the empty prompt
MAX_MIRROR = 0.6  # near 1.0 the noise turns into blocky glitch art
OUT = ROOT / "runs"
LOG = OUT / "log.jsonl"
DUP = 0.90  # DINOv2 cosine above this = same picture


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(SD, allow_patterns=[
        "model_index.json", "scheduler/*", "feature_extractor/*", "tokenizer/*", "*/config.json",
        "unet/*.fp16.safetensors", "vae/*.fp16.safetensors", "text_encoder/*.fp16.safetensors"])
    for repo in (CLIP, DINO):
        snapshot_download(repo, allow_patterns=["*.json", "*.txt", "model.safetensors"])


# ---------- scoring prompts ----------
ART = [
    "an intricate polished metal abstract sculpture", "ornate filigree metalwork, abstract ornament",
    "a recursive fractal structure", "flowing liquid chrome, abstract", "complex sacred geometry, abstract art",
    "a mysterious beautiful abstract form",
]
CONCRETE = [
    "a photo of a person", "a human face", "a photo of an animal", "a photo of a building", "a landscape photograph",
    "a photo of a room", "a photo of a vehicle", "a photo of food", "a photo of clothing", "a photo of furniture",
    "a page of text", "a logo with letters", "a poster with words", "a map or diagram",
    "a photo of an everyday household object", "a photo of plants and flowers",
]
JUNK = ["random noise and static", "a blank plain background", "a blurry out of focus smudge",
        "a low quality corrupted jpeg", "a dull flat fabric texture"]


class Lab:
    def __init__(self):
        from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoImageProcessor
        import diffusers, transformers
        os.environ["HF_HUB_OFFLINE"] = "1"
        p = StableDiffusionPipeline.from_pretrained(SD, torch_dtype=torch.float16, variant="fp16",
                                                    safety_checker=None, requires_safety_checker=False,
                                                    local_files_only=True)
        p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config)
        p.set_progress_bar_config(disable=True)
        self.pipe = p.to("cuda")
        self.clip = CLIPModel.from_pretrained(CLIP, dtype=torch.float16, local_files_only=True).to("cuda").eval()
        self.cp = CLIPProcessor.from_pretrained(CLIP, local_files_only=True)
        self.dino = AutoModel.from_pretrained(DINO, local_files_only=True).to("cuda").eval()
        self.dp = AutoImageProcessor.from_pretrained(DINO, local_files_only=True)
        self.versions = {"sd": SD, "clip": CLIP, "dino": DINO, "torch": torch.__version__,
                         "diffusers": diffusers.__version__, "transformers": transformers.__version__}
        with torch.no_grad():
            t = self.cp(text=ART + CONCRETE + JUNK, return_tensors="pt", padding=True).to("cuda")
            f = self.clip.text_model(**t).pooler_output
            f = self.clip.text_projection(f)
            self.text = torch.nn.functional.normalize(f.float(), dim=-1)
            ids = p.tokenizer("", padding="max_length", max_length=77, return_tensors="pt").input_ids.to("cuda")
            self.empty = p.text_encoder(ids)[0][0].float()  # 77x768
            ids = p.tokenizer(WORDS, padding="max_length", max_length=77, return_tensors="pt").input_ids.to("cuda")
            self.basis = p.text_encoder(ids)[0].float() - self.empty

    def cond(self, w, angle):
        """Rotate every token row of the empty-prompt embedding toward a direction, keeping row norms."""
        e = self.empty
        n = e.norm(dim=-1, keepdim=True)
        eh = e / n
        d = torch.einsum("i,ijk->jk", torch.tensor(w, dtype=torch.float32, device="cuda"), self.basis)
        d = d - (d * eh).sum(-1, keepdim=True) * eh
        u = torch.nn.functional.normalize(d, dim=-1)
        a = np.radians(angle)
        c = n * (np.cos(a) * eh + np.sin(a) * u)
        c[0] = e[0]  # start-of-text token is constant for every prompt
        return c

    def noise(self, seed, mirror):
        z = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(seed))
        m = z + mirror * z.flip(-1)
        return m * (z.norm() / m.norm())

    @torch.no_grad()
    def image(self, w, angle, mirror, seed):
        return self.pipe(prompt_embeds=self.cond(w, angle)[None].half(),
                         negative_prompt_embeds=self.empty[None].half(),
                         latents=self.noise(seed, mirror).half().cuda(),
                         num_inference_steps=STEPS, guidance_scale=CFG, height=SIZE, width=SIZE).images[0]

    @torch.no_grad()
    def score(self, img):
        px = self.cp(images=img, return_tensors="pt").pixel_values.to("cuda").half()
        f = self.clip.visual_projection(self.clip.vision_model(pixel_values=px).pooler_output)
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        sim = (f @ self.text.T)[0]
        prob = (100 * sim).softmax(0)
        na, nc = len(ART), len(CONCRETE)
        p_concrete, p_junk = prob[na:na + nc].sum().item(), prob[na + nc:].sum().item()
        aesthetic = sim[:na].topk(2).values.mean().item()

        d = self.dp(images=img, return_tensors="pt").to("cuda")
        emb = torch.nn.functional.normalize(self.dino(**d).pooler_output, dim=-1)[0].cpu().numpy()

        g = np.asarray(img.convert("L").resize((128, 128), Image.LANCZOS), dtype=np.float32) / 255
        contrast = float(g.std())
        x = g - g.mean()
        sym = float((x * x[:, ::-1]).sum() / ((x * x).sum() + 1e-6))
        ac = np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2).real
        ac = np.fft.fftshift(ac / (ac.flat[0] + 1e-6))
        yy, xx = np.mgrid[-64:64, -64:64]
        repeat = float(ac[np.hypot(yy, xx) > 8].max())
        hf = float(np.abs(np.diff(g, axis=1)).mean() / (contrast + 1e-6))

        reject = ("blank" if contrast < 0.07 else "noise" if hf > 0.75 else "junk" if p_junk > 0.35
                  else "object_or_text" if p_concrete > 0.55 else "")
        # aesthetic dominates; structure terms are small tie-breakers
        quality = (10 * (aesthetic - 0.18) + 0.15 * max(sym, 0) + 0.15 * max(repeat, 0)
                   + 0.5 * min(contrast, 0.3) - 0.5 * p_concrete - 0.5 * p_junk)
        if reject:
            quality = min(quality, 0.0) - 0.2
        return dict(quality=round(float(quality), 4), reject=reject, aesthetic=round(aesthetic, 4),
                    p_concrete=round(p_concrete, 3), p_junk=round(p_junk, 3), contrast=round(contrast, 3),
                    symmetry=round(sym, 3), repetition=round(repeat, 3)), emb

    def run(self, arm, x, seed, tag):
        """x = 8 values in [0,1]. Generate, score, log; skipped if already logged."""
        rid = f"{arm}_{tag}_s{seed}"
        if rid in done():
            return done()[rid]
        w = [float(v) for v in x[:6]]
        angle = ANGLE[0] + x[6] * (ANGLE[1] - ANGLE[0])
        mirror = float(x[7]) * MAX_MIRROR
        t = time.time()
        img = self.image(w, angle, mirror, seed)
        s, emb = self.score(img)
        path = OUT / "images" / f"{rid}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        np.save(OUT / "images" / f"{rid}.npy", emb)
        rec = dict(id=rid, arm=arm, x=[float(v) for v in x], weights=w, angle_deg=angle, mirror=mirror, seed=seed,
                   basis_words=WORDS, steps=STEPS, cfg=CFG, scheduler="DPMSolverMultistep",
                   versions=self.versions, seconds=round(time.time() - t, 1), path=path.relative_to(ROOT).as_posix(), **s)
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done()[rid] = rec
        print(rid, rec["quality"], rec["reject"], rec["seconds"], flush=True)
        return rec


_done = None


def done():
    global _done
    if _done is None:
        _done = {r["id"]: r for r in map(json.loads, LOG.read_text().splitlines())} if LOG.exists() else {}
    return _done


def baselines():
    lab = Lab()
    for seed in (NOISE_SEED, *FRESH_SEEDS):
        for i, word in enumerate([None, *WORDS]):
            w = [float(j == i - 1) for j in range(6)] if word else [1.0] * 6
            angle = 75 if word else ANGLE[0]
            lab.run("base", [*w, (angle - ANGLE[0]) / (ANGLE[1] - ANGLE[0]), 0.0], seed, word or "allwords30")


def propose(X, y, n, seed):
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    torch.manual_seed(seed)
    tx, ty = torch.tensor(X, dtype=torch.double), torch.tensor(y, dtype=torch.double)[:, None]
    gp = SingleTaskGP(tx, ty, outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    acq = qLogNoisyExpectedImprovement(gp, tx)
    bounds = torch.stack([torch.zeros(8), torch.ones(8)]).double()
    c, _ = optimize_acqf(acq, bounds, q=n, num_restarts=8, raw_samples=256, sequential=True)
    return c.numpy()


def search():
    from scipy.stats import qmc
    lab = Lab()
    pts = qmc.Sobol(d=8, seed=SOBOL_SEED).random(512)
    init = [lab.run("init", x, NOISE_SEED, f"{i:03d}") for i, x in enumerate(pts[:N_INIT])]
    history = list(init)
    for r in range(ROUNDS):
        ids = [f"active_r{r}_{i:02d}_s{NOISE_SEED}" for i in range(BATCH)]
        if all(i in done() for i in ids):
            history += [done()[i] for i in ids]
        else:
            cand = propose([h["x"] for h in history], [h["quality"] for h in history], BATCH - N_EXPLORE, r)
            explore = np.random.default_rng(100 + r).random((N_EXPLORE, 8))
            history += [lab.run("active", x, NOISE_SEED, f"r{r}_{i:02d}")
                        for i, x in enumerate(np.vstack([cand, explore]))]
        print(f"== round {r} done", flush=True)
    for i, x in enumerate(pts[N_INIT:N_INIT + ROUNDS * BATCH]):
        lab.run("random", x, NOISE_SEED, f"{i:03d}")


def emb(rec):
    return np.load((ROOT / rec["path"]).with_suffix(".npy"))


def threshold():
    return float(np.quantile([r["quality"] for r in done().values() if r["arm"] == "init"], 0.75))


def best(records, n):
    """Top-n by quality, skipping rejects and near-duplicates."""
    kept = []
    for r in sorted(records, key=lambda r: -r["quality"]):
        if len(kept) == n:
            break
        if not r["reject"] and all(float(emb(r) @ emb(k)) < DUP for k in kept):
            kept.append(r)
    return kept


def confirm():
    lab = Lab()
    for arm in ("active", "random"):
        for r in best([r for r in done().values() if r["arm"] == arm], 12):
            for s in FRESH_SEEDS:
                lab.run(f"fresh-{arm}", r["x"], s, r["id"])


def stats():
    t = threshold()
    out = {"threshold": round(t, 3)}
    for arm in ("active", "random"):
        rs = [r for r in done().values() if r["arm"] == arm]
        keep = [r for r in rs if not r["reject"] and r["quality"] >= t]
        distinct = best(keep, len(keep))
        E = np.array([emb(r) for r in keep]) if keep else np.zeros((0, 384))
        div = float((1 - E @ E.T)[np.triu_indices(len(E), 1)].mean()) if len(E) > 1 else 0.0
        fr = [r for r in done().values() if r["arm"] == f"fresh-{arm}"]
        out[arm] = dict(images=len(rs), keepers=len(keep), share=round(len(keep) / max(len(rs), 1), 3),
                        distinct=len(distinct), diversity=round(div, 3), fresh_images=len(fr),
                        fresh_share=round(sum(not r["reject"] and r["quality"] >= t for r in fr) / max(len(fr), 1), 3))
    return out


def gallery():
    """gallery/index.html from picks.txt (hand-picked ids), else the 24 best distinct images."""
    import shutil
    picks = ROOT / "picks.txt"
    recs = ([done()[i] for i in picks.read_text().split()] if picks.exists()
            else best([r for r in done().values() if r["arm"] != "base"], 24))
    G = ROOT / "gallery"
    shutil.rmtree(G, ignore_errors=True)
    G.mkdir()
    cells = []
    for n, r in enumerate(recs, 1):
        name = f"{n:02d}{Path(r['path']).suffix}"
        shutil.copy(ROOT / r["path"], G / name)
        cells.append(f'<a href="{name}"><img src="{name}" title="{r["id"]}"></a>')
    st = stats()
    rows = "".join(
        f"<tr><td>{name}</td><td>{st['active'][k]}</td><td>{st['random'][k]}</td></tr>" for k, name in [
            ("images", "images"), ("keepers", "keepers"), ("share", "share of keepers"),
            ("distinct", "distinct keepers"), ("diversity", "diversity (mean DINOv2 distance)"),
            ("fresh_share", "share still keepers on new seeds")])
    (G / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Off-grid</title><style>body{background:#0a0a0a;color:#aaa;"
        "font:14px system-ui;margin:24px}div{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));"
        "gap:10px}img{width:100%;display:block}td,th{padding:3px 14px;text-align:left}</style>"
        f"<div>{''.join(cells)}</div><h3>Active search vs random search</h3>"
        f"<table><tr><th></th><th>active</th><th>random</th></tr>{rows}</table>", encoding="utf-8")
    cols = 4
    sheet = Image.new("RGB", (cols * SIZE, -(-len(recs) // cols) * SIZE), "black")
    for i, r in enumerate(recs):
        sheet.paste(Image.open(ROOT / r["path"]), ((i % cols) * SIZE, (i // cols) * SIZE))
    sheet.save(G / "sheet.jpg", quality=92)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    {"download": download, "baselines": baselines, "search": search, "confirm": confirm,
     "gallery": gallery}[sys.argv[1]]()
