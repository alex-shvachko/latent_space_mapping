"""Which score separates pictures that have a name from pictures that do not? Labels were set by eye before scoring. CPU only."""
import os
from pathlib import Path
ROOT = Path(__file__).parent
os.environ.setdefault("HF_HOME", str(ROOT / "models"))
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel, CLIPProcessor

torch.set_num_threads(6)
S, B, P = ROOT / "borders_smoke/images", ROOT / "runs_random_directions/images", ROOT / "between_probe"
def find(d, n):
    """png where the run was made, jpg in the repository copy."""
    return next(q for q in (d / f"{n}.png", d / f"{n}.jpg") if q.exists())


NAMED = [find(S, n) for n in ("L0_9000", "L0_9002", "L0_9003", "control_000", "control_001", "L1_00_0768", "L1_01_0128")] + \
        [find(B, f"base_{n}") for n in ("empty_s2001", "rot90b_s2001", "empty_s2002", "rot90_s2002", "rot90b_s1234")]
UNNAMED = [find(S, f"L1_{n}") for n in ("00_0512", "00_0544", "00_0576", "01_0160", "01_0192", "01_0256")] + \
          [find(P, f"bend_{i}") for i in (0, 3, 5)]

THINGS = """person;face;crowd of people;sports player;wedding;child;hand;dog;cat;bird;horse;fish;insect;cow;sheep;car;truck;
bus;motorcycle;bicycle;train;airplane;boat;house;building;church;bridge;tower;street;city skyline;room;kitchen;bedroom;bathroom;
office;shop;chair;table;sofa;bed;lamp;door;window;plate of food;cake;bread;fruit;vegetables;pizza;cup of coffee;bottle;flower;
bouquet;tree;forest;garden;grass field;mountain;beach;sea;river;waterfall;sky with clouds;sunset;snow;desert;rocks;dress;shirt;
shoes;hat;bag;jewelry;watch;ring;book;newspaper;sign with text;poster;map;logo;screenshot;chart;computer;phone;camera;television;
toy;doll;ball;guitar;piano;clock;tool;machine;engine;gun;knife;painting of a person;drawing of a person;cartoon character;statue;
fabric;carpet;brick wall;wood planks;tiles;box;furniture;fence;road;stage concert;swimming pool;stadium""".replace("\n", "").split(";")

clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval()
cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
CLS = "facebook/dinov2-small-imagenet1k-1-layer"
dino, dp = AutoModelForImageClassification.from_pretrained(CLS).eval(), AutoImageProcessor.from_pretrained(CLS)
unit = lambda x: torch.nn.functional.normalize(x, dim=-1)


@torch.no_grad()
def text(prompts):
    return unit(clip.text_projection(clip.text_model(**cp(text=prompts, return_tensors="pt", padding=True)).pooler_output))


T = text([f"a photo of a {t}" for t in THINGS])
LOST = text(["an unidentifiable object", "a strange thing that does not exist", "a surreal collage of unrelated things",
             "an abstract image with no recognizable subject", "a confusing picture"])


@torch.no_grad()
def scores(path):
    im = Image.open(path).convert("RGB")
    w = im.width
    views = [im, im.transpose(Image.FLIP_LEFT_RIGHT), im.crop((0, 0, int(w * .8), int(w * .8))),
             im.crop((int(w * .2), int(w * .2), w, w)), im.crop((int(w * .1), int(w * .1), int(w * .9), int(w * .9)))]
    f = unit(clip.visual_projection(clip.vision_model(cp(images=views, return_tensors="pt").pixel_values).pooler_output))
    sim = f @ T.T
    p = (100 * sim).softmax(-1)
    q = dino(**dp(images=views, return_tensors="pt")).logits.softmax(-1)
    ent = lambda r: float(-(r * (r + 1e-9).log()).sum())
    return dict(clip_best=float(sim[0].max()), clip_conf=float(p[0].max()), clip_ent=-ent(p.mean(0)),
                clip_vs_lost=float(sim[0].max() - (f[0] @ LOST.T).max()), dino_conf=float(q[0].max()), dino_ent=-ent(q.mean(0)),
                _name=THINGS[int(p.mean(0).argmax())])


if __name__ == "__main__":
    rows = [(1, p, scores(p)) for p in NAMED] + [(0, p, scores(p)) for p in UNNAMED]
    keys = [k for k in rows[0][2] if k[0] != "_"]
    for y, p, s in rows:
        print("NAMED  " if y else "unnamed", f"{p.stem:20s}", *(f"{s[k]:7.3f}" for k in keys), s["_name"])
    print("columns:", keys)
    for k in keys:
        a, b = ([s[k] for y, _, s in rows if y == v] for v in (1, 0))
        print(f"{k:13s} chance a named picture scores higher than an unnamed one: {np.mean([[x > z for z in b] for x in a]):.2f}")
