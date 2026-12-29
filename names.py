"""Does a picture have a name? Two CLIP measures, taken over five crops and flips. CLIP is only a judge here.

vs_lost: match to the closest everyday thing minus match to "I can't tell what this is".
ent:     negative entropy of the guess across crops (high = CLIP is sure).
"""
import torch
from PIL import Image

THINGS = """person;face;crowd of people;sports player;wedding;child;hand;dog;cat;bird;horse;fish;insect;cow;sheep;car;truck;
bus;motorcycle;bicycle;train;airplane;boat;house;building;church;bridge;tower;street;city skyline;room;kitchen;bedroom;bathroom;
office;shop;chair;table;sofa;bed;lamp;door;window;plate of food;cake;bread;fruit;vegetables;pizza;cup of coffee;bottle;flower;
bouquet;tree;forest;garden;grass field;mountain;beach;sea;river;waterfall;sky with clouds;sunset;snow;desert;rocks;dress;shirt;
shoes;hat;bag;jewelry;watch;ring;book;newspaper;sign with text;poster;map;logo;screenshot;chart;computer;phone;camera;television;
toy;doll;ball;guitar;piano;clock;tool;machine;engine;gun;knife;painting of a person;drawing of a person;cartoon character;statue;
fabric;carpet;brick wall;wood planks;tiles;box;furniture;fence;road;stage concert;swimming pool;stadium""".replace("\n", "").split(";")
LOST = ["an unidentifiable object", "a strange thing that does not exist", "a surreal collage of unrelated things",
        "an abstract image with no recognizable subject", "a confusing picture"]
unit = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)


class Namer:
    def __init__(self, clip, cp):
        self.clip, self.cp = clip, cp
        self.things = self.text([f"a photo of a {t}" for t in THINGS])
        self.lost = self.text(LOST)

    @torch.no_grad()
    def text(self, prompts):
        t = self.cp(text=prompts, return_tensors="pt", padding=True).to(self.clip.device)
        return unit(self.clip.text_projection(self.clip.text_model(**t).pooler_output))

    @torch.no_grad()
    def __call__(self, img):
        w = img.width
        views = [img, img.transpose(Image.FLIP_LEFT_RIGHT)] + [
            img.crop((int(w * a), int(w * a), int(w * b), int(w * b))) for a, b in ((0, .8), (.2, 1), (.1, .9))]
        px = self.cp(images=views, return_tensors="pt").pixel_values.to(self.clip.device, self.clip.dtype)
        f = unit(self.clip.visual_projection(self.clip.vision_model(pixel_values=px).pooler_output))
        sim = f @ self.things.T
        p = (100 * sim).softmax(-1).mean(0)
        return dict(vs_lost=round(float(sim[0].max() - (f[0] @ self.lost.T).max()), 4),
                    ent=round(float((p * (p + 1e-9).log()).sum()), 4), name=THINGS[int(p.argmax())])


def namedness(s, norm):
    """Both measures in standard deviations of plain samples, averaged. Low = has no name."""
    return round(sum((s[k] - norm[k][0]) / norm[k][1] for k in ("vs_lost", "ent")) / 2, 3)
