"""gallery/latent_space.html: picked images as a 3D map with named areas. One self-contained file (three.js inlined)."""
import base64, io, json
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from offgrid import ROOT, WORDS, done, emb, stats

recs = [done()[i] for i in (ROOT / "picks.txt").read_text().split()]
E = np.array([emb(r) for r in recs])
labels = KMeans(n_clusters=5, n_init=20, random_state=0).fit_predict(E)

# areas.json: [[name, description, [member ids used to recognise the cluster]]], written after looking at the clusters
areas_file = ROOT / "areas.json"
named = json.loads(areas_file.read_text(encoding="utf-8")) if areas_file.exists() else []
COLORS = ["#64d2ff", "#ff9f0a", "#bf5af2", "#30d158", "#ff375f"]
areas = []
for k in range(5):
    ids = {r["id"] for r, c in zip(recs, labels) if c == k}
    hit = max(named, key=lambda a: len(ids & set(a[2])) / len(ids | set(a[2])), default=None)
    areas.append(dict(name=hit[0] if hit else f"Area {k + 1}", about=hit[1] if hit else "", color=COLORS[k]))


def pca3(M):
    M = np.asarray(M, float)
    M = M - M.mean(0)
    _, s, vt = np.linalg.svd(M, full_matrices=False)
    P = M @ vt[:3].T
    d = np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    P = P * d ** -0.4  # compress distance from the centre so the crowded middle opens up
    return (P / np.abs(P).max()).round(4).tolist(), round(float((s[:3] ** 2).sum() / (s ** 2).sum()) * 100)


knobs, knob_var = pca3([r["x"] for r in recs])
looks, look_var = pca3(E)


def jpg(r):
    b = io.BytesIO()
    Image.open(ROOT / r["path"]).resize((384, 384), Image.LANCZOS).save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


ORIGIN = {"init": "one of the evenly spread starting points", "active": "proposed by the guided search",
          "random": "from the random comparison", "more": "from the second batch",
          "fresh-active": "a guided-search setting replayed on new noise",
          "fresh-random": "a random-search setting replayed on new noise"}
points = []
for n, r in enumerate(recs):
    total = sum(r["weights"]) or 1
    mix = sorted(zip(WORDS, (w / total for w in r["weights"])), key=lambda t: -t[1])
    a, m = r["angle_deg"], r["mirror"]
    points.append(dict(
        img=jpg(r), knobs=knobs[n], looks=looks[n], area=int(labels[n]), angle=round(a), mirror=round(m, 2),
        seed=r["seed"], mix=[[w, round(v * 100)] for w, v in mix],
        title=f"{mix[0][0].title()} + {mix[1][0]}",
        text=("A gentle pull toward the words, so the noise decides much of the picture. " if a < 55 else
              "A firm pull toward the word mix. " if a < 85 else "A very hard push, past where ordinary prompts sit. ")
        + ("Almost no mirroring, so it flows freely." if m < 0.15 else
           "Some mirroring of the noise." if m < 0.35 else "Strongly mirrored noise gives it the symmetry.")
        + f" It is {ORIGIN.get(r['arm'], r['arm'])}."))

st = stats()
data = dict(points=points, areas=areas, var=dict(knobs=knob_var, looks=look_var),
            share=dict(active=round(st["active"]["share"] * 100), random=round(st["random"]["share"] * 100),
                       fa=round(st["active"]["fresh_share"] * 100), fr=round(st["random"]["fresh_share"] * 100)))
page = (ROOT / "space.html").read_text(encoding="utf-8")
html = (page.replace("/*THREE*/", (ROOT / "vendor" / "three.min.js").read_text(encoding="utf-8"))
        .replace("/*DATA*/null", json.dumps(data)))
(ROOT / "gallery" / "latent_space.html").write_text(html, encoding="utf-8")
print(len(points), "points", len(html) // 1024, "KB")
for k in range(5):
    print(k, areas[k]["name"], [i for i, c in enumerate(labels) if c == k])
