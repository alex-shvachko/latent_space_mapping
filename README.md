# latent_space_mapping

A home project: looking for pictures in Stable Diffusion 1.5 that sit **between** the things it learned to draw.
No prompts, no fine-tuning, one old GTX 1070 (8 GB).

[![3D map of the border search](docs/map.jpg)](https://alex-shvachko.github.io/latent_space_mapping/borders/map.html)

**[Open the 3D map](https://alex-shvachko.github.io/latent_space_mapping/borders/map.html)**

## Between

Give the model an empty prompt and every patch of starting noise turns into something it knows: a street, a wedding,
a plate of food. The sampler is deterministic, so you can blend the noise of two very different pictures step by step and
watch one turn into the other. Somewhere on the way the picture flips. Halve the step a few times around that flip and you
land on the border, where the picture belongs to neither side.

A ruin on one side, a race car on the other:

![Walk from a ruin to a race car](docs/walk_arch.jpg)

Athletes on one side, a living room on the other:

![Walk from athletes to a living room](docs/walk_hand.jpg)

Then do it again between the strangest borders ("between the betweens"), three levels deep.

### Some borders (picked by eye)

![Border pictures](docs/borders.jpg)

### Does it work?

Partly. Border pictures and plain random samples were shuffled together and marked "no clear name" or not.

| No clear name        | Borders      | Plain samples |
| -------------------- | ------------ | ------------- |
| Judged by eye        | 19 of 72     | 6 of 72       |
| Automatic CLIP score | 64%          | 31%           |

Read it with this in mind:

- The "eye" is Claude, the AI that wrote the code with me. One judge, not a person, so treat it as a first check.
- Most borders still have a perfectly good name.
- Going deeper did not clearly help, and it repeats itself: the 24 borders of level 3 hold only 12 different scenes.
- The CLIP score is rough. Given one picture with a name and one without, it ranks them correctly 76% of the time.
- A border is still ordinary Gaussian noise. A random seed could land there, only rarely.
- The 3D map is a drawing of the search, not the true shape of latent space.

Every walk is clickable in the map:

![A walk opened in the map](docs/map_walk.jpg)

## Bending

A second way out: push the activations in the middle of the UNet along their own main axes (PCA, no words).

![Original, three pushes, and the layer removed](docs/bend.jpg)

It keeps the layout and changes what the things in it are. But the direction hardly matters: removing that layer
altogether gives much the same picture (DINOv2 similarity 0.64 to a strong push, against 0.66 between two different
pushes). So it loosens pictures more than it leads anywhere new.

## Chrome and ornament (the first try)

The first version steered with a blend of six words (chrome, filigree, fractal, liquid, geometry, ornament) and searched
8 settings with a Gaussian process (BoTorch). Pretty, but it is ordinary targeted generation, not exploration, which is why
the border search exists. Much of the symmetry comes from mirroring the starting noise.

![Chrome and ornament pictures](docs/ornament.jpg)

![3D map of 50 picked pictures](docs/latent_space.jpg)

Guided search against random search, 96 pictures each: 54% against 31% passed the quality bar. On new noise seeds that
became 47% against 42%, so most of the lead did not carry over. One run, small numbers.

## See it

In the browser, nothing to install:

- [The border search in 3D](https://alex-shvachko.github.io/latent_space_mapping/borders/map.html) (15 MB)
- [The chrome and ornament map](https://alex-shvachko.github.io/latent_space_mapping/gallery/latent_space.html)
- [The 50 picks](https://alex-shvachko.github.io/latent_space_mapping/gallery/index.html)

The same files are in `borders/` and `gallery/`, so a download works offline.

## Run it

Python 3.10 and an NVIDIA card with 8 GB. Written and run on Windows.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python offgrid.py download   # about 4 GB into models/
```

| Script | What it does |
| --- | --- |
| `borders.py` | the border search (`borders.py smoke` for a quick test) |
| `border_map.py` | builds `borders/map.html` |
| `bend.py`, then `fade.py` | pushes along the middle-layer axes, then removes the layer to compare |
| `offgrid.py baselines`, `search`, `confirm`, `gallery` | the first, word-steered run (`gallery` empties `gallery/`, so run `space.py` after it) |
| `space.py` | builds `gallery/latent_space.html` |
| `names.py` | the "does this picture have a name" score |
| `between.py` | early probes without words |
| `rescore.py`, `naming_test.py` | how the score was chosen (`rescore.py` rewrites the log) |
| `more.py`, `sheet.py` | extra candidates and contact sheets |

The searches resume: anything already in a `log.jsonl` is skipped. To start over, move that log away.
`borders.py` also reads `borders/norm.json`, so keep it.

## What is in here

| Folder | Contents |
| --- | --- |
| `borders/` | 705 pictures: 24 areas, 581 walk points, 100 plain samples, plus both shuffled tests |
| `runs/` | 408 pictures from the word-steered run |
| `runs_random_directions/` | an earlier attempt with random text directions, which barely steered anything |
| `bend/`, `fade/` | 192 bent pictures and 48 with the layer turned down |
| `between_probe/` | the first wordless probes |
| `borders_smoke/`, `bend_smoke/` | small test runs |
| `gallery/` | the 50 picks and their 3D page |

Each `log.jsonl` has one line per picture with the noise mix or settings that made it and its scores. The `.npy` next to
a picture is its DINOv2 embedding. Pictures are stored as JPEG (quality 92) to keep the repo small; the logs hold what is
needed to make them again.

## Models

Model files are not included. The scripts download
[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CreativeML OpenRAIL-M),
[CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) and
[DINOv2 small](https://huggingface.co/facebook/dinov2-small). The 3D pages use
[three.js](https://threejs.org) (MIT). Every picture here is model output.
