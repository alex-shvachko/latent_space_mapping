"""80 new candidates: 56 variations of the picked images (jittered knobs, new noise) + 24 unexplored points."""
import numpy as np
from scipy.stats import qmc
from offgrid import Lab, ROOT, SOBOL_SEED, done

picks = [done()[i] for i in (ROOT / "picks.txt").read_text().split()][:24]
rng = np.random.default_rng(5)
lab = Lab()
for i in range(56):
    x = np.clip(np.array(picks[i % 24]["x"]) + rng.normal(0, 0.12, 8), 0, 1)
    lab.run("more", x, 3000 + i, f"var{i:02d}")
for i, x in enumerate(qmc.Sobol(d=8, seed=SOBOL_SEED).random(512)[200:224]):
    lab.run("more", x, 4000 + i, f"new{i:02d}")
