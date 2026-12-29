"""Probe wordless ways into the space between trained areas. No text is used as input except the empty prompt.

Writes between_probe/<method>_<i>.png and probe.jpg (one method per row).
"""
import numpy as np, torch
from PIL import Image, ImageDraw
from offgrid import Lab, ROOT

OUT = ROOT / "between_probe"
OUT.mkdir(exist_ok=True)
lab = Lab()
pipe, e = lab.pipe, lab.empty
n = e.norm(dim=-1, keepdim=True)
eh = e / n


def void(seed, angle):
    """Every token row, start token included, rotated toward its own random direction. No text can encode this."""
    d = torch.randn(77, 768, generator=torch.Generator().manual_seed(seed)).cuda()
    d = d - (d * eh).sum(-1, keepdim=True) * eh
    a = np.radians(angle)
    return n * (np.cos(a) * eh + np.sin(a) * torch.nn.functional.normalize(d, dim=-1))


@torch.no_grad()
def sample(conds, seed, guidance=7.5, bend=0.0, bend_seed=0):
    """Average the denoising pull of several conditions; optionally push the UNet's middle activations (h-space)."""
    hook = None
    if bend:
        def push(module, inputs, out):
            r = torch.randn(out.shape[1], 8, 8, generator=torch.Generator().manual_seed(bend_seed))
            r = torch.nn.functional.interpolate(r[None], out.shape[-2:], mode="bilinear").to(out)
            out = out.clone()
            half = out.shape[0] // 2  # conditional half only, so guidance amplifies the push
            out[half:] += bend * out[half:].std() * r / r.std()
            return out
        hook = pipe.unet.mid_block.register_forward_hook(push)
    pipe.scheduler.set_timesteps(20, device="cuda")
    x = lab.noise(seed, 0).half().cuda() * pipe.scheduler.init_noise_sigma
    ctx = torch.stack([e, *conds]).half()
    for t in pipe.scheduler.timesteps:
        half = [pipe.unet(pipe.scheduler.scale_model_input(x, t).expand(2, -1, -1, -1), t,
                          encoder_hidden_states=torch.stack([ctx[0], c])).sample for c in ctx[1:]]
        uncond = half[0][:1]
        cond = torch.stack([h[1:] for h in half]).mean(0)
        x = pipe.scheduler.step(uncond + guidance * (cond - uncond), t, x).prev_sample
    if hook:
        hook.remove()
    img = pipe.vae.decode(x / pipe.vae.config.scaling_factor).sample
    return pipe.image_processor.postprocess(img)[0]


ROWS = {
    "void": lambda i: sample([void(10 + i, [35, 50, 65, 80, 95, 110][i])], 1234),
    "between": lambda i: sample([void(20 + i, 75), void(40 + i, 75)], 1234, guidance=12),
    "bend": lambda i: sample([e], 1234 + i, bend=[1.0, 2.0, 3.0, 1.0, 2.0, 3.0][i], bend_seed=i),
    "void_bend": lambda i: sample([void(10 + i, 60)], 1234 + i, bend=1.5, bend_seed=50 + i),
}

if __name__ == "__main__":
    sheet = Image.new("RGB", (6 * 320, len(ROWS) * 320))
    draw = ImageDraw.Draw(sheet)
    for y, (name, make) in enumerate(ROWS.items()):
        for i in range(6):
            img = make(i)
            img.save(OUT / f"{name}_{i}.png")
            sheet.paste(img.resize((320, 320)), (i * 320, y * 320))
        draw.text((4, y * 320 + 4), name, fill="yellow")
        sheet.save(OUT / "probe.jpg", quality=90)
        print(name, flush=True)
