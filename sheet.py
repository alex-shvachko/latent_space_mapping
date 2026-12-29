"""Contact sheet for quick viewing: python sheet.py <arm-prefix> <out.jpg> [cols]"""
import sys
from PIL import Image, ImageDraw
from offgrid import ROOT, done

recs = [r for r in done().values() if r["arm"].startswith(sys.argv[1])]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 6
n = 256
sheet = Image.new("RGB", (cols * n, ((len(recs) - 1) // cols + 1) * n), "black")
draw = ImageDraw.Draw(sheet)
for i, r in enumerate(recs):
    x, y = (i % cols) * n, (i // cols) * n
    sheet.paste(Image.open(ROOT / r["path"]).resize((n, n)), (x, y))
    draw.text((x + 4, y + 4), f"{r['id']} {r['quality']:.2f} {r['reject']}", fill="yellow")
sheet.save(sys.argv[2], quality=88)
