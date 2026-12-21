"""Generate the BAToken logo SVGs (mark, light and dark lockups) with outlined text.

Usage: python assets/make_logo.py assets   (needs matplotlib for the DejaVu Sans Bold outlines)
"""
import math, sys
from pathlib import Path
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
INDIGO, BLUE, TEAL, GOLD, CORAL = "#3B47A1", "#6F7BD6", "#2BA287", "#D39A35", "#E2625A"

def hexagon(cx, cy, r):
    pts = [(cx + r*math.cos(math.radians(90+60*i)), cy - r*math.sin(math.radians(90+60*i))) for i in range(6)]
    return "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + " Z"

def mark(dark=False, x0=0, y0=0, s=1.0):
    """128x128 mark: a rigid chemical tile (hexagon, atoms at the vertices) holding the
    progressive-quantization grid; the nested cells close in on the certified position."""
    fill = "#1B2040" if dark else "#F2F4FF"
    edge = "#8F99EE" if dark else INDIGO
    grid = "#8F99EE" if dark else INDIGO
    cx, cy, r = 64, 64, 52
    pts = [(cx + r*math.cos(math.radians(90+60*i)), cy - r*math.sin(math.radians(90+60*i))) for i in range(6)]
    g = [f'<g transform="translate({x0},{y0}) scale({s})">',
         f'<path d="{hexagon(cx,cy,r)}" fill="{fill}" stroke="{edge}" stroke-width="6" stroke-linejoin="round"/>']
    # progressive quantization: a base cell -> one quadrant -> one sub-quadrant -> the decoded atom
    a = 50; x, y = cx - a/2, cy - a/2; q = a/2
    g.append(f'<rect x="{cx}" y="{y}" width="{q}" height="{q}" fill="{TEAL}" opacity="0.25"/>')
    g.append(f'<rect x="{cx}" y="{cy-q/2}" width="{q/2}" height="{q/2}" fill="{TEAL}"/>')
    g.append(f'<line x1="{cx}" y1="{y}" x2="{cx}" y2="{y+a}" stroke="{grid}" stroke-width="2.6" opacity="0.6"/>')
    g.append(f'<line x1="{x}" y1="{cy}" x2="{x+a}" y2="{cy}" stroke="{grid}" stroke-width="2.6" opacity="0.6"/>')
    g.append(f'<rect x="{x}" y="{y}" width="{a}" height="{a}" rx="3.5" fill="none" stroke="{grid}" stroke-width="3.6"/>')
    px, py = cx + q/4, cy - q/4
    g.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.6" fill="{fill}"/>')
    g.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.4" fill="{CORAL}"/>')
    # atoms at the tile vertices: protein, RNA, ligand
    cols = [BLUE, TEAL, GOLD, BLUE, TEAL, GOLD]
    for (vx, vy), c in zip(pts, cols):
        g.append(f'<circle cx="{vx:.2f}" cy="{vy:.2f}" r="8.5" fill="{c}" stroke="{fill}" stroke-width="3"/>')
    g.append('</g>')
    return "\n".join(g)

def text_path(s, size, x, y, color):
    fp = FontProperties(family="DejaVu Sans", weight="bold")
    tp = TextPath((0, 0), s, size=size, prop=fp)
    d = []
    for verts, code in tp.iter_segments():
        v = [(x + verts[i], y - verts[i+1]) for i in range(0, len(verts), 2)]
        if code == MPath.MOVETO: d.append("M%.2f,%.2f" % v[0])
        elif code == MPath.LINETO: d.append("L%.2f,%.2f" % v[0])
        elif code == MPath.CURVE3: d.append("Q%.2f,%.2f %.2f,%.2f" % (*v[0], *v[1]))
        elif code == MPath.CURVE4: d.append("C%.2f,%.2f %.2f,%.2f %.2f,%.2f" % (*v[0], *v[1], *v[2]))
        elif code == MPath.CLOSEPOLY: d.append("Z")
    ext = tp.get_extents()
    return f'<path d="{" ".join(d)}" fill="{color}"/>', ext.x1

def svg(w, h, body, title="BAToken"):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">\n'
            f'<title>{title}</title>\n{body}\n</svg>\n')

(OUT/"logo-mark.svg").write_text(svg(128, 128, mark()), encoding="utf-8")
(OUT/"logo-mark-dark.svg").write_text(svg(128, 128, mark(dark=True)), encoding="utf-8")

for dark in (False, True):
    ba_col = "#9AA3F2" if dark else INDIGO
    tok_col = "#E8EAF4" if dark else "#1E2233"
    size, base = 72, 92
    p1, w1 = text_path("BA", size, 152, base, ba_col)
    p2, w2 = text_path("Token", size, 152 + w1 + 2, base, tok_col)
    width = int(152 + w1 + 2 + w2 + 12)
    body = mark(dark=dark, x0=8, y0=4, s=1.0) + "\n" + p1 + "\n" + p2
    (OUT/("logo-dark.svg" if dark else "logo.svg")).write_text(svg(width, 136, body), encoding="utf-8")
print("ok")
