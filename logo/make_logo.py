"""Generate every Wavezone.jl logo file in this folder.

    python3 make_logo.py path/to/inter-roman-latin.woff2

The mark is a radial Penrose diagram: the axis r = 0 on the left, null
infinity (scri+) as the bold upper edge, and three outgoing waves in the
Julia colours travelling at 45 degrees from the axis to scri+.

Text is converted to outlines (Inter), so the SVGs need no fonts. PNGs and favicon.ico are rendered
with librsvg through GdkPixbuf (python3-gi) and Pillow.
"""
import math, os, sys, io

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 2:
    sys.exit("usage: python3 make_logo.py path/to/inter-roman-latin.woff2")
FONT = sys.argv[1]

TAGLINE = ("Scalar and electromagnetic wave", "evolution on hyperboloidal slices")

# ---------------------------------------------------------------- palette
# Ink and slate, and the Julia logo colours.
LIGHT = dict(ink="#1E2233", slate="#596075", edge="#A3A8B8", zone="#E6EAF7",
             r="#CB3C33", g="#389826", p="#9558B2", jl="#9558B2", tile="#F4F6FB")
DARK = dict(ink="#EEF1F8", slate="#B4BACB", edge="#5D6580", zone="#2B3350",
            r="#E8726A", g="#5DBB4A", p="#C08ADB", jl="#C08ADB", tile="#1E2233")
def mono(col):
    return dict(ink=col, slate=col, edge=col, zone="none", r=col, g=col, p=col, jl=col, tile="none")
MONO, MONO_WHITE = mono("#000000"), mono("#FFFFFF")

def f(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s

# ---------------------------------------------------------------- the mark
# Penrose triangle: i+ = (0,0), i0 = (100,100), i- = (0,200).
H = 200.0
MARK_BOX = (-10.0, -8.0, 118.0, 216.0)  # x, y, w, h: tight box with a little air

def mark(c, small=False):
    """SVG elements of the mark in mark units (triangle 100 x 200)."""
    bold = 10.5 if small else 7.4
    thin = 4.2 if small else 2.6
    wave_w = 10.5 if small else 4.5
    amp = 6.3 if small else 5.3
    # The sources sit 40 apart on the axis, so 20*sqrt(2) apart along the rays: one wavelength of
    # that makes all three waves meet scri+ alike.
    lam = 31.6 if small else 20 * math.sqrt(2)
    dot = 7.6 if small else 7.0
    out = []
    if c["zone"] != "none":
        out.append(f'<path d="M0 0L100 100L0 200Z" fill="{c["zone"]}"/>')
    out.append(f'<path d="M100 100L0 200L0 0" fill="none" stroke="{c["edge"]}" '
               f'stroke-width="{f(thin)}" stroke-linejoin="round" stroke-linecap="round"/>')
    s2 = 1 / math.sqrt(2)
    for ys, key in ((92.0, "r"), (132.0, "g"), (172.0, "p")):
        D = ys / 2 * math.sqrt(2)                        # along the ray to scri+
        if small:
            L = D - bold * 0.55                          # stop just under the bold edge
        else:                                            # stop on a crest, just under it
            L = (math.floor(D / lam - 0.25) + 0.25) * lam
        n = max(8, int(L / lam * 40))
        pts = []
        for i in range(n + 1):
            t = i / n * L
            o = amp * math.sin(2 * math.pi * t / lam)
            pts.append((s2 * t + s2 * o, ys - s2 * t + s2 * o))
        out.append(f'<polyline fill="none" stroke="{c[key]}" stroke-width="{f(wave_w)}" '
                   f'stroke-linecap="round" stroke-linejoin="round" points="'
                   + " ".join(f"{f(x)},{f(y)}" for x, y in pts) + '"/>')
        out.append(f'<circle cx="0" cy="{f(ys)}" r="{f(dot)}" fill="{c[key]}"/>')
    out.append(f'<line x1="0" y1="0" x2="100" y2="100" stroke="{c["ink"]}" '
               f'stroke-width="{f(bold)}" stroke-linecap="round"/>')
    return "".join(out)

def place_mark(c, x, y, height, small=False):
    """Mark scaled so MARK_BOX has the given height, top-left of MARK_BOX at (x, y)."""
    bx, by, bw, bh = MARK_BOX
    k = height / bh
    return (f'<g transform="translate({f(x)} {f(y)}) scale({f(k)}) translate({f(-bx)} {f(-by)})">'
            + mark(c, small) + "</g>"), bw * k

# ---------------------------------------------------------------- text to outlines
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

_fonts = {}
def font(wght, opsz):
    key = (wght, opsz)
    if key not in _fonts:
        ft = TTFont(FONT)
        _fonts[key] = instancer.instantiateVariableFont(ft, {"wght": wght, "opsz": opsz})
    return _fonts[key]

def _kern_table(ft):
    """Pair kerning from GPOS PairPos lookups of the 'kern' feature."""
    gpos = ft["GPOS"].table
    idx = set()
    for fr in gpos.FeatureList.FeatureRecord:
        if fr.FeatureTag == "kern":
            idx.update(fr.Feature.LookupListIndex)
    subs = []
    for i in sorted(idx):
        lk = gpos.LookupList.Lookup[i]
        for st in lk.SubTable:
            if lk.LookupType == 9:
                st = st.ExtSubTable
            if getattr(st, "LookupType", 2) == 2 or hasattr(st, "Coverage"):
                subs.append(st)
    def kern(a, b):
        for st in subs:
            cov = st.Coverage.glyphs
            if a not in cov:
                continue
            if st.Format == 1:
                ps = st.PairSet[cov.index(a)]
                for pvr in ps.PairValueRecord:
                    if pvr.SecondGlyph == b:
                        v = pvr.Value1
                        return getattr(v, "XAdvance", 0) or 0
            elif st.Format == 2:
                c1 = st.ClassDef1.classDefs.get(a, 0)
                c2 = st.ClassDef2.classDefs.get(b, 0)
                v = st.Class1Record[c1].Class2Record[c2].Value1
                adv = getattr(v, "XAdvance", 0) or 0
                if adv:
                    return adv
        return 0
    return kern

_kerns = {}
def text(s, size, wght, opsz, fill, x=0.0, baseline=0.0, tracking=0.0):
    """One <path> for string s; returns (svg, advance width, cap height)."""
    ft = font(wght, opsz)
    if id(ft) not in _kerns:
        _kerns[id(ft)] = _kern_table(ft)
    kern = _kerns[id(ft)]
    gs = ft.getGlyphSet()
    cmap = ft.getBestCmap()
    upm = ft["head"].unitsPerEm
    k = size / upm
    pen = SVGPathPen(gs)
    cx = 0.0
    names = [cmap[ord(ch)] for ch in s]
    for i, g in enumerate(names):
        tp = TransformPen(pen, (k, 0, 0, -k, x + cx, baseline))
        gs[g].draw(tp)
        cx += gs[g].width * k + tracking * size
        if i + 1 < len(names):
            cx += kern(g, names[i + 1]) * k
    cx -= tracking * size
    cap = ft["OS/2"].sCapHeight * k
    d = pen.getCommands()
    return f'<path fill="{fill}" d="{d}"/>', cx, cap

def wordmark(c, x, baseline, cap_h):
    """'Wavezone.jl' with the given cap height; returns (svg, width)."""
    size = cap_h / 0.727
    a, wa, _ = text("Wavezone", size, 700, 32, c["ink"], x, baseline, tracking=-0.02)
    gap = 0.0
    b, wb, _ = text(".jl", size, 700, 32, c["jl"], x + wa + gap, baseline, tracking=-0.01)
    return a + b, wa + gap + wb

def tagline(c, x, top, cap_h):
    size = cap_h / 0.727
    lead = size * 1.22
    out, w = [], 0
    for i, line in enumerate(TAGLINE):
        p, wl, _ = text(line, size, 400, 14, c["slate"], x, top + cap_h + i * lead)
        out.append(p); w = max(w, wl)
    return "".join(out), w, cap_h + lead * (len(TAGLINE) - 1) + 0.23 * size

# ---------------------------------------------------------------- documents
def doc(w, h, body, title, bg=None, rx=0):
    back = ""
    if bg:
        back = f'<rect width="{f(w)}" height="{f(h)}" rx="{f(rx)}" fill="{bg}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{f(w)}" height="{f(h)}" '
            f'viewBox="0 0 {f(w)} {f(h)}" role="img" aria-label="{title}">'
            f'<title>{title}</title>{back}{body}</svg>\n')

def write(name, s):
    with open(os.path.join(HERE, name), "w") as fh:
        fh.write(s)
    return os.path.join(HERE, name)

def logo(c, small=False, height=216.0):
    g, w = place_mark(c, 0, 0, height, small)
    return doc(w, height, g, "Wavezone.jl")

def icon(c, small=False, size=1024.0):
    mh = size * 0.74
    _, mw = place_mark(c, 0, 0, mh, small)
    g, _ = place_mark(c, (size - mw) / 2 + size * 0.015, (size - mh) / 2, mh, small)
    return doc(size, size, g, "Wavezone.jl", bg=c["tile"], rx=size * 0.22)

def lockup_h(c, small=True, mh=216.0, pad=24.0):
    g, mw = place_mark(c, pad, pad, mh, small)
    cap = mh * 0.30
    x = pad + mw + mh * 0.16
    base = pad + mh / 2 + cap / 2
    t, tw = wordmark(c, x, base, cap)
    return doc(x + tw + pad, mh + 2 * pad, g + t, "Wavezone.jl")

def lockup_tagline(c, mh=286.0, pad=24.0):
    g, mw = place_mark(c, pad, pad, mh, False)
    cap = mh * 0.30
    tcap = cap * 0.34
    x = pad + mw + mh * 0.15
    gap = cap * 0.55
    tl, tlw, tlh = tagline(c, x, 0, tcap)
    block = cap + gap + tlh
    top = pad + (mh - block) / 2
    t, tw = wordmark(c, x, top + cap, cap)
    tl, tlw, _ = tagline(c, x, top + cap + gap, tcap)
    return doc(x + max(tw, tlw) + pad, mh + 2 * pad, g + t + tl, "Wavezone.jl")

def lockup_stacked(c, mh=300.0, pad=24.0):
    cap = mh * 0.20
    _, tw = wordmark(c, 0, 0, cap)
    W = max(tw, mh * 0.6) + 2 * pad
    _, mw = place_mark(c, 0, 0, mh, False)
    g, _ = place_mark(c, (W - mw) / 2, pad, mh, False)
    base = pad + mh + cap * 0.6 + cap
    t, _ = wordmark(c, (W - tw) / 2, base, cap)
    return doc(W, base + pad + cap * 0.1, g + t, "Wavezone.jl")

def social(c, W=1280.0, Hh=640.0):
    mh = 400.0
    _, mw = place_mark(c, 0, 0, mh, False)
    cap = 74.0
    tcap = 25.0
    x = 0
    tl, tlw, tlh = tagline(c, 0, 0, tcap)
    _, tw = wordmark(c, 0, 0, cap)
    gapm = 70.0
    total = mw + gapm + max(tw, tlw)
    x0 = (W - total) / 2
    g, _ = place_mark(c, x0, (Hh - mh) / 2, mh, False)
    x = x0 + mw + gapm
    gap = cap * 0.55
    block = cap + gap + tlh
    top = (Hh - block) / 2
    t, _ = wordmark(c, x, top + cap, cap)
    tl, _, _ = tagline(c, x, top + cap + gap, tcap)
    return doc(W, Hh, g + t + tl, "Wavezone.jl", bg=c["tile"])

# ---------------------------------------------------------------- raster output
def png(svg_path, png_path, w, h):
    import gi
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf
    pb = GdkPixbuf.Pixbuf.new_from_file_at_scale(svg_path, int(w), int(h), False)
    pb.savev(png_path, "png", [], [])

def size_of(svg_path):
    import re
    s = open(svg_path).read(400)
    m = re.search(r'width="([\d.]+)" height="([\d.]+)"', s)
    return float(m.group(1)), float(m.group(2))

def main():
    os.makedirs(os.path.join(HERE, "png"), exist_ok=True)
    pals = {"": LIGHT, "-dark": DARK, "-mono": MONO, "-mono-white": MONO_WHITE}
    for sfx, c in pals.items():
        write(f"wavezone-logo{sfx}.svg", logo(c))
        write(f"wavezone-logo-small{sfx}.svg", logo(c, small=True))
        write(f"wavezone-lockup-horizontal{sfx}.svg", lockup_h(c))
    for sfx, c in (("", LIGHT), ("-dark", DARK)):
        write(f"wavezone-icon{sfx}.svg", icon(c))
        write(f"wavezone-icon{sfx}-small.svg", icon(c, small=True))
        write(f"wavezone-lockup-tagline{sfx}.svg", lockup_tagline(c))
        write(f"wavezone-lockup-stacked{sfx}.svg", lockup_stacked(c))
        name = "light" if sfx == "" else "dark"
        p = write(f"wavezone-social-{name}.svg", social(c))
        png(p, os.path.join(HERE, f"wavezone-social-{name}.png"), 1280, 640)

    P = lambda n: os.path.join(HERE, n)
    Q = lambda n: os.path.join(HERE, "png", n)
    for sfx in ("", "-dark"):
        for px in (1024, 512, 256):
            png(P(f"wavezone-icon{sfx}.svg"), Q(f"wavezone-icon{sfx}-{px}.png"), px, px)
        for px in (128, 64, 32):
            png(P(f"wavezone-icon{sfx}-small.svg"), Q(f"wavezone-icon{sfx}-small-{px}.png"), px, px)
        w, h = size_of(P(f"wavezone-logo{sfx}.svg"))
        png(P(f"wavezone-logo{sfx}.svg"), Q(f"wavezone-logo{sfx}-512.png"), round(512 * w / h), 512)
        for px in (64, 32):
            w, h = size_of(P(f"wavezone-logo-small{sfx}.svg"))
            png(P(f"wavezone-logo-small{sfx}.svg"), Q(f"wavezone-logo-small{sfx}-{px}.png"), round(px * w / h), px)
        w, h = size_of(P(f"wavezone-lockup-horizontal{sfx}.svg"))
        png(P(f"wavezone-lockup-horizontal{sfx}.svg"), Q(f"wavezone-lockup-horizontal{sfx}-1200.png"), 1200, round(1200 * h / w))
        w, h = size_of(P(f"wavezone-lockup-tagline{sfx}.svg"))
        png(P(f"wavezone-lockup-tagline{sfx}.svg"), Q(f"wavezone-lockup-tagline{sfx}-1600.png"), 1600, round(1600 * h / w))

    # favicon: the small mark centred in a transparent square
    from PIL import Image
    sq = doc(240, 240, place_mark(LIGHT, (240 - MARK_BOX[2] * 240 / MARK_BOX[3]) / 2, 0, 240, True)[0], "Wavezone.jl")
    tmp = os.path.join(HERE, "png", "_fav.svg")
    open(tmp, "w").write(sq)
    imgs = []
    for px in (16, 32, 48):
        out = os.path.join(HERE, "png", f"_fav{px}.png")
        png(tmp, out, px, px)
        imgs.append(Image.open(out).convert("RGBA"))
    imgs[-1].save(P("favicon.ico"), sizes=[(16, 16), (32, 32), (48, 48)], append_images=imgs[:-1])
    for px in (16, 32, 48):
        os.remove(os.path.join(HERE, "png", f"_fav{px}.png"))
    os.remove(tmp)

if __name__ == "__main__":
    main()
