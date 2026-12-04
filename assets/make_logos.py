"""Kept Health logo SVGs. Text is converted to outlines (Outfit font, OFL, from @fontsource/outfit .woff files in fonts/) so the logo renders the same everywhere."""
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
F = 'fonts/outfit-latin-{}-normal.woff'
NAVY, SAGE, TEAL = '#0E2A47', '#6F9A80', '#177B84'
fonts = {w: TTFont(F.format(w)) for w in (500, 700)}
def text_path(txt, weight, size, x, y, tracking=0):
    f = fonts[weight]; gs = f.getGlyphSet(); cmap = f.getBestCmap(); upm = f['head'].unitsPerEm; s = size / upm
    pen = SVGPathPen(gs); cx = x
    for ch in txt:
        g = cmap.get(ord(ch))
        if g is None: cx += size * 0.3; continue
        tp = TransformPen(pen, (s, 0, 0, -s, cx, y)); gs[g].draw(tp)
        cx += f['hmtx'][g][0] * s + tracking
    return pen.getCommands(), cx
def mark(gap='#FFFFFF', navy=NAVY, sage=SAGE):
    # K: navy stem + navy lower leg; sage check-swoosh forms the upper arm, outlined in the background colour.
    return f'''<rect x="26" y="6" width="17" height="88" rx="8.5" fill="{navy}"/>
<path d="M46 57 C50 52 54 50 57 49 C62 64 70 78 86 86 C76 95 63 93 56 84 C51 76 48 66 46 57 Z" fill="{navy}"/>
<path d="M6 49 C15 42 27 46 36 57 C50 35 68 14 96 10 C73 21 55 42 40 70 C33 64 21 52 6 49 Z" fill="{sage}" stroke="{gap}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"/>'''
def svg_mark(gap='#FFFFFF', navy=NAVY):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{mark(gap, navy)}</svg>'
def svg_horizontal(dark=False):
    navy = '#FFFFFF' if dark else NAVY; gap = NAVY if dark else '#FFFFFF'
    p1, x1 = text_path('KEPT', 700, 46, 112, 52, 1.5)
    p2, x2 = text_path('HEALTH', 700, 46, x1 + 12, 52, 1.5)
    p3, x3 = text_path('Care and Analytics', 500, 24, 114, 86, 0.6)
    w = max(x2, x3) + 6
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} 100">{mark(gap, navy)}'
            f'<path d="{p1}" fill="{navy}"/><path d="{p2}" fill="{"#36A9B2" if dark else TEAL}"/><path d="{p3}" fill="{SAGE}"/></svg>')
open('assets/kept_mark.svg', 'w').write(svg_mark())
open('assets/kept_logo.svg', 'w').write(svg_horizontal())
open('assets/kept_logo_dark.svg', 'w').write(svg_horizontal(True))
print('ok')
