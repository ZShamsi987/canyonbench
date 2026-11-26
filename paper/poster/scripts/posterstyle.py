"""Shared matplotlib style for the poster figures.

The poster is 48 x 36 in with three 14.67 in columns, so every figure is drawn at its final
print size (width = one column) and placed in poster.tex without scaling: a font size here is
the printed size. Adapted from the paper's figure style, with the same palette and one
meaning per colour:
  VLM answers -> vermillion (Okabe-Ito #D55E00)
  U-Net       -> blue       (Okabe-Ito #0072B2)
  neutral     -> greys
Helvetica throughout, embedded as TrueType (pdf.fonttype 42), so the PDFs carry no Type 3 fonts.
"""

import matplotlib as mpl

INK = "#262626"  # primary text, axes
MUTED = "#6B6B6B"  # secondary text
RULE = "#BDBDBD"  # separators
GRID = "#E6E6E6"  # gridlines
BAND = "#EFEFEF"  # neutral shading (sub-pixel band)
VLM = "#D55E00"  # language models
VLM_LIGHT = "#EBA67F"  # vermillion at ~55 % on white (connectors, secondary bars)
UNET = "#0072B2"  # in-domain U-Net
MASK = "#F0E442"  # Okabe-Ito yellow: mapped road mask

COLW = 44 / 3  # poster column width (in): (48 - 2 x 1 in margins - 2 x 1 in gutters) / 3
FS = 26  # labels and titles (pt)
TICK = 24  # tick labels and annotations (pt); the smallest text in any figure
LW = 2.0  # axis and tick line width (pt)


def apply():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": FS,
            "text.color": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.linewidth": LW,
            "axes.labelsize": FS,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": LW,
            "ytick.major.width": LW,
            "xtick.major.size": 9,
            "ytick.major.size": 9,
            "xtick.major.pad": 8,
            "ytick.major.pad": 8,
            "xtick.labelsize": TICK,
            "ytick.labelsize": TICK,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Helvetica",
            "mathtext.it": "Helvetica:oblique",
            "mathtext.bf": "Helvetica:bold",
            "mathtext.sf": "Helvetica",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def check_bounds(fig, margin=0.02):
    """Print text that leaves the canvas (or sits within `margin` in of its edge), and the
    smallest font size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    d = fig.dpi
    sizes = []
    for t in fig.findobj(mpl.text.Text):
        if not (t.get_text() and t.get_visible()):
            continue
        sizes.append(t.get_fontsize())
        bb = t.get_window_extent(r)
        if (
            bb.x0 < margin * d
            or bb.x1 > (W - margin) * d
            or bb.y0 < margin * d
            or bb.y1 > (H - margin) * d
        ):
            print(
                "EDGE/OUTSIDE:",
                repr(t.get_text()),
                [round(v / d, 3) for v in (bb.x0, bb.y0, bb.x1, bb.y1)],
            )
    print(f"canvas {W:.3f} x {H:.3f} in; smallest font {min(sizes)} pt")


def text_w(fig, t):
    """Rendered width of a text artist, in inches."""
    return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
