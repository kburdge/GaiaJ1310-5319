"""Shared house style for the J1310-5319 paper figures (AASTeX two-column).
Usage in a figure script:  import style as st; fig, ax = plt.subplots(figsize=(st.W1, 2.6)); ...; st.save(fig, 'name')
Sizes are FINAL print sizes: figures are included at their natural width (W1 = one column, W2 = full width)."""
import os, sys
sys.dont_write_bytecode = True
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

HR = [3, 1.2]                                       # main : residual panel height ratio, the same in every figure
W1, W2 = 3.4, 7.1                                   # inches
FIGDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures')
# Okabe-Ito colours; the Gaia bands keep these colours in every figure
COL = {'G': '#009E73', 'BP': '#0072B2', 'RP': '#D55E00'}
BLACK, GREY, LGREY = '#000000', '#666666', '#b0b0b0'
C_MODEL = '#000000'                                 # models are black lines
C_TESS = '#7a3b00'                                  # TESS keeps this colour in the timing and fold figures
C_A, C_B, C_C, C_D = '#0072B2', '#D55E00', '#009E73', '#CC79A7'   # generic categorical order
MK = {'G': 'o', 'BP': 's', 'RP': '^'}                # ... and these marker shapes
BANDLAB = {'G': r'$G$', 'BP': r'$G_{\rm BP}$', 'RP': r'$G_{\rm RP}$'}

matplotlib.rcParams.update({
    'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
    'axes.unicode_minus': False,
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'lines.markersize': 3.0,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'xtick.major.size': 3.2, 'ytick.major.size': 3.2, 'xtick.minor.size': 1.7, 'ytick.minor.size': 1.7,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.45, 'ytick.minor.width': 0.45,
    'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.borderaxespad': 0.4,
    'errorbar.capsize': 0, 'savefig.dpi': 300, 'figure.dpi': 150, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def eb(ax, x, y, e, color, ms=2.6, **kw):
    """Points with vertical error bars only, no caps."""
    k = dict(fmt='o', ms=ms, color=color, ecolor=color, elinewidth=0.55, capsize=0, mew=0, zorder=2); k.update(kw)
    return ax.errorbar(x, y, e, **k)


def pale(color, f=0.62):
    """Opaque pale version of a colour (mixed with white), for the repeated phase cycle of filled-and-edged markers."""
    import matplotlib.colors as mc
    c = mc.to_rgb(color); return tuple(1-(1-x)*(1-f) for x in c)


def cycles(ax, ph, y, e, color, **kw):
    """Phase-folded points over phase 0-2: the data are drawn twice (phase and phase + 1) with IDENTICAL colour and opacity (no fading)."""
    eb(ax, ph, y, e, color, **kw); k = dict(kw); k.pop('label', None); eb(ax, ph+1, y, e, color, **k)


def fit(fig, pad=0.03):
    """Move the subplot margins until the ink fills the canvas to within pad inches, so the file is saved at EXACTLY the authored size (no tight cropping)."""
    W, H = fig.get_size_inches()
    for _ in range(8):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()); sp = fig.subplotpars
        fig.subplots_adjust(left=sp.left-(bb.x0-pad)/W, right=sp.right+(W-pad-bb.x1)/W, bottom=sp.bottom-(bb.y0-pad)/H, top=sp.top+(H-pad-bb.y1)/H)
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bb.x0 > -0.005 and bb.x1 < W+0.005 and bb.y0 > -0.005 and bb.y1 < H+0.005, ('ink outside canvas', bb, W, H)
    return bb


def minfont(fig):
    import matplotlib.text as mt
    return min(t.get_fontsize() for t in fig.findobj(mt.Text) if t.get_visible() and t.get_text().strip())


def save(fig, name, png_dpi=300):
    os.makedirs(FIGDIR, exist_ok=True); bb = fit(fig)
    for ext in ('pdf', 'png'):
        fn = os.path.join(FIGDIR, name+'.'+ext)
        if os.path.exists(fn) and not name.endswith('_v2') and '_v2' not in name and not name.endswith('_alt'): raise SystemExit('refusing to overwrite '+fn)
        fig.savefig(fn, dpi=png_dpi)
    w, h = fig.get_size_inches(); print('wrote %s.{pdf,png}  canvas %.2f x %.2f in ; ink %.2f x %.2f in ; smallest font %.1f pt' % (os.path.join(FIGDIR, name), w, h, bb.width, bb.height, minfont(fig)))
