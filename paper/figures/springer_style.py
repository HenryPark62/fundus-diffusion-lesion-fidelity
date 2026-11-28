"""Shared artwork settings for the JIIM (Springer) figures.

Springer artwork rules (JIIM submission guidelines, checked 2026-11-27):
  * figures 39, 84, 129 or 174 mm wide and not higher than 234 mm;
  * lettering in Helvetica or Arial, consistently sized at final size, about 8-12 pt;
  * all lines at least 0.1 mm (0.3 pt) wide;
  * figure parts denoted by lowercase letters (a, b, c), no titles or captions inside the figure;
  * colour lettering with a contrast ratio of at least 4.5:1.
Every figure is drawn at its final printed width, so no scaling happens after saving: one point in
the script is one point on the page. Figures are saved without bbox_inches='tight' so that the
saved width is exactly the Springer width.
"""
import matplotlib
import matplotlib.pyplot as plt

FULL_W = 174 / 25.4  # inches: Springer full-page width
FONT = 8              # pt, all lettering
LABEL = 9             # pt, bold panel letters
MIN_LW = 0.6          # pt, thinnest line used (Springer minimum 0.3 pt)
INK = '#000000'

# Colours for lines and markers (tab10). Lettering stays black; where text must be coloured,
# the darker TEXT_* versions are used (contrast against white of at least 4.5:1).
BLUE, ORANGE, GREEN, PURPLE, GREY = '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#7f7f7f'
TEXT_BLUE, TEXT_GOLD, TEXT_TEAL, TEXT_PURPLE = '#1a5f8f', '#7a5c00', '#17695e', '#6a3d9a'


def apply():
    plt.rcParams.update({
        'font.family': 'Arial', 'font.size': FONT, 'axes.labelsize': FONT, 'axes.titlesize': FONT,
        'xtick.labelsize': FONT, 'ytick.labelsize': FONT, 'legend.fontsize': FONT, 'legend.title_fontsize': FONT,
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
        'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial',
        'axes.linewidth': MIN_LW, 'xtick.major.width': MIN_LW, 'ytick.major.width': MIN_LW,
        'xtick.minor.width': MIN_LW, 'ytick.minor.width': MIN_LW, 'xtick.major.size': 3, 'ytick.major.size': 3,
        'lines.linewidth': 1.2, 'patch.linewidth': MIN_LW, 'hatch.linewidth': MIN_LW,
        'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': '#999999', 'legend.framealpha': 1.0,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'savefig.dpi': 600,
    })


def place_letters(fig, axes, letters):
    """Bold lowercase panel letters above the top-left corner of each panel (Springer style).

    The letter is first set as a left-aligned axes title so that constrained layout reserves room
    for it (above any secondary axis). After one draw the layout is frozen, the titles are removed
    and the letters are drawn at the left edge of each panel's tight box (y-axis label included),
    on one baseline per row of panels. The figure keeps its exact size.
    """
    for ax, s in zip(axes, letters):
        ax.set_title(s, loc='left', fontsize=LABEL, fontweight='bold')
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    info = []
    for ax in axes:
        y0 = ax._left_title.get_window_extent(r).transformed(inv).y0
        ax.set_title('', loc='left')
        x0 = ax.get_tightbbox(r).transformed(inv).x0
        info.append((ax, x0, y0, round(ax.get_position().y1, 2)))
    fig.set_layout_engine('none')
    rows = {}
    for _, _, y0, key in info:
        rows[key] = max(rows.get(key, 0), y0)
    return [fig.text(max(x0, 0.002), rows[key], s, fontsize=LABEL, fontweight='bold', ha='left', va='bottom', color=INK)
            for (ax, x0, _, key), s in zip(info, letters)]
