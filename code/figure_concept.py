#!/usr/bin/env python3
"""Publication Fig. 1 — aligned bottom bars, equal arrows, lenses inside clock."""
from __future__ import annotations

from pathlib import Path
from paths import ROOT, BASE, DATA, FIGURES, TABLES
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse
from matplotlib.gridspec import GridSpec

OUT_DIR = FIGURES
OUT_PNG = OUT_DIR / "Fig1_main_concept.png"
OUT_PDF = OUT_DIR / "Fig1_main_concept.pdf"

NAVY = "#1B3A4B"
OCEAN = "#2F6F8F"
TEAL = "#3A8F8A"
AMBER = "#D08A2A"
AMBER_LT = "#F3E0C0"
VERM = "#C45C3E"
GREY = "#6B7280"
GREY_LT = "#E5E2DC"
WHITE = "#FFFBF5"
BG = "#FBF8F2"
CORE_BG = "#D9E7EF"
INTER_BG = "#F6E7CC"
LOW_BG = "#E4EEEC"

ARROW_LW = 1.2
ARROW_MUT = 11
ARROW_PX = 78  # longer equal shafts for 2× blue + 1× amber


def round_box(ax, x, y, w, h, fc, ec, lw=1.2, z=2, rs=0.03):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rs}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, clip_on=False,
    ))


def microbe(ax, x, y, kind="coccus", color=NAVY, size=0.045, filled=True, alpha=1.0, z=5, yscale=1.0):
    ec, fc = color, (color if filled else "none")
    kw = dict(clip_on=False, zorder=z, alpha=alpha)
    sy = size * yscale
    if kind == "coccus":
        ax.add_patch(Ellipse((x, y), size * 1.1, sy * 1.1, facecolor=fc, edgecolor=ec, lw=1.0, **kw))
    elif kind == "rod":
        ax.add_patch(FancyBboxPatch(
            (x - size * 0.75, y - sy * 0.28), size * 1.5, sy * 0.56,
            boxstyle="round,pad=0.002,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, lw=1.0, **kw,
        ))
    elif kind == "curve":
        t = np.linspace(-0.75, 0.75, 40)
        ax.plot(x + size * 1.15 * t, y + sy * 0.5 * np.sin(2.2 * t * np.pi),
                color=color, lw=1.5, solid_capstyle="round", **kw)
    elif kind == "colony":
        for dx, dy, s in [(-0.35, 0.1, 0.38), (0.25, 0.25, 0.32), (0.05, -0.28, 0.28), (0.4, -0.1, 0.22)]:
            ax.add_patch(Ellipse((x + dx * size, y + dy * sy), size * s * 2, sy * s * 2,
                                 facecolor=fc, edgecolor=ec, lw=0.8, **kw))
    else:
        ax.add_patch(Ellipse((x, y), size, sy, facecolor="none", edgecolor=GREY, lw=0.9,
                             linestyle=(0, (2, 2)), alpha=0.45, zorder=z, clip_on=False))


def particles(ax, cx, cy, n, color, spread=0.045, seed=0, yscale=1.0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        dx = rng.normal(0, spread * 0.5)
        dy = ((i - n / 2) * spread * 0.34 + rng.normal(0, spread * 0.1)) * yscale
        r = spread * rng.uniform(0.3, 0.48)
        ax.add_patch(Ellipse((cx + dx, cy + dy), r * 2, r * 2 * yscale,
                             facecolor=color, edgecolor="white", lw=0.35, alpha=0.78, zorder=4, clip_on=False))


def axis_yscale(ax, fig):
    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    return bbox.width / max(bbox.height, 1e-6)


def add_arrow_px(fig, ax_ov, mid_x, mid_y, direction, color):
    """Arrow with fixed pixel length — same size for blue (h) and amber (v)."""
    fw = fig.get_figwidth() * fig.dpi
    fh = fig.get_figheight() * fig.dpi
    if direction == "h":
        d = ARROW_PX / fw
        x0, y0, x1, y1 = mid_x - d / 2, mid_y, mid_x + d / 2, mid_y
    else:
        d = ARROW_PX / fh
        x0, y0, x1, y1 = mid_x, mid_y + d / 2, mid_x, mid_y - d / 2
    ax_ov.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        xycoords="figure fraction",
        textcoords="figure fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=ARROW_LW,
            mutation_scale=ARROW_MUT,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def draw():
    fig = plt.figure(figsize=(12.8, 6.6), dpi=200, facecolor=BG)
    # Row1 bottoms: Pair states | Within intermittent — same row ⇒ aligned
    gs = GridSpec(
        2, 3, figure=fig,
        height_ratios=[1.55, 0.72],
        width_ratios=[1.0, 1.05, 1.35],
        wspace=0.14,
        hspace=0.12,
        left=0.035, right=0.98, top=0.88, bottom=0.11,
    )
    ax_a = fig.add_subplot(gs[:, 0])       # full height
    ax_b = fig.add_subplot(gs[0, 1])       # occupancy bands
    ax_leg = fig.add_subplot(gs[1, 1])     # pair states
    ax_c = fig.add_subplot(gs[0, 2])       # matrix
    ax_ins = fig.add_subplot(gs[1, 2])     # within intermittent

    for ax in (ax_a, ax_b, ax_leg, ax_c, ax_ins):
        ax.set_facecolor(BG)
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    ya = axis_yscale(ax_a, fig)
    yb = axis_yscale(ax_b, fig)
    yc = axis_yscale(ax_c, fig)
    yleg = axis_yscale(ax_leg, fig)
    yi = axis_yscale(ax_ins, fig)

    fig.text(ax_a.get_position().x0, 0.935, "A   Seasonal samples",
             fontsize=11, fontweight="bold", color=NAVY)
    fig.text(ax_b.get_position().x0, 0.935, "B   Occupancy & pair states",
             fontsize=11, fontweight="bold", color=NAVY)
    fig.text(ax_c.get_position().x0, 0.935, "C   Contribution matrix",
             fontsize=11, fontweight="bold", color=NAVY)

    # ===== A: keep both month lenses fully inside the clock =====
    cc = (0.50, 0.50)
    rx = 0.38
    ry = rx * ya
    ax_a.add_patch(Ellipse(cc, 2 * rx, 2 * ry, facecolor="#EEF5F8", edgecolor=OCEAN,
                           lw=1.0, alpha=0.75, zorder=0, clip_on=False))
    for i in range(12):
        ang = np.pi / 2 - i * 2 * np.pi / 12
        ax_a.plot(
            [cc[0] + (rx - 0.028) * np.cos(ang), cc[0] + rx * np.cos(ang)],
            [cc[1] + (ry - 0.028 * ya) * np.sin(ang), cc[1] + ry * np.sin(ang)],
            color=OCEAN, lw=0.75, alpha=0.5, clip_on=False,
        )
    ax_a.text(cc[0], cc[1] + ry + 0.055, "12-month cycle", fontsize=8, ha="center", color=GREY)

    # lenses fully inside clock: |off| + lr_y + stroke < ry
    lr_x = 0.095
    lr_y = lr_x * ya
    margin = 0.05 * ry
    off = min(0.30 * ry, ry - lr_y - margin)
    A = (cc[0], cc[1] + off)
    Bpt = (cc[0], cc[1] - off)
    for center, tint, lab in [(A, "#C8DCE8", "Month i"), (Bpt, "#E8D5B5", "Month j")]:
        ax_a.add_patch(Ellipse(center, 2 * lr_x, 2 * lr_y, facecolor=tint, edgecolor=NAVY,
                               lw=1.2, zorder=3, clip_on=False))
        ax_a.text(center[0] + lr_x + 0.012, center[1], lab, fontsize=7.5,
                  ha="left", va="center", color=NAVY)

    # d_season chord — same stroke weight as panel arrows
    th = np.linspace(-np.pi / 2, np.pi / 2, 60)
    ax_a.plot(
        cc[0] + (off / ry) * rx * np.cos(th),
        cc[1] + off * np.sin(th),
        color=VERM, lw=ARROW_LW, solid_capstyle="round", zorder=2, clip_on=False,
    )
    ax_a.text(cc[0] + 0.18, cc[1], r"$d_{\mathrm{season}}$", fontsize=9, color=VERM,
              fontweight="bold", va="center")

    for cx, cy, pal in [
        (A[0], A[1], [(NAVY, "rod"), (TEAL, "coccus"), (AMBER, "colony"), (OCEAN, "curve")]),
        (Bpt[0], Bpt[1], [(AMBER, "colony"), (NAVY, "rod"), (TEAL, "curve"), (OCEAN, "coccus")]),
    ]:
        for (dx, dy), (col, kind) in zip(
            [(-0.035, 0.03), (0.035, 0.022), (-0.022, -0.032), (0.03, -0.025)], pal
        ):
            microbe(ax_a, cx + dx, cy + dy * ya, kind=kind, color=col, size=0.042, yscale=ya)

    # ===== Shared vertical rhythm for B bands ↔ C matrix rows =====
    # Lock rows in figure coordinates, then map into each axes — guarantees page alignment.
    fig.canvas.draw()
    pb0 = ax_b.get_position()
    pc0 = ax_c.get_position()
    # Use identical figure-y bands for both panels
    band_top = min(pb0.y1, pc0.y1) - 0.045   # room for C column headers
    band_bot = max(pb0.y0, pc0.y0) + 0.02
    row_gap_fig = 0.018
    usable = band_top - band_bot - 2 * row_gap_fig
    row_h_fig = usable / 3.0
    fig_row_bottoms = [
        band_top - row_h_fig,                           # core
        band_top - 2 * row_h_fig - row_gap_fig,         # intermittent
        band_top - 3 * row_h_fig - 2 * row_gap_fig,     # low
    ]

    def fig_y_to_data(ax, fig_y):
        pos = ax.get_position()
        return (fig_y - pos.y0) / (pos.y1 - pos.y0)

    def fig_h_to_data(ax, fig_h):
        pos = ax.get_position()
        return fig_h / (pos.y1 - pos.y0)

    row_h_b = fig_h_to_data(ax_b, row_h_fig)
    row_h_c = fig_h_to_data(ax_c, row_h_fig)
    row_ys_b = [fig_y_to_data(ax_b, y) for y in fig_row_bottoms]
    row_ys_c = [fig_y_to_data(ax_c, y) for y in fig_row_bottoms]
    y_core, y_inter, y_low = row_ys_b
    row_h = row_h_b
    y_top = fig_y_to_data(ax_c, band_top)

    # ===== B occupancy =====
    bands = [
        ("Core  (≥ 0.90)", CORE_BG, OCEAN,
         [(NAVY, "rod", True), (OCEAN, "coccus", True), (TEAL, "curve", True), (NAVY, "coccus", True)]),
        ("Intermittent  [0.20, 0.90)", INTER_BG, AMBER,
         [(AMBER, "colony", True), (AMBER, "rod", True), (VERM, "coccus", False), (AMBER, "curve", True)]),
        ("Low occupancy", LOW_BG, TEAL,
         [(TEAL, "coccus", True), (GREY, "rod", False), (TEAL, "curve", False), (GREY, "ghost", False)]),
    ]
    bx, bw = 0.05, 0.90
    for (lab, fc, ec, glyphs), y0 in zip(bands, row_ys_b):
        round_box(ax_b, bx, y0, bw, row_h_b, fc, ec, lw=2.0 if "Intermittent" in lab else 1.05)
        ax_b.text(bx + 0.03, y0 + row_h_b - 0.035, lab, fontsize=8.5, color=ec, va="top", fontweight="bold")
        for i, (col, kind, filled) in enumerate(glyphs):
            microbe(ax_b, bx + 0.14 + i * 0.18, y0 + row_h_b * 0.38, kind=kind, color=col,
                    size=0.05, filled=filled, alpha=0.95 if filled else 0.5, yscale=yb)

    # ===== B pair states (aligned row with C inset) =====
    round_box(ax_leg, 0.04, 0.08, 0.92, 0.84, WHITE, GREY_LT, lw=0.9, rs=0.04)
    ax_leg.text(0.08, 0.78, "Pair states (one month pair)", fontsize=8.5, color=NAVY, fontweight="bold")
    microbe(ax_leg, 0.12, 0.58, "coccus", OCEAN, 0.05, True, yscale=yleg)
    microbe(ax_leg, 0.20, 0.58, "coccus", OCEAN, 0.05, True, yscale=yleg)
    ax_leg.text(0.28, 0.58, "Both detected", fontsize=8, va="center", color=NAVY)
    microbe(ax_leg, 0.12, 0.38, "rod", AMBER, 0.05, True, yscale=yleg)
    microbe(ax_leg, 0.20, 0.38, "rod", AMBER, 0.05, False, yscale=yleg)
    ax_leg.text(0.28, 0.38, "One-sided detection", fontsize=8, va="center", color=NAVY)
    microbe(ax_leg, 0.16, 0.18, "ghost", GREY, 0.05, False, yscale=yleg)
    ax_leg.text(0.28, 0.18, "Neither detected = 0", fontsize=8, va="center", color=GREY)

    # ===== C matrix (figure-locked to same bands as B) =====
    mx = 0.20
    cw, gx = 0.25, 0.04
    ch = row_h_c
    rows = [("Core", CORE_BG, OCEAN, [5, 3]),
            ("Intermittent", INTER_BG, AMBER, [4, 7]),
            ("Low", LOW_BG, TEAL, [2, 2])]
    for j, lab in enumerate(["Both detected", "One-sided"]):
        ax_c.text(mx + j * (cw + gx) + cw / 2, y_top + 0.015, lab,
                  fontsize=8, ha="center", color=NAVY)

    for i, ((rlab, fc, ec, masses), y) in enumerate(zip(rows, row_ys_c)):
        ax_c.text(mx - 0.03, y + ch / 2, rlab, fontsize=8, ha="right", va="center",
                  color=ec, fontweight="bold")
        for j, n in enumerate(masses):
            x = mx + j * (cw + gx)
            if rlab == "Intermittent":
                round_box(ax_c, x, y, cw, ch, fc, fc, lw=0.0)
            else:
                round_box(ax_c, x, y, cw, ch, fc, GREY, lw=0.9)
            particles(ax_c, x + cw / 2, y + ch / 2, n, ec, spread=0.05, seed=10 * i + j, yscale=yc)

    inter_y = row_ys_c[1]
    halo_l, halo_tb, halo_r = 0.018, 0.015, 0.010
    ax_c.add_patch(FancyBboxPatch(
        (mx - halo_l, inter_y - halo_tb),
        2 * cw + gx + halo_l + halo_r,
        ch + 2 * halo_tb,
        boxstyle="round,pad=0.0,rounding_size=0.03",
        facecolor="none", edgecolor=AMBER, linewidth=1.55,
        linestyle=(0, (5, 3)), zorder=6, clip_on=False,
    ))

    x_right = mx + 2 * cw + gx + 0.045
    y_lo, y_hi = row_ys_c[2], row_ys_c[0] + ch
    y_mid = 0.5 * (y_lo + y_hi)
    ax_c.plot([x_right, x_right], [y_lo, y_hi], color=GREY, lw=0.7, solid_capstyle="round", clip_on=False)
    ax_c.plot([x_right - 0.01, x_right], [y_lo, y_lo], color=GREY, lw=0.7, clip_on=False)
    ax_c.plot([x_right - 0.01, x_right], [y_hi, y_hi], color=GREY, lw=0.7, clip_on=False)

    sx, sy = 0.84, y_mid - 0.13
    ax_c.plot([x_right, sx], [y_mid, y_mid], color=GREY, lw=0.7, clip_on=False)
    round_box(ax_c, sx, sy, 0.15, 0.26, WHITE, NAVY, lw=1.0)
    ax_c.text(sx + 0.075, sy + 0.155, r"$D_{\mathrm{BC}}$", fontsize=10, ha="center",
              color=NAVY, fontweight="bold")
    ax_c.text(sx + 0.075, sy + 0.055, "sum of\nsix cells", fontsize=6.5, ha="center",
              va="top", color=GREY)

    # ===== C inset (same grid row as pair states) =====
    round_box(ax_ins, 0.04, 0.08, 0.92, 0.84, AMBER_LT, AMBER, lw=1.3, rs=0.04)
    ax_ins.text(0.08, 0.72, "Within intermittent set", fontsize=9, color=AMBER, fontweight="bold")
    ax_ins.text(0.08, 0.42, r"$D_{\mathrm{inter}} = D_{\mathrm{both}} + D_{\mathrm{det}}$",
                fontsize=10.5, color=NAVY)
    ax_ins.text(0.08, 0.18, "both-detected mass  ·  one-sided-detection mass",
                fontsize=7.5, color=GREY)
    particles(ax_ins, 0.72, 0.42, 5, OCEAN, spread=0.045, seed=42, yscale=yi)
    particles(ax_ins, 0.86, 0.42, 6, AMBER, spread=0.045, seed=43, yscale=yi)

    # ===== arrows: grey A→B / B→C and amber ↓ all same size =====
    fig.canvas.draw()
    pa = ax_a.get_position()
    pb = ax_b.get_position()
    pc = ax_c.get_position()
    pleg = ax_leg.get_position()
    pin = ax_ins.get_position()

    ax_ov = fig.add_axes([0, 0, 1, 1], zorder=30)
    ax_ov.set_axis_off()
    ax_ov.set_xlim(0, 1)
    ax_ov.set_ylim(0, 1)

    # Blue arrows at the 12-month cycle centre (A circle), not the B-band midline
    y_clock = pa.y0 + cc[1] * (pa.y1 - pa.y0)
    for mid_x in (0.5 * (pa.x1 + pb.x0), 0.5 * (pb.x1 + pc.x0)):
        add_arrow_px(fig, ax_ov, mid_x, y_clock, "h", OCEAN)

    # Amber ↓: same pixel shaft length as the blue arrows
    x_down = 0.5 * (pc.x0 + pc.x1)
    mid_y = 0.5 * (pc.y0 + pin.y1)
    add_arrow_px(fig, ax_ov, x_down, mid_y, "v", AMBER)

    fig.text(
        0.50, 0.035,
        "Ecological question: how abundance divergence among co-detected taxa "
        "and the size of the jointly detected set vary with seasonal distance.",
        fontsize=8.5, ha="center", va="center", color=GREY, style="italic",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor=BG)
    fig.savefig(OUT_PDF, facecolor=BG)
    plt.close(fig)
    print("Wrote", OUT_PNG)
    print("Wrote", OUT_PDF)


if __name__ == "__main__":
    draw()
