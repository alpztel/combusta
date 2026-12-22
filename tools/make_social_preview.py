"""Draw ``assets/social_preview.png``, the image shown when a link to the project is shared.

    python tools/make_social_preview.py

The curves are the two manufactured example cases, not measured data.
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from combusta import load_case

ROOT = Path(__file__).resolve().parents[1]
NAVY, GOLD, WHITE = "#004488", "#DDAA33", "#FFFFFF"


def main() -> None:
    fig = Figure(figsize=(12.8, 6.4), dpi=100, facecolor=NAVY)
    FigureCanvasAgg(fig)
    fig.text(0.06, 0.66, "Combusta", color=WHITE, fontsize=66, fontweight="bold")
    fig.text(0.06, 0.46, "Engine cycle analysis for CFD\nand test-bench data,\nwith the uncertainty stated.",
             color=WHITE, fontsize=21, va="center", linespacing=1.5)
    fig.text(0.06, 0.17, "pip install combusta", color=GOLD, fontsize=21, family="monospace")
    ax = fig.add_axes((0.61, 0.17, 0.34, 0.68), facecolor="none")
    for name, color in (("synthetic_slow_burn", WHITE), ("synthetic_fast_burn", GOLD)):
        trace = load_case(ROOT / "examples" / "cases" / name).case.trace
        ax.plot(trace.crank_angle_deg, trace.pressure_pa / 1e5, color=color, linewidth=4)
    ax.set_xlim(-60, 90)
    ax.set_xlabel("Crank angle [deg ATDC]", color=WHITE, fontsize=15)
    ax.set_ylabel("Cylinder pressure [bar]", color=WHITE, fontsize=15)
    ax.tick_params(colors=WHITE, labelsize=13)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(WHITE)
    fig.savefig(ROOT / "assets" / "social_preview.png", facecolor=NAVY, metadata={"Software": None})


if __name__ == "__main__":
    main()
