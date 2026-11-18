"""One look for every chart in notebooks, slides and the dashboard.

Colours follow the entity, never the rank: a car is always blue, rain is always blue, etc.
Palette = validated categorical order (adjacent-pair CVD dE >= 8 on light and dark surfaces).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from pipeline import config

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ("#2a78d6", "#d9d8d3", "#eb6834")  # less -> same -> more
INK, INK_2, INK_3, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"

# Fixed identities
VEHICLE = {"car": SERIES[0], "two_wheeler": SERIES[1], "heavy": SERIES[2]}
VEHICLE_LABEL = {"car": "Cars", "two_wheeler": "Motorbikes", "heavy": "Buses & trucks"}
WEATHER = {"rain": SERIES[0], "dry": SERIES[1]}
DAYTYPE = {"weekday": SERIES[0], "weekend": SERIES[1]}


def use() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK_3, "ytick.color": INK_3, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "font.family": "sans-serif",
        # Thai camera names need a Thai-capable fallback (Windows ships Leelawadee UI / Tahoma)
        "font.sans-serif": ["Segoe UI", "Leelawadee UI", "Tahoma", "DejaVu Sans"],
    })


def camera_label(camera_id, name_en, width: int = 30) -> str:
    """Short English label for a camera. Thai-only names (the CSV's 'connect BMAcctv' rows) become
    'Camera <id>' — chart fonts can't be trusted to draw Thai."""
    name = str(name_en)
    if any("฀" <= ch <= "๿" for ch in name):
        return f"Camera {camera_id}"
    for prefix in ("Footbridge in front of ", "Footbridge near ", "Footbridge ", "Opposite "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name if len(name) <= width else name[: width - 1].rstrip() + "…"


def save(fig, name: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png")
    plt.close(fig) if not mpl.is_interactive() else None
