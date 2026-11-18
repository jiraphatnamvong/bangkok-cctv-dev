"""Charts made for the slides: big text, direct labels, one message each.

Run from the repo root:  python -X utf8 docs/slides/make_figures.py
Reads the tables the pipeline and notebooks write; saves PNGs to docs/slides/fig/.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analysis import style, topics  # noqa: E402
from pipeline import config  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(config.SEED)
W, H = 11.0, 5.2          # inches, fits the chart area of a 16:9 slide


def slide_style():
    style.use()
    mpl.rcParams.update({
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 15,
        "axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
        "legend.fontsize": 13, "axes.titleweight": "bold", "lines.linewidth": 3,
        "axes.spines.left": False, "ytick.left": False, "figure.dpi": 100, "savefig.dpi": 220,
    })


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("saved", name)


def end_label(ax, x, y, text, color, dy=0.0, weight="bold"):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", ha="left",
                color=color, fontsize=14, fontweight=weight)


# ---------------------------------------------------------------------------------------------------- data
img = topics.load_images()
summ = pd.read_parquet(config.PROCESSED / "camera_summary.parquet")
clusters = pd.read_parquet(config.PROCESSED / "camera_clusters.parquet")
summ = summ.merge(clusters, on="camera_id", how="left")
comp = pd.read_parquet(config.COMPLAINTS)


# ------------------------------------------------------------------------------------------- 1 rhythm
def fig_rhythm():
    d = img.assign(tod=img.timestamp.dt.hour + (img.timestamp.dt.minute // 30) * 0.5)
    d = d[d.tod <= 20.5]
    p = d.groupby(["day_type", "tod"])["pcu_index"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(W, H))
    for dt in ["weekday", "weekend"]:
        ax.plot(p.index, p[dt], color=style.DAYTYPE[dt])
        end_label(ax, p.index[-1], p[dt].iloc[-1], dt.capitalize() + "s", style.DAYTYPE[dt],
                  dy=10 if dt == "weekday" else -10)
    ax.axhline(1, color=style.INK_3, lw=1.2, ls=(0, (4, 4)))
    ax.text(12.0, 0.97, "camera's normal", color=style.INK_3, fontsize=12, va="top", ha="center")
    wd = p["weekday"]
    for t, lab in [(7.5, "07:30"), (17.0, "17:00")]:
        v = wd.loc[t]
        ax.scatter([t], [v], s=90, color=style.DAYTYPE["weekday"], edgecolor=style.SURFACE, linewidth=2, zorder=5)
        ax.annotate(f"{lab}\n+{v - 1:.0%}", (t, v), xytext=(0, 14), textcoords="offset points", ha="center",
                    fontsize=14, fontweight="bold", color=style.INK)
    ax.set_xticks(range(6, 21, 2), [f"{h:02d}:00" for h in range(6, 21, 2)])
    ax.set_ylim(0.35, 1.8)
    ax.set_yticks([0.5, 1.0, 1.5], ["0.5×", "1×", "1.5×"])
    ax.set_xlim(5.8, 21.6)
    save(fig, "rhythm")


# ---------------------------------------------------------------------------------------- 2 rain signals
def fig_rain_signals():
    w = pd.read_parquet(config.WEATHER)
    w = w[(w.hour >= "2026-08-25") & (w.hour < "2026-09-01")]
    model = w.groupby("hour")["precipitation"].mean()
    wet = img.groupby("hour_ts")["is_wet"].mean()
    fig, axes = plt.subplots(2, 1, figsize=(W, H), sharex=True, gridspec_kw={"hspace": 0.45})
    axes[0].bar(model.index, model.values, width=1 / 24, color=style.SERIES[0])
    axes[0].set_title("Weather model (9 km grid): some rain almost every afternoon", loc="left", fontsize=15)
    axes[0].set_yticks([0, 2, 4], ["0", "2", "4 mm/h"])
    axes[1].bar(wet.index, wet.values, width=1 / 24, color=style.SERIES[1])
    axes[1].set_title("Cameras: share of roads that look wet — a few sharp storms", loc="left", fontsize=15)
    axes[1].set_ylim(0, 1)
    axes[1].set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    peak = wet.idxmax()
    axes[1].annotate(f"Sat 29 Aug {peak:%H}:00\n{wet.max():.0%} of cameras wet", (peak, wet.max()),
                     xytext=(40, -10), textcoords="offset points", fontsize=13, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=style.INK_3))
    days = pd.date_range("2026-08-25", "2026-08-31")
    axes[1].set_xticks(days + pd.Timedelta(hours=12), [d.strftime("%a %d") for d in days])
    for a in axes:
        a.grid(axis="x", visible=False)
    save(fig, "rain_signals")


# ----------------------------------------------------------------------------------------- 3 rain effect
def fig_rain_effect():
    eff = pd.read_parquet(config.PROCESSED / "result_rain_effect.parquet").set_index("measure")
    rows = [("n_two_wheeler", "Motorbikes", style.VEHICLE["two_wheeler"]),
            ("n_heavy", "Buses & trucks", style.VEHICLE["heavy"]),
            ("n_car", "Cars", style.VEHICLE["car"]),
            ("sharpness", "Image sharpness\n(camera check)", style.INK_3)]
    fig, ax = plt.subplots(figsize=(W, H))
    for i, (m, lab, col) in enumerate(rows):
        r = eff.loc[m]
        y = len(rows) - 1 - i
        ax.barh(y, r.change_pct, color=col, height=0.62)
        ax.plot([r.ci_low, r.ci_high], [y, y], color=style.INK, lw=1.6)
        ax.text(r.ci_low - 1.2, y, f"{r.change_pct:.0f}%", va="center", ha="right", fontsize=20,
                fontweight="bold", color=col if m != "sharpness" else style.INK_2)
        ax.text(1.0, y, lab, va="center", ha="left", fontsize=15, color=style.INK)
    ax.axvline(0, color=style.INK_2, lw=1.2)
    ax.set_yticks([])
    ax.set_xlim(-58, 22)
    ax.set_xticks([-40, -30, -20, -10, 0], ["−40%", "−30%", "−20%", "−10%", "0"])
    ax.set_xlabel("wet-road frames vs dry frames · same camera, hour and weekday/weekend · line = 95% CI")
    ax.grid(axis="y", visible=False)
    save(fig, "rain_effect")


# ------------------------------------------------------------------------------------------ 4 rain event
def fig_rain_event():
    es = pd.read_parquet(config.PROCESSED / "result_rain_event_study.parquet")  # already 20-min bins
    # 20-minute bins read more clearly than 10-minute points
    es["bin"] = (np.floor(es.lag_min / 20) * 20).astype(int)
    b = es.groupby(["measure", "bin"]).apply(lambda g: np.average(g.mean_rel, weights=g.n), include_groups=False)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axvspan(0, 20, color=style.GRID, lw=0)
    ax.text(10, 1.13, "road turns\nwet", ha="center", va="top", fontsize=12, color=style.INK_2)
    for m, key in [("n_car", "car"), ("n_two_wheeler", "two_wheeler")]:
        s = b.loc[m]
        x = s.index + 10
        ax.plot(x, s.values, color=style.VEHICLE[key], marker="o", ms=9, markeredgecolor=style.SURFACE,
                markeredgewidth=2)
        end_label(ax, x[-1], s.values[-1], style.VEHICLE_LABEL[key], style.VEHICLE[key])
    two = b.loc["n_two_wheeler"]
    low_bin = two.idxmin()
    ax.annotate(f"{two.min() - 1:+.0%}", (low_bin + 10, two.min()), xytext=(0, -26), textcoords="offset points",
                ha="center", fontsize=16, fontweight="bold", color=style.VEHICLE["two_wheeler"])
    ax.axhline(1, color=style.INK_3, lw=1.2, ls=(0, (4, 4)))
    ax.set_ylim(0.75, 1.15)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1], ["0.8×", "0.9×", "normal", "1.1×"])
    ax.set_xticks(range(-60, 121, 30), [f"{t:+d} min" if t else "0" for t in range(-60, 121, 30)])
    ax.set_xlim(-65, 150)
    save(fig, "rain_event")


# -------------------------------------------------------------------------------------------- 5 clusters
def fig_clusters():
    prof = topics.hourly_profiles(img, "weekday").join(summ.set_index("camera_id")["cluster_name"])
    cen = prof.groupby("cluster_name").mean().T
    sizes = summ.cluster_name.value_counts()
    order = ["Morning-rush roads (peak 7:00)", "All-day busy roads (flat)", "Evening-rush roads (peak 17:00)"]
    short = {order[0]: "Morning rush", order[1]: "All-day", order[2]: "Evening rush"}
    fig, ax = plt.subplots(figsize=(W, H))
    for i, n in enumerate(order):
        col = style.SERIES[[0, 2, 1][i]]
        ax.plot(cen.index, cen[n], color=col)
        pk = cen[n].idxmax() if i != 1 else 20
        y = cen[n].loc[pk]
        ax.annotate(f"{short[n]}\n{sizes[n]} cameras", (pk, y), xytext=(10, 0 if i != 1 else 10),
                    textcoords="offset points", fontsize=14, fontweight="bold", color=col, va="center")
    ax.axhline(1, color=style.INK_3, lw=1.2, ls=(0, (4, 4)))
    ax.set_xticks(range(6, 21, 2), [f"{h:02d}:00" for h in range(6, 21, 2)])
    ax.set_yticks([0.5, 1, 1.5, 2], ["0.5×", "daily mean", "1.5×", "2×"])
    ax.set_xlim(5.7, 22.3)
    save(fig, "clusters")


# ------------------------------------------------------------------------------------- spearman with CI
def rho_ci(x, y, n_boot=2000):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    r = stats.spearmanr(d.x, d.y)
    boots = []
    for _ in range(n_boot):
        s = d.sample(len(d), replace=True, random_state=int(RNG.integers(1e9)))
        boots.append(stats.spearmanr(s.x, s.y).statistic)
    return r.statistic, np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5), r.pvalue


def rho_chart(rows, name, xlabel):
    fig, ax = plt.subplots(figsize=(W, H))
    ys, labels = [], []
    for i, (lab, (rho, lo, hi, p), col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=col, lw=4, alpha=0.35, solid_capstyle="round")
        ax.scatter([rho], [y], s=230, color=col, edgecolor=style.SURFACE, linewidth=2.5, zorder=5)
        ax.text(hi + 0.03, y, f"ρ = {rho:.2f}", va="center", fontsize=15, fontweight="bold", color=col)
        ys.append(y); labels.append(lab)
    ax.set_yticks(ys, labels, fontsize=15, color=style.INK)   # labels live outside the plot: no collisions
    ax.axvline(0, color=style.INK_2, lw=1.2)
    ax.set_xlim(-0.45, 0.95)
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    save(fig, name)


# -------------------------------------------------------------------------------------------- 6 places
def fig_places():
    s = summ.copy()  # weekend_ratio and morning_peak come with the cluster table (notebook 05)
    s["n_school_any"] = s.n_school + s.n_university
    s["n_shop_any"] = s.n_mall + s.n_market
    held, failed = style.SERIES[1], style.INK_3
    rows = [
        ("Markets nearby → motorbike share", rho_ci(s.n_market, s.share_two_wheeler), held),
        ("Bus stops nearby → motorbike share", rho_ci(s.n_bus_stop, s.share_two_wheeler), held),
        ("Schools nearby → morning peak", rho_ci(s.n_school_any, s.morning_peak), failed),
        ("Malls & markets → busier weekends", rho_ci(s.n_shop_any, s.weekend_ratio), failed),
        ("Rail station → motorbike share", rho_ci(s.n_rail_station, s.share_two_wheeler), failed),
    ]
    rho_chart(rows, "places", "Spearman ρ across 100 cameras (places within 500 m) · line = 95% CI")


# ----------------------------------------------------------------------------------- 7 complaints where
def fig_complaints_where():
    rows = [
        ("How full the road is (cameras)", rho_ci(summ.mean_area, summ.complaints_traffic), style.INK_3),
        ("Malls within 500 m", rho_ci(summ.n_mall, summ.complaints_traffic), style.SERIES[0]),
        ("Rail stations within 500 m", rho_ci(summ.n_rail_station, summ.complaints_traffic), style.SERIES[0]),
        ("Markets within 500 m", rho_ci(summ.n_market, summ.complaints_traffic), style.SERIES[0]),
    ]
    rho_chart(rows, "complaints_where", "Spearman ρ with traffic complaints within 500 m (100 cameras) · line = 95% CI")


# ------------------------------------------------------------------------------------ 8 complaints when
def fig_complaints_when():
    traffic = img[img.day_type == "weekday"].groupby("hour")["pcu_index"].mean()
    cw = comp[(comp.timestamp >= "2026-08-25") & (comp.timestamp < "2026-09-01") & (comp.timestamp.dt.day_of_week < 5)]
    ct = cw[cw.is_traffic].groupby(cw.timestamp.dt.hour).size()
    both = pd.DataFrame({"t": traffic, "c": ct}).dropna()   # same hours as notebook 06
    both = both / both.mean()                       # both indexed to their own mean: one honest axis
    r = stats.spearmanr(both.t, both.c)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.bar(both.index, both.c, color=style.SERIES[1], alpha=0.85, width=0.7, edgecolor=style.SURFACE, linewidth=2)
    ax.plot(both.index, both.t, color=style.SERIES[0], marker="o", ms=8, markeredgecolor=style.SURFACE, markeredgewidth=2)
    end_label(ax, both.index[-1], both.t.iloc[-1], "Traffic (cameras)", style.SERIES[0], dy=-14)
    ax.text(both.index[-1] + 0.6, both.c.iloc[-1] + 0.12, "Complaints filed", color=style.SERIES[1],
            fontsize=14, fontweight="bold", ha="left")
    ax.axhline(1, color=style.INK_3, lw=1.2, ls=(0, (4, 4)))
    ax.set_xticks(range(6, 21, 2), [f"{h:02d}:00" for h in range(6, 21, 2)])
    ax.set_yticks([0.5, 1, 1.5], ["0.5×", "average hour", "1.5×"])
    ax.set_xlim(5.4, 24.5)
    ax.set_title(f"Weekdays 25–31 Aug · both scaled to their own average hour · ρ = {r.statistic:.2f}",
                 loc="left", fontsize=13, fontweight="normal", color=style.INK_2)
    save(fig, "complaints_when")


# --------------------------------------------------------------------------------------- 9 raw montage
def fig_raw():
    f = pd.read_parquet(config.FEATURES)
    picks = [
        ("Daytime traffic", f[(f.lighting == "day") & f.usable & (f.n_vehicles > 15)].iloc[100]),
        ("Rain at night", f[(f.lighting == "night") & (f.is_wet == True)].iloc[50]),  # noqa: E712
        ("Storm, lens wet", f[f.is_wet & (f.lighting == "day") & (f.p_wet > 0.85)].iloc[3]),
        ("Test card (offline)", f[f.is_off_size & (f.frame_size == "246x205")].iloc[0]),
        ("Cut-off JPEG", f[f.is_corrupt].iloc[0]),
        ("Camera clock says 1970", f[(f.camera_id == 212) & f.usable & (f.hour == 12)].iloc[0]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(W, 5.6), gridspec_kw={"wspace": 0.04, "hspace": 0.16})
    for ax, (title, r) in zip(axes.flat, picks):
        im = cv2.imdecode(np.fromfile(str(config.RAW / r.path), np.uint8), 1)[..., ::-1]
        ax.imshow(cv2.resize(im, (352, 288)))
        ax.set_title(title, fontsize=14, loc="left", fontweight="bold")
        ax.axis("off")
    save(fig, "raw")


# ------------------------------------------------------------------------------------- 10 detection
def fig_detection():
    from pipeline import detect
    lab = (pd.read_csv(config.LABELS / "label_sample.csv").merge(pd.read_csv(config.LABELS / "manual_counts.csv"), on="label_idx")
           .dropna(subset=["car"]))
    boxes = pd.read_parquet(config.BOXES, filters=[("image_id", "in", lab.image_id.tolist())])
    ev = lab.merge(detect.counts_per_image(boxes, lab.image_id), on="image_id")
    show = ev.sort_values("car").iloc[[12, 30]]
    colour = {"car": style.VEHICLE["car"], "motorcycle": style.VEHICLE["two_wheeler"], "bicycle": style.VEHICLE["two_wheeler"],
              "person": style.VEHICLE["two_wheeler"], "bus": style.VEHICLE["heavy"], "truck": style.VEHICLE["heavy"]}
    fig = plt.figure(figsize=(W, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.28)
    for k, (_, r) in enumerate(show.iterrows()):
        ax = fig.add_subplot(gs[0, k])
        im = cv2.imdecode(np.fromfile(str(config.RAW / r.path), np.uint8), 1)[..., ::-1].copy()
        bx = boxes[(boxes.image_id == r.image_id) & (boxes.conf >= boxes.cls.map(config.CLASS_CONF).fillna(config.YOLO_CONF))]
        ax.imshow(im)
        for _, b in bx.iterrows():
            ax.add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, lw=1.8, ec=colour[b.cls]))
        ax.set_title(f"model {int(r.n_vehicles)} · human {int(r.car + r.two_wheeler + r.heavy)}", fontsize=14, loc="left")
        ax.axis("off")
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(ev.car, ev.n_car, s=70, color=style.VEHICLE["car"], edgecolor=style.SURFACE, linewidth=1.5)
    m = max(ev.car.max(), ev.n_car.max()) + 2
    ax.plot([0, m], [0, m], color=style.INK_3, lw=1.2, ls=(0, (4, 4)))
    ax.text(m * 0.62, m * 0.72, "perfect", color=style.INK_3, fontsize=12, rotation=38)
    ax.set_xlabel("cars counted by a human"); ax.set_ylabel("cars found by the model")
    ax.set_title(f"39 photos · ρ = {stats.spearmanr(ev.car, ev.n_car).statistic:.2f}", fontsize=14, loc="left")
    ax.set_xlim(0, m); ax.set_ylim(0, m)
    mpl.rcParams["axes.spines.left"] = True
    save(fig, "detection")


if __name__ == "__main__":
    slide_style()
    for f in [fig_rhythm, fig_rain_signals, fig_rain_effect, fig_rain_event, fig_clusters, fig_places,
              fig_complaints_where, fig_complaints_when, fig_raw, fig_detection]:
        f()
