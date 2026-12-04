"""Build the beginner deck's figures (img/b_*.png) from the real project data; camera 75 is the running example.

Run from the repo root:  python -X utf8 docs/slides/beginner/make_figures.py  [data folder] [output folder]
Defaults: data/ and docs/slides/beginner/img/. Needs the pipeline tables and the raw photos of camera 75
(data/raw/), so it needs the full dataset, not the sample bundle. Also writes hero_boxes.csv, the detected
boxes of the hero photo that the deck's table shows. Charts use the Segoe UI font (Windows).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "data"   # project data folder
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "img"             # this deck's img folder
OUT.mkdir(parents=True, exist_ok=True)
CAM, HERO, WET = 75, "75_20260829_120047", "75_20260829_151047"

INK, INK2, INK3, GRID = "#0B0B0B", "#52514E", "#8A8984", "#E6E5E0"
BLUE, ORANGE, AQUA, PURPLE, RED = "#2A78D6", "#EB6834", "#1BAF7A", "#7A5BD0", "#D64545"
CLS_COL = {"car": BLUE, "bus": AQUA, "truck": AQUA, "motorcycle": ORANGE, "bicycle": ORANGE, "person": PURPLE}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.edgecolor": INK3, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#FCFCFB", "axes.facecolor": "#FCFCFB", "savefig.facecolor": "#FCFCFB"})

f = pd.read_parquet(D / "processed/image_features.parquet")
path = dict(zip(f.image_id, f.path))


def img(image_id):
    return Image.open(D / "raw" / path[image_id]).convert("RGB")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


# 1. hero photo, enlarged 3x
hero = img(HERO)
hero.resize((352 * 3, 288 * 3), Image.LANCZOS).save(OUT / "b_hero.png")
img(WET).resize((352 * 3, 288 * 3), Image.LANCZOS).save(OUT / "b_wet.png")

# 2. pixels: zoom into a 14x10 block
x0, y0, w, h = 166, 196, 14, 10
grey = np.asarray(hero.convert("L")).astype(int)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
a.imshow(hero); a.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=RED, lw=2)); a.axis("off")
a.set_title("The photo: 352 × 288 pixels", loc="left", fontsize=12, color=INK)
crop = np.asarray(hero)[y0:y0 + h, x0:x0 + w]
b.imshow(crop, interpolation="nearest")
for yy in range(h):
    for xx in range(w):
        v = grey[y0 + yy, x0 + xx]
        b.text(xx, yy, str(v), ha="center", va="center", fontsize=7, color="white" if v < 120 else "black")
b.set_xticks(np.arange(-.5, w, 1), minor=True); b.set_yticks(np.arange(-.5, h, 1), minor=True)
b.grid(which="minor", color="white", lw=0.6); b.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
b.set_title("Zoomed into the red box: each square is one pixel\n(number = its brightness, 0 = black … 255 = white)",
            loc="left", fontsize=11, color=INK)
save(fig, "b_pixels.png")

# 3. one camera through one day
g = f[(f.camera_id == CAM) & (f.date == "2026-08-29")].sort_values("timestamp")
picks = ["06:05", "08:00", "10:00", "12:00", "14:00", "15:10", "17:00", "19:00"]
fig, axs = plt.subplots(2, 4, figsize=(13, 5.6))
for ax, t in zip(axs.flat, picks):
    r = g.iloc[(g.timestamp.dt.strftime("%H:%M") >= t).values.argmax()]
    ax.imshow(img(r.image_id)); ax.axis("off")
    ax.set_title(r.timestamp.strftime("%H:%M"), fontsize=12, color=INK, loc="left")
fig.subplots_adjust(wspace=0.04, hspace=0.16)
save(fig, "b_day_strip.png")

# 4. map of the 100 cameras
cams = pd.read_parquet(D / "processed/cameras.parquet")
pois = pd.read_parquet(D / "external/osm_pois.parquet")
fig, ax = plt.subplots(figsize=(6.2, 6.2))
rs = pois[pois.poi_type == "rail_station"]
ax.scatter(rs.lon, rs.lat, s=6, color=GRID, label="rail stations (for orientation)", zorder=1)
ax.scatter(cams.lon if "lon" in cams else cams.longitude, cams.latitude, s=22, color=BLUE, label="the 100 cameras", zorder=2)
c75 = cams[cams.camera_id == CAM].iloc[0]
ax.scatter([c75.longitude], [c75.latitude], s=140, facecolor="none", edgecolor=ORANGE, lw=2.5, zorder=3)
ax.annotate("camera 75\n(our example)", (c75.longitude, c75.latitude), xytext=(25, -30), textcoords="offset points",
            color=ORANGE, fontsize=11, fontweight="bold", arrowprops=dict(arrowstyle="-", color=ORANGE))
ax.set_aspect(1 / np.cos(np.radians(13.75)))
ax.set_xlim(cams.longitude.min() - 0.03, cams.longitude.max() + 0.03)
ax.set_ylim(cams.latitude.min() - 0.03, cams.latitude.max() + 0.03)
ax.set_xlabel("longitude (east →)"); ax.set_ylabel("latitude (north →)")
ax.legend(loc="upper left", frameon=False, fontsize=9)
save(fig, "b_camera_map.png")

# 5. what the quality numbers measure
q = pd.read_parquet(D / "interim/image_quality.parquet").set_index("image_id")
hq = q.loc[HERO]
g_im = hero.convert("L")
edges = g_im.filter(ImageFilter.FIND_EDGES)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
axs[0].imshow(hero); axs[0].set_title("1. The photo", loc="left", fontsize=12)
axs[1].imshow(g_im, cmap="gray", vmin=0, vmax=255)
axs[1].set_title(f"2. Grey version → brightness {hq.brightness:.0f},\n    contrast {hq.contrast:.0f}", loc="left", fontsize=12)
axs[2].imshow(np.asarray(edges), cmap="gray", vmin=0, vmax=80)
axs[2].set_title(f"3. Edges only → sharpness {hq.sharpness:,.0f}\n    (more crisp edges = sharper)", loc="left", fontsize=12)
for ax in axs: ax.axis("off")
save(fig, "b_quality_measures.png")

# 6. detection boxes on the hero photo
boxes = pd.read_parquet(D / "interim/boxes.parquet")
hb = boxes[boxes.image_id == HERO].sort_values("conf", ascending=False).reset_index(drop=True)
hb["row"] = hb.index + 1
thr = hb.cls.map({"person": 0.15}).fillna(0.20)
hb["kept"] = hb.conf >= thr
S = 3
LBL = {7: "r", 10: "b", 11: "r", 19: "l", 14: "l", 15: "b"}


def place(r, lbl, gap=0.5):
    pos = lbl.get(r.row, "tl")
    if pos == "r":
        return r.x2 + gap, (r.y1 + r.y2) / 2, "left", "center"
    if pos == "l":
        return r.x1 - gap, (r.y1 + r.y2) / 2, "right", "center"
    if pos == "b":
        return r.x1, r.y2 + gap, "left", "top"
    return r.x1, r.y1 - gap, "left", "bottom"


fig, ax = plt.subplots(figsize=(9, 7.4))
ax.imshow(hero.resize((352 * S, 288 * S), Image.LANCZOS)); ax.axis("off")
for _, r in hb.iterrows():
    col = CLS_COL[r.cls] if r.kept else "white"
    ax.add_patch(Rectangle((r.x1 * S, r.y1 * S), (r.x2 - r.x1) * S, (r.y2 - r.y1) * S, fill=False, ec=col,
                           lw=2.2 if r.kept else 1.0, ls="-" if r.kept else (0, (3, 2))))
    if r.kept:
        lx, ly, ha, va = place(r, LBL)
        ax.text(lx * S, ly * S, str(r.row), color="white", fontsize=9, fontweight="bold", ha=ha, va=va,
                bbox=dict(boxstyle="square,pad=0.15", fc=col, ec="none"))
save(fig, "b_detect_boxes.png")
hb.to_csv(HERE / "hero_boxes.csv", index=False)

# 7. rider rule close-up (right-hand lane of the hero photo)
kept = hb[hb.kept].copy()
persons = kept[kept.cls == "person"]
bikes = kept[kept.cls.isin(["motorcycle", "bicycle"])]
match = {}
for _, p in persons.iterrows():
    cx, cy = (p.x1 + p.x2) / 2, (p.y1 + p.y2) / 2
    for _, bk in bikes.iterrows():
        bw, bh = bk.x2 - bk.x1, bk.y2 - bk.y1
        if bk.x1 - 0.3 * bw <= cx <= bk.x2 + 0.3 * bw and bk.y1 - 1.2 * bh <= cy <= bk.y2:
            match[p.row] = bk.row
print("rider matches (person row -> bike row):", match)
print("persons:", list(persons.row), "bikes:", list(bikes.row))
cx0, cy0, cx1, cy1 = 160, 135, 268, 275
fig, ax = plt.subplots(figsize=(6, 7.2))
ax.imshow(hero.crop((cx0, cy0, cx1, cy1)).resize(((cx1 - cx0) * 6, (cy1 - cy0) * 6), Image.LANCZOS))
for _, r in kept[kept.cls.isin(["person", "motorcycle", "bicycle"]) & (kept.y1 >= cy0)].iterrows():
    col = CLS_COL[r.cls]
    if r.cls == "person":
        col = INK3 if r.row in match else PURPLE
    ax.add_patch(Rectangle(((r.x1 - cx0) * 6, (r.y1 - cy0) * 6), (r.x2 - r.x1) * 6, (r.y2 - r.y1) * 6,
                           fill=False, ec=col, lw=2.2))
    lx, ly, ha, va = place(r, LBL, 0.3)
    ax.text((lx - cx0) * 6, (ly - cy0) * 6, f"{r.row}", color="white", fontsize=11, fontweight="bold",
            ha=ha, va=va, clip_on=True, bbox=dict(boxstyle="square,pad=0.15", fc=col, ec="none"))
for _, r in hb[~hb.kept & (hb.cls == "motorcycle") & (hb.y1 >= cy0)].iterrows():
    ax.add_patch(Rectangle(((r.x1 - cx0) * 6, (r.y1 - cy0) * 6), (r.x2 - r.x1) * 6, (r.y2 - r.y1) * 6,
                           fill=False, ec="white", lw=1.4, ls=(0, (4, 3))))
    ax.text((r.x2 - cx0) * 6, (r.y2 - cy0) * 6 + 2, f"{r.row}", color=INK, fontsize=10, fontweight="bold",
            ha="right", va="top", clip_on=True, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
ax.axis("off")
save(fig, "b_riders.png")

# 8. camera 75 on 29 Aug: weather grid vs the photos
w = pd.read_parquet(D / "external/weather_hourly.parquet")
w = w[(w.camera_id == CAM) & (w.hour.dt.date.astype(str) == "2026-08-29") & w.hour.dt.hour.between(6, 21)]
gu = g[g.usable]
hours = gu.timestamp.dt.hour + gu.timestamp.dt.minute / 60
fig, axs = plt.subplots(3, 1, figsize=(11, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1.1]})
axs[0].bar(w.hour.dt.hour + 0.5, w.precipitation, width=0.9, color=BLUE)
axs[0].set_ylabel("mm in the hour")
axs[0].set_title("A. Open-Meteo weather model (scraped): rain in the hour, for this camera's square", loc="left", fontsize=11.5)
axs[1].plot(hours, gu.p_wet, color=ORANGE, lw=1.8, marker="o", ms=3)
axs[1].axhline(0.5, color=INK3, ls="--", lw=1); axs[1].text(6.1, 0.53, "threshold 0.5: above = wet road", fontsize=9, color=INK2)
axs[1].set_ylim(0, 1); axs[1].set_ylabel("p_wet")
axs[1].set_title("B. CLIP's wet-road score for each photo from camera 75", loc="left", fontsize=11.5)
axs[2].bar(hours, gu.n_two_wheeler, width=0.14, color=ORANGE, label="motorbikes + bicycles")
axs[2].plot(hours, gu.n_car, color=BLUE, lw=1.4, label="cars")
axs[2].set_ylabel("count in photo"); axs[2].legend(frameon=False, fontsize=9, loc="upper right")
axs[2].set_title("C. Vehicles the detector counted in each photo", loc="left", fontsize=11.5)
axs[2].set_xlim(6, 21.2); axs[2].set_xticks(range(6, 22, 2)); axs[2].set_xticklabels([f"{h:02d}:00" for h in range(6, 22, 2)])
for ax in axs:
    ax.axvspan(15, 21.2, color=ORANGE, alpha=0.06, lw=0)
save(fig, "b_rain_day.png")

# 9. places within 500 m of camera 75 (metres east / north)
lat0, lon0 = c75.latitude, c75.longitude
pois["e"] = (pois.lon - lon0) * 111320 * np.cos(np.radians(lat0))
pois["n"] = (pois.lat - lat0) * 110540
near = pois[(pois.e ** 2 + pois.n ** 2) <= 650 ** 2]
tcol = {"bus_stop": BLUE, "mall": ORANGE, "temple": PURPLE, "fuel": INK3, "office": AQUA, "market": RED, "school": "#C9A227"}
fig, ax = plt.subplots(figsize=(6.4, 6.4))
ax.add_patch(Circle((0, 0), 500, fill=False, ec=INK2, ls="--", lw=1.2))
ax.text(0, 510, "500 m", ha="center", fontsize=9, color=INK2)
for t, gg in near.groupby("poi_type"):
    ax.scatter(gg.e, gg.n, s=36, color=tcol.get(t, INK3), label=t.replace("_", " "), zorder=3)
for _, r in near[near.name.isin(["The Up Rama 3", "Central Rama 3", "Wat Pho Maen Khunaram", "Caltex", "Shell"])].iterrows():
    left = r["name"] in ("The Up Rama 3", "Wat Pho Maen Khunaram")
    off = {"The Up Rama 3": (-8, -14), "Wat Pho Maen Khunaram": (-8, 6)}.get(r["name"], (5, 4))
    ax.annotate(r["name"], (r.e, r.n), xytext=off, textcoords="offset points", fontsize=8.5, color=INK,
                ha="right" if left else "left")
ax.scatter([0], [0], marker="*", s=320, color=ORANGE, ec="white", zorder=4)
ax.annotate("camera 75", (0, 0), xytext=(12, -4), textcoords="offset points", fontsize=10, color=ORANGE, fontweight="bold")
ax.set_aspect("equal"); ax.set_xlim(-650, 650); ax.set_ylim(-650, 650)
ax.set_xlabel("metres east of the camera"); ax.set_ylabel("metres north of the camera")
ax.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=2)
save(fig, "b_places.png")

# 10. complaints near camera 75
t = pd.read_parquet(D / "external/traffy_complaints.parquet")
t["e"] = (t.lon - lon0) * 111320 * np.cos(np.radians(lat0))
t["n"] = (t.lat - lat0) * 110540
tn = t[(t.e ** 2 + t.n ** 2) <= 650 ** 2]
fig, ax = plt.subplots(figsize=(6.4, 6.4))
ax.add_patch(Circle((0, 0), 500, fill=False, ec=INK2, ls="--", lw=1.2))
other = tn[~tn.is_traffic]; traf = tn[tn.is_traffic]
ax.scatter(other.e, other.n, s=22, color=INK3, alpha=0.7, label=f"other complaints")
ax.scatter(traf.e, traf.n, s=30, color=RED, label=f"road / traffic complaints")
ax.scatter([0], [0], marker="*", s=320, color=ORANGE, ec="white", zorder=4)
ax.set_aspect("equal"); ax.set_xlim(-650, 650); ax.set_ylim(-650, 650)
ax.set_xlabel("metres east of the camera"); ax.set_ylabel("metres north of the camera")
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "b_complaints.png")
inside = tn[(tn.e ** 2 + tn.n ** 2) <= 500 ** 2]
print("complaints within 500 m:", len(inside), "traffic:", int(inside.is_traffic.sum()))

# 11. camera 75's normal level and pcu_index
u = f[(f.camera_id == CAM) & f.usable & (f.day_type == "weekday")]
med = f[(f.camera_id == CAM) & f.usable].pcu.median()
byh = u.groupby("hour").pcu.mean()
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.bar(byh.index, byh.values, color=BLUE, width=0.75)
ax.axhline(med, color=ORANGE, lw=2, label=f"camera 75's normal level (median PCU = {med:.1f})")
ax.legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, 1.0))
ax.set_ylim(0, 20)
for hh in (8, 13, 20):
    ax.text(hh, byh[hh] + 0.3, f"index {byh[hh] / med:.2f}", ha="center", fontsize=9, color=INK2)
ax.set_xticks(range(6, 22, 2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(6, 22, 2)])
ax.set_ylabel("average PCU per photo"); ax.set_title("Camera 75 on weekdays: average traffic in each hour", loc="left", fontsize=11.5)
save(fig, "b_index.png")

# 12. the matched comparison, shown on camera 75
day = f[f.usable & f.hour.between(7, 18) & (f.camera_id == CAM)].copy()
cells = day.groupby(["hour", "day_type", "is_wet"]).agg(n=("image_id", "size"), tw=("n_two_wheeler", "mean"),
                                                        car=("n_car", "mean")).reset_index()
print("\nCAMERA 75 cells (hour, day_type, is_wet):\n", cells.to_string())
# camera 335 wet shelter frame (Ban Khaek, camera 595)
g595 = f[(f.camera_id == 595) & (f.date == "2026-08-29") & f.usable & f.hour.between(15, 16)].sort_values("p_wet")
r595 = g595.iloc[-1]
img(r595.image_id).resize((352 * 3, 288 * 3), Image.LANCZOS).save(OUT / "b_shelter.png")
print("shelter frame", r595.image_id, r595.p_wet)
print("hero kept rows:\n", hb[["row", "cls", "conf", "x1", "y1", "x2", "y2", "area_frac", "kept"]].round(3).to_string())
