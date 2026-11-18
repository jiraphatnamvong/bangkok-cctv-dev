# %% [markdown]
# # 01 · Data audit — what is in the 61,319 photos?
#
# **Question:** before counting anything, can we trust the raw data? Where do time and camera come from,
# what is the coverage, and which frames are broken?
#
# Inputs: `image_catalog.parquet` (step 1), `image_quality.parquet` (step 2), `ocr_clock_check.parquet` (step 2b).

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pipeline import config
from analysis import style
style.use()

cat = pd.read_parquet(config.CATALOG)
q = pd.read_parquet(config.QUALITY)
cams = pd.read_parquet(config.CAMERAS)
d = cat.merge(q, on="image_id")
print(f"{len(d):,} images · {d.camera_id.nunique()} cameras · {d.timestamp.min()} → {d.timestamp.max()}")

# %% [markdown]
# ## 1. Where time and camera come from
# Both are in the file name: `<camera_id>_<location>_<direction>_<YYYYMMDD>_<HHMMSS>.jpg`.
# Every one of the 61,319 names matched the pattern, and the id in the name always equals the folder name.

# %%
print("names parsed:", cat.name_parsed.mean())
print("camera id in name == folder:", (cat.camera_id == cat.folder_camera_id).mean())
print("frame sizes:\n", (cat.width.astype(str) + "x" + cat.height.astype(str)).value_counts().to_string())

# %% [markdown]
# ## 2. Coverage: 7 days (Tue 25 – Mon 31 Aug 2026), 06:00–21:00, one frame every ~10 minutes

# %%
gap = cat.sort_values(["camera_id", "timestamp"]).groupby("camera_id").timestamp.diff().dt.total_seconds() / 60
print("median minutes between frames of one camera:", gap.median())
# hours 06-20 only: the 21:00 hour holds just the last frame of each day and would look like a gap
in_hours = cat[cat.hour.between(6, 20)]
grid = in_hours.assign(slot=in_hours.timestamp.dt.floor("h")).groupby(["camera_id", "slot"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(11, 4.2))
im = ax.imshow(grid.values, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#ffffff"] + style.SEQ_BLUE[1:]),
               interpolation="nearest")
days = pd.Series(grid.columns)
ticks = days[days.dt.hour == 6].index
ax.set_xticks(ticks, days[ticks].dt.strftime("%a %d"))
ax.set_yticks([])
ax.set_ylabel("100 cameras")
ax.set_title("Frames per camera-hour: a hole on Thu 27 Aug morning (all cameras)")
ax.grid(False)
fig.colorbar(im, ax=ax, label="frames in the hour", shrink=0.8)
style.save(fig, "01_coverage")
plt.show()

# %%
print(cat.groupby("date").size().to_string())
thu = cat[cat.date == "2026-08-27"].groupby("hour").size()
print("\nThu 27 Aug frames by hour:\n", thu.to_string())

# %% [markdown]
# The scraper missed most of **Thu 27 Aug 06:00–09:00** for every camera (a collection outage, not a traffic
# effect). Analyses that compare days use per-hour means, so the missing morning does not bias them.

# %% [markdown]
# ## 3. Broken frames
# | Flag | Rule | Why |
# |---|---|---|
# | blank | grey-level std < 8 | white "camera offline" page |
# | off-size | size ≠ the camera's usual size | offline page (400×266) and colour-bar test card (246×205) |
# | corrupt | ≥ 5 % flat pure-green pixels | JPEG cut off mid-download; the rest decodes as green |
# | frozen | same MD5 as the previous frame | feed stuck (none found) |
# | placeholder | same file at ≥ 3 cameras | shared error image (none found) |

# %%
flags = ["is_blank", "is_off_size", "is_corrupt", "is_frozen", "is_placeholder"]
print(q[flags].sum().to_string())
print(f"\nusable: {q.usable.sum():,} of {len(q):,} ({q.usable.mean():.2%})")
per_cam = (~d.usable).groupby(d.camera_id).sum().sort_values(ascending=False)
print("\ncameras with the most unusable frames:\n", per_cam.head(5).to_string())

# %%
import cv2
examples = [("White offline page (blank)", d[d.is_blank].iloc[0]),
            ("Test card (off-size)", d[d.frame_size == "246x205"].iloc[0]),
            ("Cut-off JPEG (corrupt)", d[d.is_corrupt].iloc[0]),
            ("Normal frame", d[d.usable & (d.lighting == "day")].iloc[500])]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9))
for ax, (title, row) in zip(axes, examples):
    img = cv2.imdecode(np.fromfile(str(config.RAW / row.path), np.uint8), 1)[..., ::-1]
    ax.imshow(cv2.resize(img, (352, 288)))
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():          # a frame so the white page is visible as an image
        sp.set_visible(True); sp.set_color(style.INK_3)
style.save(fig, "01_broken_examples")
plt.show()

# %% [markdown]
# ## 4. Lighting
# Late-August Bangkok: sunrise ≈ 06:05, sunset ≈ 18:37. Frames are tagged day / twilight / night by time,
# and very dark daytime frames (storm cloud) as `dark_day`. Night frames are ~14 % of the data and are
# where detection is weakest (see notebook 02).

# %%
print(q.lighting.value_counts().to_string())
fig, ax = plt.subplots(figsize=(8, 3))
b = d.groupby(d.timestamp.dt.hour + d.timestamp.dt.minute / 60 // 0.5 * 0.5)["brightness"].median()
ax.plot(b.index, b.values, color=style.SERIES[0])
ax.axvspan(18.25, 19, color=style.GRID, label="twilight")
ax.set_xlabel("time of day (h)"); ax.set_ylabel("median brightness (0–255)")
ax.set_title("Image brightness drops after 18:15 — night frames start at 19:00")
style.save(fig, "01_brightness")
plt.show()

# %% [markdown]
# ## 5. Can we trust the time in the file name? (OCR on the printed clock)
# One frame per camera per day at noon (~700 images) was read with EasyOCR and compared with the file-name time.

# %%
ocr_path = config.INTERIM / "ocr_clock_check.parquet"
o = pd.read_parquet(ocr_path)
print(o.clock_status.value_counts().to_string())
read = o[o.clock_status != "no_clock_read"]
print(f"\nOCR read a clock on {len(read)} of {len(o)} photos ({len(read) / len(o):.0%}); the overlay is ~8 px tall, "
      f"so most failures are OCR, not missing clocks.")
print(f"of the readable ones, {(read.clock_status == 'ok_within_15min').mean():.0%} agree with the file name within 15 min")
ok = o[o.clock_status == "ok_within_15min"]
print(f"\nmedian drift (camera clock − file time): {ok.drift_min.median():+.1f} min; "
      f"90% within {ok.drift_min.abs().quantile(0.9):.1f} min")
bad = o[o.clock_status.isin(["wrong_year", "wrong_month"])].groupby("camera_id").size()
print("cameras whose own clock shows the wrong date on most days:", sorted(int(c) for c in bad[bad >= 2].index),
      "(212 reads 1970, 556 reads May — both checked by eye)")
off = o[o.clock_status == "time_off_by_15min+"].groupby("camera_id").drift_min.median().round()
print(f"cameras whose clock reads hours off (median per camera): {len(off)}; e.g. {off.head(6).to_dict()}")

# %%
fig, ax = plt.subplots(figsize=(8, 3))
ax.hist(ok.drift_min.clip(-15, 15), bins=np.arange(-15, 15.5, 0.5), color=style.SERIES[0])
ax.set_xlabel("camera clock − file-name time (minutes)"); ax.set_ylabel("images")
ax.set_title("Where the clock is readable, it matches the file-name time almost exactly")
style.save(fig, "01_clock_drift")
plt.show()

# %% [markdown]
# ## Takeaways
# * Time and camera come from the file name — no OCR needed for the pipeline. Where OCR can read the printed
#   clock, it agrees with the file name (median gap ≈ 0 min), which validates the file time. A few cameras'
#   own clocks are simply wrong (set to 1970, or May), so the printed clock must **not** be used.
# * 99 %+ of frames are usable. The rest are offline cards and cut-off JPEGs, flagged and excluded.
# * One collection gap: Thu 27 Aug 06:00–09:00.
