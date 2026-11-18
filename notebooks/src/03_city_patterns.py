# %% [markdown]
# # 03 · City patterns — how does Bangkok's traffic move through the day?
#
# The baseline every topic builds on: the daily rhythm, weekday vs weekend, the vehicle mix, and which
# cameras are busiest *relative to themselves*.
#
# Unit: usable frames (60.8k). Counts are per frame (one snapshot every ~10 min).

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy import stats
from pipeline import config
from analysis import style, topics
style.use()
img = topics.load_images()
cams = pd.read_parquet(config.PROCESSED / "camera_summary.parquet")
print(f"{len(img):,} usable frames, {img.n_vehicles.sum():,.0f} vehicle detections")

# %% [markdown]
# ## 1. Daily rhythm, weekday vs weekend
# Each camera is scaled to its own mean first (`pcu_index`), so big junctions don't drown out small streets.

# %%
img["tod"] = img.timestamp.dt.hour + (img.timestamp.dt.minute // 30) * 0.5
prof = img.groupby(["day_type", "tod"])["pcu_index"].agg(["mean", "sem"]).reset_index()
fig, ax = plt.subplots(figsize=(9, 3.6))
for dt, g in prof.groupby("day_type"):
    ax.plot(g.tod, g["mean"], color=style.DAYTYPE[dt], label=dt)
    ax.fill_between(g.tod, g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"], color=style.DAYTYPE[dt], alpha=0.15, lw=0)
ax.axhline(1, color=style.INK_3, lw=1, ls="--")
ax.set_xlabel("time of day"); ax.set_ylabel("traffic vs camera's normal (1 = normal)")
ax.set_xticks(range(6, 22, 2))
ax.legend(loc="upper left")
peak_wd = prof[prof.day_type == "weekday"].set_index("tod")["mean"]
pk = peak_wd.idxmax()
ax.set_title(f"Weekdays peak at {int(pk):02d}:{int(pk % 1 * 60):02d} (+{peak_wd.max() - 1:.0%}); weekends start late and stay flat")
style.save(fig, "03_daily_rhythm")
plt.show()

# %%
peaks = prof.loc[prof.groupby("day_type")["mean"].idxmax()]
peaks

# %% [markdown]
# ## 2. Vehicle mix through the day
# Motorbikes are a bigger share of traffic in the morning rush (riders to work and school, motorbike taxis).

# %%
mix = topics.daytime(img).groupby("hour")[["n_car", "n_two_wheeler", "n_heavy"]].sum()
share = mix.div(mix.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(9, 3.4))
bottom = np.zeros(len(share))
for col, key in [("n_car", "car"), ("n_two_wheeler", "two_wheeler"), ("n_heavy", "heavy")]:
    ax.bar(share.index, share[col], bottom=bottom, color=style.VEHICLE[key], label=style.VEHICLE_LABEL[key],
           edgecolor=style.SURFACE, linewidth=2, width=0.85)
    bottom += share[col].values
ax.set_ylim(0, 1); ax.set_ylabel("share of detected vehicles"); ax.set_xlabel("hour")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.18))
ax.set_title("Vehicle mix by hour (daytime frames)")
style.save(fig, "03_vehicle_mix")
plt.show()
share.round(3)

# %% [markdown]
# ## 3. Where are cameras busiest at their peak?
# `peak_to_mean` = busiest hour ÷ average hour for that camera: high means a sharp rush-hour jam.

# %%
cols = ["camera_id", "name_en", "mean_vehicles", "peak_hour", "peak_to_mean", "share_two_wheeler", "usable_share"]
cams.sort_values("peak_to_mean", ascending=False)[cols].head(10).round(2)

# %% [markdown]
# ## 4. Day-to-day: is any day unusual?

# %%
day = topics.daytime(img).groupby("date")["pcu_index"].mean()
rain_day = img.groupby("date")["precipitation"].mean() * 24
pd.DataFrame({"traffic_index": day.round(3), "mean_rain_mm_per_day": rain_day.round(1),
              "weekday": pd.to_datetime(day.index).day_name()})

# %% [markdown]
# ## 5. Statistical check: is the weekday/weekend difference real?
# Paired per camera (same camera, weekday mean vs weekend mean, daytime).

# %%
wr = topics.weekend_ratio(img)
w = stats.wilcoxon(np.log(wr.dropna()))
print(f"median weekend/weekday ratio = {wr.median():.3f}; Wilcoxon p = {w.pvalue:.2g}; "
      f"{(wr < 1).mean():.0%} of cameras are quieter at weekends")
