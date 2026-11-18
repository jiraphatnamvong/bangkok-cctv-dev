# %% [markdown]
# # 04 · Topic 1 — Rain: when does Bangkok's traffic change?
#
# **Question:** when it rains, how much does traffic change, and does the mix change (do motorbikes
# disappear while cars stay)? How fast does it come back?
#
# **Two rain signals**
# 1. **Open-Meteo** hourly precipitation for the camera's ~9 km grid cell (scraped source).
# 2. **Wet road seen in the photo** — CLIP zero-shot score per frame (`pipeline/wetness.py`), local to the
#    junction and to the 10-minute frame.
#
# Section 1 shows why signal 2 is the main one: the reanalysis smears storms into all-day drizzle.
#
# **Method:** matched comparison. Inside each camera × hour-of-day × weekday/weekend cell that has at least
# 3 wet and 3 dry frames, compare the mean counts (log-ratio). Average per camera, then over cameras; 95 %
# bootstrap interval over cameras; Wilcoxon signed-rank test. Matching removes camera view, time of day and
# weekday/weekend from the comparison. Daytime 07–18 h only.

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score
from pipeline import config
from analysis import style, topics
style.use()
img = topics.load_images()
day = topics.daytime(img)
print(f"daytime usable frames: {len(day):,}; wet-road frames: {day.is_wet.mean():.1%}")

# %% [markdown]
# ## 1. The two rain signals

# %%
w = pd.read_parquet(config.WEATHER)
w = w[(w.hour >= "2026-08-25") & (w.hour < "2026-09-01")]
city = w.groupby("hour")["precipitation"].mean()
print(f"Open-Meteo: hours with >= 0.5 mm (city mean): {(city >= 0.5).mean():.0%} of all hours; "
      f"max {city.max():.1f} mm/h")
wet_h = img.groupby("hour_ts")["is_wet"].mean()

fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
axes[0].bar(city.index, city.values, width=1 / 24, color=style.SERIES[0])
axes[0].set_ylabel("mm / h"); axes[0].set_title("Open-Meteo rain (mean of camera cells): drizzle almost every afternoon")
axes[1].bar(wet_h.index, wet_h.values, width=1 / 24, color=style.SERIES[1])
axes[1].set_ylabel("share of frames"); axes[1].set_title("Wet roads seen by the cameras: a few sharp storms")
axes[1].set_ylim(0, 1)
style.save(fig, "04_rain_signals")
plt.show()
r = stats.spearmanr(*img.groupby("hour_ts").agg(w=("is_wet", "mean"), p=("precipitation", "mean")).dropna().values.T)
print(f"hourly agreement of the two signals: Spearman ρ = {r.statistic:.2f} (p = {r.pvalue:.1g})")

# %% [markdown]
# ### How good is the wet-road flag? (blind check)
# 36 frames sampled across the score range, shuffled, and labelled wet/dry by eye without seeing the score
# (`data/labels/wet_manual.csv`).

# %%
s = (pd.read_csv(config.LABELS / "wet_sample.csv").merge(pd.read_csv(config.LABELS / "wet_manual.csv"), on="wet_idx")
     .merge(img[["image_id", "p_wet", "is_wet"]], on="image_id"))
print(f"AUC = {roc_auc_score(s.wet, s.p_wet):.2f}; with the thresholds: accuracy {(s.is_wet == s.wet).mean():.0%}, "
      f"precision {s.wet[s.is_wet].mean():.0%}, recall {s.is_wet[s.wet == 1].mean():.0%}")
pd.crosstab(s.wet.map({0: "human: dry", 1: "human: wet"}), s.is_wet.map({False: "model: dry", True: "model: wet"}))

# %% [markdown]
# The flag is conservative (few false alarms, misses some light damp roads), which is what we want: frames
# called wet really are wet. Thresholds were set on this same small sample, so the AUC (threshold-free) is the
# fairer summary.

# %% [markdown]
# ## 2. Matched effect of a wet road

# %%
eff = topics.wet_effect(img)
eff.round(3)

# %%
lab = {"n_car": "Cars", "n_two_wheeler": "Motorbikes", "n_heavy": "Buses & trucks", "pcu": "All traffic (PCU)"}
col = {"n_car": style.VEHICLE["car"], "n_two_wheeler": style.VEHICLE["two_wheeler"],
       "n_heavy": style.VEHICLE["heavy"], "pcu": style.INK_3}
e = eff.set_index("measure").loc[list(lab)]
fig, ax = plt.subplots(figsize=(7.5, 3.2))
y = np.arange(len(e))[::-1]
ax.barh(y, e.change_pct, color=[col[m] for m in e.index], height=0.55)
ax.errorbar(e.change_pct, y, xerr=[e.change_pct - e.ci_low, e.ci_high - e.change_pct], fmt="none",
            ecolor=style.INK, capsize=3, lw=1)
ax.axvline(0, color=style.INK_3, lw=1)
ax.set_yticks(y, [lab[m] for m in e.index])
for yy, v, lo in zip(y, e.change_pct, e.ci_low):   # value sits left of the CI whisker, never on it
    ax.text(lo - 1.0, yy, f"{v:+.0f}%", va="center", ha="right", fontsize=10, fontweight="bold", color=style.INK)
ax.set_xlim(min(-55, e.ci_low.min() - 9), 3)
ax.set_xlabel("wet-road frames vs dry frames, same camera, hour & day type (95% CI)")
ax.set_title("On wet roads a third of motorbikes disappear; cars barely change")
style.save(fig, "04_rain_effect")
plt.show()

# %% [markdown]
# ### Is it the traffic or the camera?
# Rain can blur the lens and darken the image, which could hide vehicles from the model.
# * Image **sharpness** falls only ~4 % on wet frames.
# * **Cars** are large and robust to blur; they fall ~10 %. If the motorbike drop were a detection artefact,
#   cars would fall nearly as much. Motorbikes fall more than 3× as much.
# * The Open-Meteo signal (section 4) disagrees in sign, which we explain by its smearing, not by detection.
#
# So most of the motorbike drop is real behaviour: riders shelter under bridges and footbridges, switch to
# other transport, or wait the storm out.

# %% [markdown]
# ## 3. How fast does it come back? (wet-onset event study)
# Onset = the first wet frame after an hour of dry frames (and the next frame wet too). Each frame is divided by
# the camera's dry-frame normal for that hour and day type (1.0 = normal). 10-minute steps.

# %%
es = topics.wet_event_study(day)
print("rain onsets in daytime:", es.attrs["n_events"])
fig, ax = plt.subplots(figsize=(8.5, 3.4))
for m, key in [("n_car", "car"), ("n_two_wheeler", "two_wheeler")]:
    g = es[es.measure == m]
    ax.plot(g.lag_min, g.mean_rel, marker="o", ms=7, color=style.VEHICLE[key], label=style.VEHICLE_LABEL[key],
            markeredgecolor=style.SURFACE, markeredgewidth=1.5)
    ax.fill_between(g.lag_min, g.ci_low, g.ci_high, color=style.VEHICLE[key], alpha=0.15, lw=0)
ax.axhline(1, color=style.INK_3, lw=1, ls="--"); ax.axvspan(0, 20, color=style.GRID, lw=0, zorder=0)
ax.set_xlabel("minutes from the moment the road turns wet (20-minute bins; band = 95% CI)")
ax.set_ylabel("vs normal for camera & hour")
ax.legend(loc="lower right")
ax.set_title("Motorbikes drop as soon as the road is wet and drift back over about an hour")
style.save(fig, "04_rain_event_study")
plt.show()
es.pivot(index="lag_min", columns="measure", values="mean_rel").round(3).T

# %% [markdown]
# ## 4. Robustness: the same comparison with the scraped weather data
# Open-Meteo rain hour (≥ 0.5 mm) vs dry hour (< 0.1 mm now and in the two hours before), camera-hour level.

# %%
ch = topics.camera_hour(day)
om = topics.rain_effect(ch)
both = pd.concat({"wet road (photo)": eff.set_index("measure")[["change_pct", "ci_low", "ci_high"]],
                  "Open-Meteo hour": om.set_index("measure")[["change_pct", "ci_low", "ci_high"]]}, axis=1)
both.loc[["n_car", "n_two_wheeler", "n_heavy", "pcu"]].round(1)

# %% [markdown]
# With the grid-model rain, motorbikes show no clear change. The model marks ~25 % of hours as rainy (drizzle
# spread over hours and ~9 km), so its "rain hours" are mostly dry at the junction and the effect is diluted to
# nothing. A local, per-frame signal is needed to see what rain does to traffic — the photos are themselves the
# best rain gauge we have.

# %% [markdown]
# ## Takeaways (numbers used in the slides)

# %%
for m in ["n_car", "n_two_wheeler", "n_heavy", "pcu"]:
    r = eff.set_index("measure").loc[m]
    print(f"{lab[m]:>18}: {r.change_pct:+.1f}% [{r.ci_low:+.1f}, {r.ci_high:+.1f}], Wilcoxon p={r.p_wilcoxon:.2g}, "
          f"{int(r.cameras)} cameras, {int(r.wet_frames):,} wet frames")
eff.to_parquet(config.PROCESSED / "result_rain_effect.parquet", index=False)
es.to_parquet(config.PROCESSED / "result_rain_event_study.parquet", index=False)
