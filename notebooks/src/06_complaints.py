# %% [markdown]
# # 06 · Topic 3 — Complaints vs reality: does anyone notice?
#
# **Questions**
# 1. *Where:* do the cameras our counts show as most congested also get the most traffic complaints nearby?
# 2. *When:* do flooding complaints follow rain? Do traffic complaints follow the traffic rhythm?
# 3. *Response:* how long does the city take to close complaints near our cameras?
#
# **Data:** 46,246 Traffy Fondue complaints, 11 Aug – 14 Sep 2026 (whole city), with GPS, time, category
# and close time. Complaints within 500 m of a camera are linked to it.
#
# **Congestion measure across cameras.** Raw counts are not comparable between cameras (each sees a different
# stretch of road), so we use two scale-free measures: `mean_area` (share of the frame covered by vehicles — how
# full the visible road is) and `peak_to_mean` (how much the camera's busiest hour exceeds its average).

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy import stats
from pipeline import config
from analysis import style, topics
style.use()
summ = pd.read_parquet(config.PROCESSED / "camera_summary.parquet")
comp = pd.read_parquet(config.COMPLAINTS)
print(f"{len(comp):,} complaints; traffic-related {comp.is_traffic.mean():.0%}, violations {comp.is_violation.mean():.0%}, "
      f"flooding {comp.is_flood.mean():.1%}")
comp.main_type_en.value_counts().head(10)

# %% [markdown]
# ## 1. Where: congestion vs complaints

# %%
xs = ["mean_area", "peak_to_mean", "mean_vehicles"]
ys = ["complaints_traffic", "complaints_violation", "complaints_all"]
sp = topics.spearman_table(summ, xs, ys)
sp["holm_p"] = topics.holm(sp.p)
sp.round(3)

# %%
r = sp[(sp.x == "mean_area") & (sp.y == "complaints_traffic")].iloc[0]
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.scatter(summ.mean_area * 100, summ.complaints_traffic, s=36, color=style.SERIES[0], edgecolor=style.SURFACE, lw=1.5)
# label only the two most-complained and the two fullest cameras, each pushed into open space
top_c = summ.nlargest(2, "complaints_traffic")
top_a = summ.nlargest(2, "mean_area")
for k, (_, c) in enumerate(top_c.iterrows()):
    ax.annotate(style.camera_label(c.camera_id, c.name_en), (c.mean_area * 100, c.complaints_traffic), fontsize=8,
                color=style.INK_2, xytext=(12, -4 - 12 * k), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=style.INK_3, lw=0.8))
for k, (_, c) in enumerate(top_a.iterrows()):
    ax.annotate(style.camera_label(c.camera_id, c.name_en), (c.mean_area * 100, c.complaints_traffic), fontsize=8,
                color=style.INK_2, xytext=(-10, 28 + 14 * k), textcoords="offset points", ha="right",
                arrowprops=dict(arrowstyle="-", color=style.INK_3, lw=0.8))
ax.set_xlabel("how full the road is (% of frame covered by vehicles, daytime mean)")
ax.set_ylabel("traffic complaints within 500 m (5 weeks)")
ax.set_title(f"Busy roads ≠ complained-about roads (Spearman ρ = {r.rho:.2f}, p = {r.p:.2g})")
style.save(fig, "06_congestion_vs_complaints")
plt.show()

# %% [markdown]
# What *does* predict complaints near a camera? If complaints follow people and shops rather than traffic,
# the number of places around the camera should correlate better than congestion does.

# %%
place_cols = ["n_bus_stop", "n_mall", "n_market", "n_office", "n_school", "n_rail_station", "n_temple"]
sp2 = topics.spearman_table(summ, place_cols, ["complaints_traffic", "complaints_all"])
sp2["holm_p"] = topics.holm(sp2.p)
sp2.sort_values("rho", ascending=False).round(3)

# %% [markdown]
# ## 2. When: do complaints follow rain and traffic?

# %%
ch = topics.complaints_hourly_city()
lc = topics.lagged_corr(ch, "rain_mm", "flood", max_lag=6)
print("hourly Spearman ρ, Open-Meteo rain(t) vs flooding complaints(t + lag):")
print(lc.round(3).set_index("lag_h").T.to_string())

# %% [markdown]
# Hour by hour the link is weak (ρ ≈ 0.15). Hourly correlations are also muddied by the daily cycle (storms come
# late in the day, when fewer people file anything), so we compare whole days instead.

# %%
daily = ch.set_index("hour").resample("D").agg({"rain_mm": "sum", "flood": "sum", "all": "sum", "traffic": "sum"})
r_d = stats.spearmanr(daily.rain_mm, daily.flood)
print(f"daily rain vs daily flooding complaints: ρ = {r_d.statistic:.2f}, p = {r_d.pvalue:.2g}, n = {len(daily)} days")
# Two panels on a shared date axis (never two y-scales on one chart)
fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True, gridspec_kw={"hspace": 0.35})
for a in axes:
    a.axvspan(pd.Timestamp("2026-08-25"), pd.Timestamp("2026-09-01"), color=style.GRID, lw=0, zorder=0)
axes[0].bar(daily.index, daily.rain_mm, color=style.SERIES[0], width=0.8, zorder=2)
axes[0].set_ylabel("mm / day"); axes[0].set_title("Rain (mean of the camera grid cells)", fontsize=10)
axes[1].bar(daily.index, daily.flood, color=style.SERIES[1], width=0.8, zorder=2)
axes[1].set_ylabel("complaints / day"); axes[1].set_title("Flooding complaints, whole city", fontsize=10)
axes[1].text(pd.Timestamp("2026-08-28 12:00"), axes[1].get_ylim()[1] * 0.85, "photo week", ha="center",
             fontsize=9, color=style.INK_2)
axes[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d %b"))
fig.suptitle(f"Flooding complaints only loosely follow rain (daily ρ = {r_d.statistic:.2f}, p = {r_d.pvalue:.2f})",
             x=0.01, y=1.02, ha="left", fontweight="bold")
style.save(fig, "06_flood_daily")
plt.show()

# %% [markdown]
# Check with the camera-observed wet roads (photo week only): flooding complaints in the 3 hours after an hour in
# which > 30 % of cameras show a wet road, vs after other hours.

# %%
wet_h = topics.load_images().groupby("hour_ts")["is_wet"].mean()
cf = ch.set_index("hour").loc["2026-08-25":"2026-08-31 23:00"].copy()
cf["flood_next3h"] = cf["flood"][::-1].rolling(3, min_periods=1).sum()[::-1]
cf["wet_share"] = wet_h.reindex(cf.index)
cf = cf.dropna(subset=["wet_share"])
cmp_ = cf.groupby(cf.wet_share > 0.3)["flood_next3h"].agg(["count", "mean"]).rename_axis("storm hour (>30% wet)")
print(cmp_.round(2))
mw_f = stats.mannwhitneyu(cf.loc[cf.wet_share > 0.3, "flood_next3h"], cf.loc[cf.wet_share <= 0.3, "flood_next3h"])
print(f"difference: {cmp_['mean'].diff().iloc[-1]:+.1f} flooding complaints city-wide in the next 3 h "
      f"(Mann-Whitney p = {mw_f.pvalue:.2f})")

# %% [markdown]
# Traffic complaints by hour vs traffic by hour (camera week, weekdays)

# %%
img = topics.load_images()
traffic_h = img[img.day_type == "weekday"].groupby("hour")["pcu_index"].mean()
cw = comp[(comp.timestamp >= "2026-08-25") & (comp.timestamp < "2026-09-01") & (comp.timestamp.dt.day_of_week < 5)]
ct = cw[cw.is_traffic].groupby(cw.timestamp.dt.hour).size()
both = pd.DataFrame({"traffic_index": traffic_h, "traffic_complaints": ct}).dropna()
r_h = stats.spearmanr(both.traffic_index, both.traffic_complaints)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(both.index, both.traffic_index, color=style.SERIES[0], marker="o", ms=5, markeredgecolor=style.SURFACE)
ax[0].set_title("Traffic seen by the cameras (1 = normal)", fontsize=10)
ax[1].bar(both.index, both.traffic_complaints, color=style.SERIES[1], edgecolor=style.SURFACE, linewidth=2)
ax[1].set_title("Traffic complaints filed on Traffy Fondue", fontsize=10)
for a in ax:
    a.set_xlabel("hour (weekdays, 25–31 Aug)"); a.set_xticks(range(6, 22, 2))
fig.suptitle(f"People complain while they are stuck: complaints peak in the rush hours (ρ = {r_h.statistic:.2f}, "
             f"p = {r_h.pvalue:.2g})", x=0.01, ha="left", fontweight="bold", y=1.03)
style.save(fig, "06_complaint_hours")
plt.show()

# %% [markdown]
# ## 3. Response: how fast are complaints near cameras closed?

# %%
from scraping.osm import haversine_m
d = haversine_m(summ.latitude.values[:, None], summ.longitude.values[:, None], comp.lat.values[None, :], comp.lon.values[None, :])
comp["near_camera"] = (d <= config.COMPLAINT_RADIUS_M).any(axis=0)
fin = comp.dropna(subset=["hours_to_finish"])
res = fin.groupby(["is_traffic", "near_camera"])["hours_to_finish"].agg(["count", "median"]).round(1)
print(f"share of complaints closed (finished) so far: {comp.hours_to_finish.notna().mean():.0%}")
res

# %%
mw = stats.mannwhitneyu(fin[fin.is_traffic & fin.near_camera].hours_to_finish, fin[fin.is_traffic & ~fin.near_camera].hours_to_finish)
print(f"traffic complaints near vs away from cameras: Mann-Whitney p = {mw.pvalue:.2g}")

# %% [markdown]
# That overall gap is partly a **mix effect**: complaints near cameras are more often about footpaths, which are
# slow everywhere. So compare like with like — the same complaint type, near vs away from a camera.

# %%
rows = []
ft = fin[fin.is_traffic]
for t in ["footpath", "traffic violation", "road"]:
    a, b = ft[(ft.main_type_en == t) & ft.near_camera].hours_to_finish, ft[(ft.main_type_en == t) & ~ft.near_camera].hours_to_finish
    rows.append({"type": t, "n near": len(a), "n away": len(b), "median h near": a.median(), "median h away": b.median(),
                 "p (Mann-Whitney)": stats.mannwhitneyu(a, b).pvalue})
by_type = pd.DataFrame(rows)
by_type["holm p"] = topics.holm(by_type["p (Mann-Whitney)"])
print("share of traffic complaints by type:\n", ft.groupby("near_camera").main_type_en.value_counts(normalize=True).unstack(0).round(2).to_string())
by_type.round(3)

# %% [markdown]
# Within type, **footpath complaints near our cameras take about twice as long to close** (≈ 15 days vs ≈ 7);
# road-surface and traffic-violation complaints show no clear difference. The cameras sit on big arterial roads, where
# footpaths are crowded with vendors and parked motorbikes — plausibly harder to clear than a pothole. We can
# measure the delay; the reason is a hypothesis.

# %% [markdown]
# ## Takeaways
# * **When — yes, people notice:** traffic complaints are filed in the same rush hours the cameras show.
# * **Where — no:** the camera sites that are most congested do not get more complaints; complaints cluster
#   where there are people — malls, rail stations, markets.
# * **Rain:** flooding complaints only loosely follow rain.
# * **Response:** footpath complaints on the arterial roads near cameras stay open about twice as long.

# %%
summary = pd.DataFrame([
    {"finding": "complaint hour vs traffic hour", "rho": r_h.statistic, "p": r_h.pvalue},
    {"finding": "congestion (road fill) vs traffic complaints, by camera", "rho": r.rho, "p": r.p},
    {"finding": "malls within 500 m vs traffic complaints", "rho": sp2.set_index(["x", "y"]).loc[("n_mall", "complaints_traffic"), "rho"],
     "p": sp2.set_index(["x", "y"]).loc[("n_mall", "complaints_traffic"), "p"]},
    {"finding": "daily rain vs flooding complaints", "rho": r_d.statistic, "p": r_d.pvalue},
])
summary.to_parquet(config.PROCESSED / "result_complaints.parquet", index=False)
summary.round(3)
