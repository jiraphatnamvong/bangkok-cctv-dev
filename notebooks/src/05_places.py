# %% [markdown]
# # 05 · Topic 2 — Places: where does Bangkok jam, and why there?
#
# **Question:** do cameras near schools, rail stations, malls or markets show different traffic patterns?
#
# **Data:** OpenStreetMap (Overpass API): 11 place types around the cameras, counted within 500 m of each
# camera, plus the class of the road the camera looks at.
#
# **Method:**
# 1. Describe each camera by the *shape* of its weekday day (hourly traffic ÷ its own mean) and group cameras
#    with k-means (k picked by silhouette score).
# 2. Test specific, pre-stated hypotheses with Mann-Whitney U (camera has the place within 500 m vs not),
#    correcting for the number of tests (Holm):
#    * schools / universities → sharper weekday morning peak
#    * malls / markets → busier weekends (higher weekend ÷ weekday ratio)
#    * rail stations → higher motorbike share (motorbike taxis at station exits)

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy import stats
from pipeline import config
from analysis import style, topics
style.use()
img = topics.load_images()
summ = pd.read_parquet(config.PROCESSED / "camera_summary.parquet")
pois = pd.read_parquet(config.POIS)
print(pois.poi_type.value_counts().to_string())

# %% [markdown]
# ## 1. What is around the cameras?

# %%
n_cols = [f"n_{p}" for p in topics.POI_COLS]
around = (summ[n_cols] > 0).mean().sort_values(ascending=False).rename("share of cameras with ≥1 within 500 m")
around.round(2).to_frame()

# %%
rc = summ.road_class.value_counts()
print(rc.to_string())
arterial = summ.road_class.isin(["motorway", "trunk", "primary"]).mean()
print(f"\n{arterial:.0%} of cameras watch a primary road or bigger (OSM road class within 40 m)")
summ.groupby("road_class")[["mean_vehicles", "share_two_wheeler", "peak_to_mean"]].median().round(2)

# %% [markdown]
# ## 2. Grouping cameras by the shape of their day

# %%
prof = topics.hourly_profiles(img, "weekday")
labels, centers, sil = topics.cluster_profiles(prof)
print("silhouette by k:", {k: round(v, 3) for k, v in sil.items()}, "-> k =", len(centers))
summ = summ.merge(labels.reset_index(), on="camera_id", how="left")
summ.cluster.value_counts().sort_index()

# %%
def cluster_name(row):
    pk = row.idxmax()
    if pk < 10:
        return f"Morning-rush roads (peak {pk}:00)"
    if row.max() >= 1.5:
        return f"Evening-rush roads (peak {pk}:00)"
    return "All-day busy roads (flat)"

names = {c: cluster_name(row) for c, row in centers.iterrows()}
fig, ax = plt.subplots(figsize=(9, 3.6))
for c, row in centers.iterrows():
    n = (labels == c).sum()
    ax.plot(row.index, row.values, color=style.SERIES[c], label=f"{names[c]} ({n} cameras)")
ax.axhline(1, color=style.INK_3, lw=1, ls="--")
ax.set_xlabel("hour (weekdays)"); ax.set_ylabel("traffic ÷ camera's daily mean")
ax.legend(loc="upper left", fontsize=8)
ax.set_title("Cameras fall into a few daily shapes")
style.save(fig, "05_cluster_profiles")
plt.show()

# %%
summ = summ.merge(topics.weekend_ratio(img).reset_index(), on="camera_id", how="left")
summ = summ.merge(topics.morning_peak_share(img).reset_index(), on="camera_id", how="left")
by_cluster = summ.groupby("cluster")[n_cols + ["weekend_ratio", "morning_peak", "share_two_wheeler"]].mean().T
by_cluster.round(2)

# %%
kw = []
for col in n_cols:
    groups = [g[col].values for _, g in summ.groupby("cluster")]
    kw.append({"place": col, "kruskal_p": stats.kruskal(*groups).pvalue})
kw = pd.DataFrame(kw)
kw["holm_p"] = topics.holm(kw.kruskal_p)
kw.sort_values("kruskal_p").round(4)

# %% [markdown]
# ## 3. The pre-stated hypotheses

# %%
summ["n_school_any"] = summ.n_school + summ.n_university
summ["n_shop_any"] = summ.n_mall + summ.n_market
tests = pd.DataFrame([
    topics.place_tests(summ, "morning_peak", "n_school_any"),
    topics.place_tests(summ, "weekend_ratio", "n_shop_any"),
    topics.place_tests(summ, "share_two_wheeler", "n_rail_station"),
    topics.place_tests(summ, "weekend_ratio", "n_office", min_n=int(summ.n_office.median())),
])
tests["holm_p"] = topics.holm(tests.p)
tests.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
spec = [("n_school_any", "morning_peak", "School/university\nwithin 500 m", "weekday 7–8 h ÷ daytime mean"),
        ("n_shop_any", "weekend_ratio", "Mall/market\nwithin 500 m", "weekend ÷ weekday traffic"),
        ("n_rail_station", "share_two_wheeler", "Rail station\nwithin 500 m", "motorbike share")]
for ax, (near, out, title, ylab) in zip(axes, spec):
    has = summ[near] > 0
    data = [summ.loc[~has, out].dropna(), summ.loc[has, out].dropna()]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, medianprops={"color": style.INK})
    for patch, c in zip(bp["boxes"], [style.GRID, style.SERIES[0]]):
        patch.set_facecolor(c); patch.set_edgecolor(style.INK_3)
    ax.set_xticks([1, 2], [f"no\n(n={len(data[0])})", f"yes\n(n={len(data[1])})"])
    p = tests[(tests.place == near) & (tests.outcome == out)].holm_p.iloc[0]
    ax.set_title(f"{title}\nHolm p = {p:.2g}", fontsize=10); ax.set_ylabel(ylab)
fig.suptitle("Testing what the places predict", x=0.01, y=1.12, ha="left", fontweight="bold")
style.save(fig, "05_place_tests")
plt.show()

# %% [markdown]
# ## 4. Correlation map: places vs traffic features (Spearman, n = 100)

# %%
outs = ["mean_vehicles", "peak_to_mean", "morning_peak", "weekend_ratio", "share_two_wheeler", "share_heavy"]
sp = topics.spearman_table(summ, n_cols, outs)
sp["holm_p"] = topics.holm(sp.p)
heat = sp.pivot(index="x", columns="y", values="rho").loc[n_cols, outs]
pretty_out = {"mean_vehicles": "vehicles\nper frame", "peak_to_mean": "peak ÷\nmean", "morning_peak": "morning\npeak",
              "weekend_ratio": "weekend ÷\nweekday", "share_two_wheeler": "motorbike\nshare", "share_heavy": "bus/truck\nshare"}
pretty_place = {c: c[2:].replace("_", " ") + "s" for c in n_cols}
fig, ax = plt.subplots(figsize=(8.5, 5.6))
im = ax.imshow(heat.values, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("div", list(style.DIVERGING)),
               vmin=-0.5, vmax=0.5, aspect="auto")
ax.set_xticks(range(len(outs)), [pretty_out[o] for o in outs], fontsize=9)
ax.set_yticks(range(len(n_cols)), [pretty_place[c] for c in n_cols])
ax.xaxis.tick_top()
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        sig = sp[(sp.x == heat.index[i]) & (sp.y == heat.columns[j])].holm_p.iloc[0] < 0.05
        ax.text(j, i, f"{heat.values[i, j]:.2f}{'*' if sig else ''}", ha="center", va="center", fontsize=8, color=style.INK)
ax.grid(False)
fig.colorbar(im, ax=ax, label="Spearman ρ", shrink=0.8)
ax.set_title("Places within 500 m vs traffic features (Spearman ρ; * = significant after Holm)", pad=38)
style.save(fig, "05_place_corr")
plt.show()
sp.sort_values("p").head(10).round(4)

# %%
summ["cluster_name"] = summ.cluster.map(names)
summ[["camera_id", "cluster", "cluster_name", "weekend_ratio", "morning_peak"]].to_parquet(
    config.PROCESSED / "camera_clusters.parquet", index=False)
print(summ.groupby("cluster_name")[["n_office", "n_mall", "n_school", "n_university", "morning_peak", "weekend_ratio"]].median().round(2))

# %% [markdown]
# ## Takeaways
# * Bangkok's cameras come in **three daily shapes**: a morning-rush group, a large all-day group, and a small
#   evening-rush group whose 17:00 peak is twice its daily mean.
# * The obvious stories mostly **fail** at 500 m: cameras near schools do not have sharper morning peaks, and
#   cameras near malls/markets are not busier at weekends (no pre-stated test survives the Holm correction).
#   62 % of cameras watch a primary road or bigger (OSM): through-traffic drowns out what is next to the road.
# * What places *do* predict is the **mix**: more markets and bus stops nearby → a higher motorbike share
#   (ρ ≈ 0.35, significant after correction) — short local trips and motorbike taxis.
# * Universities nearby go with fewer vehicles per frame (ρ = −0.34) — campus areas are side roads, not arterials.
