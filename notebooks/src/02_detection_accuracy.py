# %% [markdown]
# # 02 · How accurate are our vehicle counts?
#
# **Question:** YOLO11 was trained on everyday photos, not 352×288 Bangkok CCTV. How close are its counts
# to a human count, and where does it fail?
#
# Ground truth: 40 images drawn at random (24 day, 8 twilight, 8 night; 33 cameras), counted by eye
# (`data/labels/`). One image turned out to be a corrupted frame and is dropped, leaving 39.

# %%
import sys; sys.path.insert(0, "..")
import pandas as pd, numpy as np, matplotlib.pyplot as plt, cv2
from scipy import stats
from pipeline import config, detect
from analysis import style
style.use()

sample = pd.read_csv(config.LABELS / "label_sample.csv")
manual = pd.read_csv(config.LABELS / "manual_counts.csv")
lab = sample.merge(manual, on="label_idx").dropna(subset=["car"])
boxes = pd.read_parquet(config.BOXES)
pred = detect.counts_per_image(boxes[boxes.image_id.isin(lab.image_id)], lab.image_id)
ev = lab.merge(pred, on="image_id")
ev["human_total"] = ev.car + ev.two_wheeler + ev.heavy
print(len(ev), "labelled images")

# %% [markdown]
# ## 1. Model vs human, per vehicle type

# %%
def score(df, h, m):
    err = df[m] - df[h]
    rho = stats.spearmanr(df[h], df[m]).statistic
    return pd.Series({"human mean": df[h].mean(), "model mean": df[m].mean(), "bias (model−human)": err.mean(),
                      "MAE": err.abs().mean(), "Spearman ρ": rho})

pairs = {"Cars": ("car", "n_car"), "Motorbikes": ("two_wheeler", "n_two_wheeler"),
         "Buses & trucks": ("heavy", "n_heavy"), "All vehicles": ("human_total", "n_vehicles")}
table = pd.DataFrame({k: score(ev, *v) for k, v in pairs.items()}).T.round(2)
table

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, (name, (h, m)), col in zip(axes, list(pairs.items())[:2] + [("All vehicles", pairs["All vehicles"])],
                                   [style.VEHICLE["car"], style.VEHICLE["two_wheeler"], style.INK_2]):
    for light, mk in [("day", "o"), ("twilight", "s"), ("night", "^")]:
        s = ev[ev.lighting == light]
        ax.scatter(s[h], s[m], s=28, marker=mk, color=col, edgecolor=style.SURFACE, linewidth=1, label=light)
    lim = max(ev[h].max(), ev[m].max()) + 2
    ax.plot([0, lim], [0, lim], color=style.INK_3, lw=1, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("human count"); ax.set_ylabel("model count")
    ax.set_title(f"{name}: ρ = {stats.spearmanr(ev[h], ev[m]).statistic:.2f}", fontsize=10)
axes[0].legend(loc="upper left")
fig.suptitle("Model counts track human counts, but miss many far-away vehicles", x=0.01, y=1.06, ha="left",
             fontweight="bold", fontsize=12)
style.save(fig, "02_model_vs_human")
plt.show()

# %% [markdown]
# ## 2. Accuracy by lighting

# %%
by_light = ev.groupby("lighting").apply(lambda g: pd.Series({
    "images": len(g), "recall of all vehicles (model/human)": g.n_vehicles.sum() / g.human_total.sum(),
    "MAE all vehicles": (g.n_vehicles - g.human_total).abs().mean(),
    "Spearman ρ": stats.spearmanr(g.human_total, g.n_vehicles).statistic}), include_groups=False).round(2)
by_light

# %% [markdown]
# ## 3. Two calibration choices, and how sensitive the result is to them
#
# **Pickups are not trucks.** COCO (the model's training set) has no "pickup" class, so YOLO labels Thailand's
# many pickups and vans as *truck*: with the raw labels the model finds ~3× more heavy vehicles than a human.
# Real lorries are big, so a *truck* box smaller than 2 % of the frame is counted as a car (`TRUCK_MIN_AREA`).
#
# **Confidence threshold.** The usual 0.25 drops many small, blurry vehicles; 0.20 tracks the hand counts better.
# With only 39 images we check that results are stable around these values rather than picking the single best fit.

# %%
rows = []
saved = (config.YOLO_CONF, dict(config.CLASS_CONF), config.TRUCK_MIN_AREA)
for vconf in [0.15, 0.2, 0.25, 0.3]:
    for truck_min in [0.0, 0.01, 0.02, 0.04]:
        config.YOLO_CONF, config.TRUCK_MIN_AREA = vconf, truck_min
        p = detect.counts_per_image(boxes[boxes.image_id.isin(lab.image_id)], lab.image_id)
        e = lab.merge(p, on="image_id")
        rows.append({"vehicle conf": vconf, "truck→car below area": truck_min,
                     "cars: model/human": e.n_car.sum() / e.car.sum(), "cars ρ": stats.spearmanr(e.car, e.n_car).statistic,
                     "heavy: model/human": e.n_heavy.sum() / e.heavy.sum(),
                     "all ρ": stats.spearmanr(e.car + e.two_wheeler + e.heavy, e.n_vehicles).statistic})
config.YOLO_CONF, config.CLASS_CONF, config.TRUCK_MIN_AREA = saved
sens = pd.DataFrame(rows)
sens.round(2)

# %% [markdown]
# Reading the table: without the pickup rule (`0.0`) heavy vehicles are over-counted ~3×; at 0.02 the heavy count
# matches the human count and car rank agreement improves. Rank agreement for all vehicles moves by only a few
# hundredths across thresholds, so the findings do not hinge on these choices.

# %% [markdown]
# ## 4. What the model sees

# %%
show = ev.sort_values("human_total").iloc[[5, 20, 33]]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
colour = {"car": style.VEHICLE["car"], "motorcycle": style.VEHICLE["two_wheeler"], "bicycle": style.VEHICLE["two_wheeler"],
          "person": style.VEHICLE["two_wheeler"], "bus": style.VEHICLE["heavy"], "truck": style.VEHICLE["heavy"]}
for ax, (_, r) in zip(axes, show.iterrows()):
    img = cv2.imdecode(np.fromfile(str(config.RAW / r.path), np.uint8), 1)[..., ::-1].copy()
    bx = boxes[(boxes.image_id == r.image_id) & (boxes.conf >= boxes.cls.map(config.CLASS_CONF).fillna(config.YOLO_CONF))]
    ax.imshow(img)
    for _, b in bx.iterrows():
        ax.add_patch(plt.Rectangle((b.x1, b.y1), b.x2 - b.x1, b.y2 - b.y1, fill=False, lw=1.2, ec=colour[b.cls]))
    ax.set_title(f"{r.lighting}: model {int(r.n_vehicles)} · human {int(r.human_total)}", fontsize=10)
    ax.axis("off")
style.save(fig, "02_boxes_examples")
plt.show()

# %% [markdown]
# ## Takeaways
# * The model **ranks** busy vs quiet frames well (high Spearman ρ), which is what our analyses use: every
#   comparison is made **within a camera** (relative index `pcu_index`, z-score `pcu_z`), never raw counts
#   across cameras.
# * It **under-counts** in absolute terms, mostly small far-away vehicles and motorbikes; riders recovered as
#   `person` boxes close part of that gap. Absolute "vehicles per frame" numbers are therefore lower bounds.
# * Night and twilight are weaker (glare, motion blur); results are reported for daytime unless stated.
# * Labels are one annotator's eye counts on tiny images — teammates should add ~30 images each
#   (see `data/labels/README.md`) to get a second opinion and a bigger sample.
