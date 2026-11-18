"""Analysis code shared by the notebooks and the dashboard, so both always show the same numbers.

Topic 1 · Rain   — WHEN does Bangkok jam?   rain vs dry, matched within camera x hour x day type
Topic 2 · Places — WHERE does it jam?       daily-profile clusters + what is within 500 m
Topic 3 · Complaints — DOES ANYONE NOTICE?  camera congestion vs Traffy Fondue complaints
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from pipeline import config

RNG = np.random.default_rng(config.SEED)
VEHICLES = ["n_car", "n_two_wheeler", "n_heavy", "pcu"]
DAYTIME = (7, 18)  # hours [7, 18] inclusive: daylight frames, best detection quality


# ----------------------------------------------------------------------------------------------- loading
def load_images(usable_only: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(config.FEATURES)
    return df[df.usable] if usable_only else df


def daytime(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.hour.between(*DAYTIME) & (df.lighting.isin(["day", "dark_day"]))]


def camera_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Usable frames -> camera x date x hour means (the unit for the rain analysis)."""
    cols = VEHICLES + ["n_vehicles", "pcu_index", "sharpness", "brightness"]
    g = df.groupby(["camera_id", "date", "hour", "day_type"], as_index=False)
    out = g[cols].mean()
    out["n_frames"] = g.size()["size"]
    w = g[["precipitation", "rain_last3h", "rain_prev1h"]].first()
    return out.merge(w, on=["camera_id", "date", "hour", "day_type"])


# ----------------------------------------------------------------------------------------- topic 1: rain
def _bootstrap_mean(values: np.ndarray, n_boot: int) -> tuple[float, float]:
    boots = [RNG.choice(values, len(values)).mean() for _ in range(n_boot)]
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def wet_effect(img: pd.DataFrame, n_boot: int = 2000, min_frames: int = 3,
               measures=("n_car", "n_two_wheeler", "n_heavy", "pcu", "n_person", "sharpness")) -> pd.DataFrame:
    """Main rain analysis. Wet-road frames vs dry-road frames (CLIP, step 3b), matched inside
    camera x hour-of-day x day-type cells that have >= min_frames of each. Per camera: mean
    log-ratio over its cells; then mean over cameras with a bootstrap 95 % CI and a Wilcoxon test.
    Daytime only (the wet threshold was validated on daylight frames; detection is best there)."""
    d = daytime(img).dropna(subset=["is_wet"])
    rows = []
    for col in measures:
        g = d.groupby(["camera_id", "hour", "day_type", "is_wet"])[col].agg(["mean", "size"]).unstack("is_wet")
        g = g[(g[("size", True)] >= min_frames) & (g[("size", False)] >= min_frames)]
        wet, dry = g[("mean", True)], g[("mean", False)]
        keep = dry > (0.2 if col != "sharpness" else 0)
        lr = np.log(wet[keep].clip(lower=0.05) / dry[keep].clip(lower=0.05))
        per_cam = lr.groupby("camera_id").mean()
        lo, hi = _bootstrap_mean(per_cam.values, n_boot)
        rows.append({"measure": col, "cells": int(keep.sum()), "cameras": len(per_cam),
                     "wet_frames": int(g.loc[keep, ("size", True)].sum()),
                     "change_pct": 100 * (np.exp(per_cam.mean()) - 1),
                     "ci_low": 100 * (np.exp(lo) - 1), "ci_high": 100 * (np.exp(hi) - 1),
                     "p_wilcoxon": stats.wilcoxon(per_cam.values).pvalue})
    return pd.DataFrame(rows)


def wet_onsets(img: pd.DataFrame, dry_before: int = 6, wet_after: int = 2) -> pd.DataFrame:
    """Frames where a camera turns wet: wet now and in the next `wet_after`-1 frames, dry in the
    previous `dry_before` frames (~1 hour at one frame per 10 min)."""
    d = img.sort_values(["camera_id", "timestamp"]).copy()
    d["k"] = d.groupby("camera_id").cumcount()
    w = d["is_wet"].fillna(False).astype(int)
    g = w.groupby(d["camera_id"])
    prev_dry = g.transform(lambda s: s.shift(1).rolling(dry_before).max()) == 0
    next_wet = g.transform(lambda s: s[::-1].rolling(wet_after).min()[::-1]) == 1
    return d.loc[prev_dry & next_wet, ["camera_id", "k", "timestamp"]]


def wet_event_study(img: pd.DataFrame, lags=range(-6, 12), n_boot: int = 500,
                    measures=("n_car", "n_two_wheeler"), bin_frames: int = 2) -> pd.DataFrame:
    """Counts around the moment a camera's road turns wet, each frame divided by the camera's dry-frame
    norm for that hour and day type (1.0 = normal). Lags are frames (~10 min each), pooled into bins of
    `bin_frames` frames (default 20 minutes) so single noisy steps don't drive the picture."""
    d = img.sort_values(["camera_id", "timestamp"]).copy()
    d["k"] = d.groupby("camera_id").cumcount()
    dry = d[d.is_wet == False]  # noqa: E712 - explicit: NaN is not dry
    norm = dry.groupby(["camera_id", "hour", "day_type"])[list(measures)].mean().add_suffix("_norm")
    d = d.join(norm, on=["camera_id", "hour", "day_type"])
    ev = wet_onsets(img)
    ev = ev[ev.timestamp.dt.hour.between(*DAYTIME)]
    frames = []
    for lag in lags:
        m = ev.assign(k=ev.k + lag).merge(d, on=["camera_id", "k"], suffixes=("_ev", ""))
        m["bin"] = (lag // bin_frames) * bin_frames
        frames.append(m)
    allm = pd.concat(frames, ignore_index=True)
    out = []
    for b, m in allm.groupby("bin"):
        for c in measures:
            rel = (m[c] / m[f"{c}_norm"].where(m[f"{c}_norm"] > 0.3)).replace([np.inf, -np.inf], np.nan).dropna()
            if len(rel) < 10:
                continue
            lo, hi = _bootstrap_mean(rel.values, n_boot)
            mid = (b + bin_frames / 2) * 10   # bin centre in minutes
            out.append({"lag_frames": b, "lag_min": mid, "measure": c, "n": len(rel),
                        "mean_rel": rel.mean(), "ci_low": lo, "ci_high": hi})
    res = pd.DataFrame(out)
    res.attrs["n_events"] = len(ev)
    return res


def rain_label(ch: pd.DataFrame, wet: float = 0.5, dry: float = 0.1) -> pd.Series:
    """'rain' if >= wet mm in the hour, 'dry' if < dry mm in the hour AND the 2 hours before, else None."""
    lab = pd.Series(pd.NA, index=ch.index, dtype="object")
    lab[ch.precipitation >= wet] = "rain"
    lab[(ch.precipitation < dry) & (ch.rain_last3h < dry)] = "dry"
    return lab


def rain_effect(ch: pd.DataFrame, n_boot: int = 2000, wet: float = 0.5) -> pd.DataFrame:
    """Matched comparison: for every camera x hour-of-day x day-type cell that has BOTH rainy and dry
    hours, take log(rain mean / dry mean). Then average over cells and bootstrap over cameras.

    Matching on camera and hour removes the two biggest confounders: different cameras see different
    road areas, and it rains mostly in the afternoon/evening when traffic is different anyway.
    """
    ch = ch.copy()
    ch["wx"] = rain_label(ch, wet=wet)
    ch = ch.dropna(subset=["wx"])
    rows = []
    for col in VEHICLES + ["sharpness"]:
        cell = ch.groupby(["camera_id", "hour", "day_type", "wx"])[col].mean().unstack("wx").dropna()
        cell = cell[(cell["dry"] > 0.2) & (cell["rain"] > 0)] if col != "sharpness" else cell
        cell["lr"] = np.log(cell["rain"].clip(lower=0.05) / cell["dry"].clip(lower=0.05))
        per_cam = cell.groupby("camera_id")["lr"].mean()
        boots = [RNG.choice(per_cam.values, len(per_cam)).mean() for _ in range(n_boot)]
        est = per_cam.mean()
        rows.append({"measure": col, "cells": len(cell), "cameras": len(per_cam),
                     "change_pct": 100 * (np.exp(est) - 1),
                     "ci_low": 100 * (np.exp(np.percentile(boots, 2.5)) - 1),
                     "ci_high": 100 * (np.exp(np.percentile(boots, 97.5)) - 1),
                     "p_wilcoxon": stats.wilcoxon(per_cam.values).pvalue if len(per_cam) > 5 else np.nan})
    return pd.DataFrame(rows)


def rain_events(ch_city: pd.DataFrame, min_mm: float = 1.0, dry_before: int = 2) -> pd.DataFrame:
    """Hours when rain starts in a camera's grid cell: >= min_mm after `dry_before` dry hours."""
    w = pd.read_parquet(config.WEATHER).sort_values(["camera_id", "hour"])
    g = w.groupby("camera_id")["precipitation"]
    prev_dry = g.transform(lambda s: s.shift(1).rolling(dry_before).max()) < 0.1
    starts = w[(w.precipitation >= min_mm) & prev_dry][["camera_id", "hour", "precipitation"]]
    return starts.rename(columns={"hour": "event_hour", "precipitation": "event_mm"})


def rain_event_study(img: pd.DataFrame, lags=range(-2, 5), min_mm: float = 1.0) -> pd.DataFrame:
    """Average pcu_index (and per-type counts relative to the camera-hour norm) around rain starts.

    The norm is the camera's mean for that hour of day and day type over dry hours, so a value of
    1.0 means 'normal for this camera at this time'.
    """
    ch = camera_hour(img)
    ch["hour_ts"] = pd.to_datetime(ch["date"]) + pd.to_timedelta(ch["hour"], unit="h")
    ch["wx"] = rain_label(ch)
    norm_cols = ["pcu", "n_car", "n_two_wheeler", "n_heavy"]
    norm = ch[ch.wx == "dry"].groupby(["camera_id", "hour", "day_type"])[norm_cols].mean().add_suffix("_norm")
    ch = ch.join(norm, on=["camera_id", "hour", "day_type"])
    for c in norm_cols:
        ch[f"{c}_rel"] = ch[c] / ch[f"{c}_norm"].where(ch[f"{c}_norm"] > 0.2)
    ev = rain_events(ch, min_mm=min_mm)
    out = []
    for lag in lags:
        e = ev.assign(hour_ts=ev.event_hour + pd.Timedelta(hours=lag))
        m = e.merge(ch, on=["camera_id", "hour_ts"])
        for c in norm_cols:
            vals = m[f"{c}_rel"].replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) < 5:
                continue
            boots = [RNG.choice(vals.values, len(vals)).mean() for _ in range(500)]
            out.append({"lag_h": lag, "measure": c, "n": len(vals), "mean_rel": vals.mean(),
                        "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------- topic 2: places
POI_COLS = ["rail_station", "bus_stop", "school", "university", "hospital", "mall", "market", "temple",
            "fuel", "office", "pier"]


def hourly_profiles(img: pd.DataFrame, day_type: str = "weekday") -> pd.DataFrame:
    """camera x hour (06..20) mean pcu, each row divided by its own mean -> shape, not size."""
    d = img[(img.day_type == day_type) & img.hour.between(6, 20)]
    p = d.groupby(["camera_id", "hour"])["pcu"].mean().unstack()
    p = p.interpolate(axis=1, limit_direction="both")
    return p.div(p.mean(axis=1), axis=0)


def cluster_profiles(prof: pd.DataFrame, k_range=range(2, 7)):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = prof.values
    scores = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=config.SEED).fit_predict(X)) for k in k_range}
    best = max(scores, key=scores.get)
    km = KMeans(best, n_init=20, random_state=config.SEED).fit(X)
    labels = pd.Series(km.labels_, index=prof.index, name="cluster")
    # name clusters by when they peak
    centers = pd.DataFrame(km.cluster_centers_, columns=prof.columns)
    order = centers.idxmax(axis=1).sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    labels = labels.map(remap)
    centers = centers.loc[order].reset_index(drop=True)
    return labels, centers, scores


def weekend_ratio(img: pd.DataFrame) -> pd.Series:
    d = daytime(img)
    m = d.groupby(["camera_id", "day_type"])["pcu"].mean().unstack()
    return (m["weekend"] / m["weekday"]).rename("weekend_ratio")


def morning_peak_share(img: pd.DataFrame) -> pd.Series:
    """Weekday 07-08h mean pcu over the 07-18h mean: how sharp the school/office morning peak is."""
    d = daytime(img[img.day_type == "weekday"])
    m = d.groupby(["camera_id", "hour"])["pcu"].mean().unstack()
    return (m[[7, 8]].mean(axis=1) / m.mean(axis=1)).rename("morning_peak")


def place_tests(summary: pd.DataFrame, outcome: str, near_col: str, min_n: int = 1) -> dict:
    """Mann-Whitney: cameras with >= min_n of a place type within 500 m vs those with none."""
    near = summary[summary[near_col] >= min_n][outcome].dropna()
    far = summary[summary[near_col] < min_n][outcome].dropna()
    if len(near) < 4 or len(far) < 4:
        return {"place": near_col, "outcome": outcome, "n_near": len(near), "n_far": len(far)}
    t = stats.mannwhitneyu(near, far)
    return {"place": near_col, "outcome": outcome, "n_near": len(near), "n_far": len(far),
            "median_near": near.median(), "median_far": far.median(), "p": t.pvalue}


def holm(p: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values (we test many place x outcome pairs)."""
    order = p.sort_values()
    m = len(order)
    adj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(order.values)])
    return pd.Series(np.minimum(adj, 1), index=order.index).reindex(p.index)


# ----------------------------------------------------------------------------------- topic 3: complaints
def spearman_table(df: pd.DataFrame, xs: list[str], ys: list[str]) -> pd.DataFrame:
    rows = []
    for x in xs:
        for y in ys:
            s = df[[x, y]].dropna()
            r = stats.spearmanr(s[x], s[y])
            rows.append({"x": x, "y": y, "n": len(s), "rho": r.statistic, "p": r.pvalue})
    return pd.DataFrame(rows)


def complaints_hourly_city() -> pd.DataFrame:
    """City-wide complaints per hour joined with mean rain over the camera cells."""
    c = pd.read_parquet(config.COMPLAINTS)
    c["hour"] = c.timestamp.dt.floor("h")
    per_h = c.groupby("hour").agg(all=("ticket_id", "size"), flood=("is_flood", "sum"),
                                  traffic=("is_traffic", "sum"), violation=("is_violation", "sum"))
    w = pd.read_parquet(config.WEATHER).groupby("hour")["precipitation"].mean().rename("rain_mm")
    idx = pd.date_range(w.index.min(), w.index.max(), freq="h")
    return per_h.reindex(idx, fill_value=0).join(w).rename_axis("hour").reset_index()


def lagged_corr(df: pd.DataFrame, x: str, y: str, max_lag: int = 12) -> pd.DataFrame:
    """Spearman correlation of y(t + lag) with x(t)."""
    return pd.DataFrame([{"lag_h": L, "rho": stats.spearmanr(df[x], df[y].shift(-L), nan_policy="omit").statistic}
                         for L in range(0, max_lag + 1)])
