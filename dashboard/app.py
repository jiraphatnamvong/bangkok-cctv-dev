"""Bangkok CCTV dashboard — what makes Bangkok jam, and does anyone notice?

Run:  streamlit run dashboard/app.py
Reads the Parquet tables the pipeline writes (data/processed, data/interim, data/external).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import photos, style, topics  # noqa: E402
from pipeline import config, detect  # noqa: E402

st.set_page_config(page_title="Bangkok CCTV traffic", page_icon="🚦", layout="wide")

VEH = {"n_car": ("Cars", style.VEHICLE["car"]), "n_two_wheeler": ("Motorbikes", style.VEHICLE["two_wheeler"]),
       "n_heavy": ("Buses & trucks", style.VEHICLE["heavy"])}
PLOT = dict(template="plotly_white", font=dict(family="sans-serif", size=12, color=style.INK_2),
            margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(bgcolor="white"))


def fig_style(fig, title: str, height: int = 320):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14, color=style.INK)), height=height, **PLOT)
    fig.update_xaxes(showgrid=False, linecolor=style.GRID)
    fig.update_yaxes(gridcolor=style.GRID, zeroline=False)
    return fig


# ------------------------------------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading tables…")
def load():
    img_all = pd.read_parquet(config.FEATURES)
    summ = pd.read_parquet(config.PROCESSED / "camera_summary.parquet")
    clusters = config.PROCESSED / "camera_clusters.parquet"
    if clusters.exists():
        summ = summ.merge(pd.read_parquet(clusters), on="camera_id", how="left")
    comp = pd.read_parquet(config.COMPLAINTS)
    return img_all, summ, comp


@st.cache_data(show_spinner="Computing rain effect…")
def rain_results(_img, key):
    """Saved by notebook 04; recomputed here if the notebook has not been run."""
    e_path, s_path = config.PROCESSED / "result_rain_effect.parquet", config.PROCESSED / "result_rain_event_study.parquet"
    if e_path.exists() and s_path.exists():
        return pd.read_parquet(e_path), pd.read_parquet(s_path)
    return topics.wet_effect(_img, n_boot=1000), topics.wet_event_study(topics.daytime(_img))


@st.cache_data
def accuracy_table():
    from scipy import stats
    s = pd.read_csv(config.LABELS / "label_sample.csv").merge(pd.read_csv(config.LABELS / "manual_counts.csv"), on="label_idx")
    s = s.dropna(subset=["car"])
    boxes = pd.read_parquet(config.BOXES, filters=[("image_id", "in", s.image_id.tolist())])
    e = s.merge(detect.counts_per_image(boxes, s.image_id), on="image_id")
    e["human_total"] = e.car + e.two_wheeler + e.heavy
    rows = []
    for name, h, m in [("Cars", "car", "n_car"), ("Motorbikes", "two_wheeler", "n_two_wheeler"),
                       ("Buses & trucks", "heavy", "n_heavy"), ("All vehicles", "human_total", "n_vehicles")]:
        rows.append({"Type": name, "Human mean": e[h].mean(), "Model mean": e[m].mean(),
                     "Mean abs. error": (e[m] - e[h]).abs().mean(), "Rank agreement (Spearman ρ)": stats.spearmanr(e[h], e[m]).statistic})
    return pd.DataFrame(rows).round(2), len(e)


img_all, summ, comp = load()
img_usable = img_all[img_all.usable]

# --------------------------------------------------------------------------------------------- header
st.title("What makes Bangkok jam — and does anyone notice?")
st.caption("100 BMA traffic cameras · 25–31 Aug 2026 · 61,319 photos turned into vehicle counts with YOLO11, "
           "joined with Open-Meteo rain, OpenStreetMap places and Traffy Fondue complaints.")

# filters: one row above everything they control
f1, f2, f3, f4 = st.columns([2, 2, 1.3, 1.3])
dates = sorted(img_usable.date.unique())
d_from, d_to = f1.select_slider("Dates", options=dates, value=(dates[0], dates[-1]),
                                format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b"))
h_from, h_to = f2.slider("Hours", 6, 21, (6, 21))
daytype = f3.selectbox("Day type", ["All", "Weekday", "Weekend"])
weather = f4.selectbox("Weather", ["All", "Dry", "Rain (≥0.5 mm/h)"])

img = img_usable[(img_usable.date >= d_from) & (img_usable.date <= d_to) & img_usable.hour.between(h_from, h_to)]
if daytype != "All":
    img = img[img.day_type == daytype.lower()]
if weather == "Dry":
    img = img[img.precipitation < 0.1]
elif weather.startswith("Rain"):
    img = img[img.precipitation >= 0.5]

if img.empty:
    st.warning("No photos match these filters.")
    st.stop()

tab_over, tab_rain, tab_place, tab_comp, tab_cam, tab_quality = st.tabs(
    ["Overview", "① When: rain", "② Where: places", "③ Does anyone notice?", "Camera explorer", "Data & pipeline"])

# ------------------------------------------------------------------------------------------- overview
with tab_over:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Photos in view", f"{len(img):,}", help="usable frames matching the filters")
    k2.metric("Vehicles detected", f"{img.n_vehicles.sum():,.0f}")
    hr = img.groupby("hour")["pcu_index"].mean()
    k3.metric("Busiest hour", f"{hr.idxmax()}:00", f"{(hr.max() - 1):+.0%} vs normal")
    mix = img[["n_car", "n_two_wheeler", "n_heavy"]].sum()
    k4.metric("Motorbike share", f"{mix.n_two_wheeler / mix.sum():.0%}")
    k5.metric("Cameras", f"{img.camera_id.nunique()}")

    left, right = st.columns([1.15, 1])
    with left:
        cam = img.groupby("camera_id").agg(pcu_index=("pcu_index", "mean"), vehicles=("n_vehicles", "mean"),
                                           frames=("image_id", "size")).reset_index()
        cam = cam.merge(summ[["camera_id", "name_en", "latitude", "longitude"]], on="camera_id")

        def colour(v):
            lo, mid, hi = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in style.DIVERGING]
            t = float(np.clip((v - 1) / 0.5, -1, 1))
            rgb = mid + (hi - mid) * t if t >= 0 else mid + (lo - mid) * (-t)
            return [int(x) for x in rgb] + [220]

        mode = st.radio("Colour cameras by", ["Daily shape (cluster)", "Busier / quieter than normal (uses filters)"],
                        horizontal=True, label_visibility="collapsed")
        if mode.startswith("Daily") and "cluster_name" in summ:
            names = sorted(summ.cluster_name.dropna().unique())
            rgb = {n: [int(style.SERIES[i][j:j + 2], 16) for j in (1, 3, 5)] + [230] for i, n in enumerate(names)}
            cam = cam.merge(summ[["camera_id", "cluster_name"]], on="camera_id", how="left")
            cam["color"] = cam.cluster_name.map(rgb)
            st.markdown("**Cameras by the shape of their weekday:** " + " · ".join(
                f"<span style='color:{style.SERIES[i]}'>●</span> {n}" for i, n in enumerate(names)), unsafe_allow_html=True)
        else:
            cam["color"] = cam.pcu_index.apply(colour)
            st.markdown("**Cameras: busier (orange) or quieter (blue) than their own normal, for the filters above**")
        cam["radius"] = 120 + cam.vehicles * 18
        cam["label"] = cam.apply(lambda r: f"{r.name_en}\n{r.pcu_index:.2f}× normal · {r.vehicles:.1f} vehicles/frame", axis=1)
        st.pydeck_chart(pdk.Deck(
            map_style=pdk.map_styles.CARTO_LIGHT,
            initial_view_state=pdk.ViewState(latitude=13.76, longitude=100.54, zoom=10.6),
            layers=[pdk.Layer("ScatterplotLayer", cam, get_position=["longitude", "latitude"], get_fill_color="color",
                              get_radius="radius", pickable=True, stroked=True, get_line_color=[255, 255, 255],
                              line_width_min_pixels=1)],
            tooltip={"text": "{label}"}), height=430)
    with right:
        img2 = img.assign(tod=img.timestamp.dt.hour + (img.timestamp.dt.minute // 30) * 0.5)
        by = "day_type" if daytype == "All" else None
        g = img2.groupby(["tod"] + ([by] if by else []))["pcu_index"].mean().reset_index()
        fig = px.line(g, x="tod", y="pcu_index", color=by, color_discrete_map=style.DAYTYPE,
                      labels={"tod": "time of day", "pcu_index": "traffic vs normal", "day_type": ""})
        fig.add_hline(y=1, line_dash="dash", line_color=style.INK_3)
        fig.update_traces(hovertemplate="%{x:.1f} h · %{y:.2f}× normal")
        st.plotly_chart(fig_style(fig, "Traffic through the day (1 = camera's normal)", 260), width="stretch")

        m = img.groupby("hour")[list(VEH)].sum()
        m = m.div(m.sum(axis=1), axis=0).reset_index().melt("hour", var_name="type", value_name="share")
        m["type"] = m["type"].map(lambda t: VEH[t][0])
        fig = px.bar(m, x="hour", y="share", color="type", color_discrete_map={v[0]: v[1] for v in VEH.values()},
                     labels={"share": "share of vehicles", "type": ""})
        fig.update_traces(marker_line_color="white", marker_line_width=1.5, hovertemplate="%{x}:00 · %{y:.0%}")
        fig.update_layout(bargap=0.15, legend=dict(orientation="h", y=-0.25), yaxis_tickformat=".0%")
        st.plotly_chart(fig_style(fig, "Vehicle mix by hour", 260), width="stretch")

# --------------------------------------------------------------------------------------------- rain
with tab_rain:
    st.subheader("When the road is wet, a third of the motorbikes leave — cars mostly stay")
    st.caption("Rain signal = wet road seen in the photo (CLIP zero-shot, checked against blind hand labels). "
               "Matched comparison: each camera's wet frames vs its dry frames at the same hour of day and day "
               "type (daytime 07–18 h). Bars = % change, whiskers = 95 % bootstrap interval over cameras. "
               "Uses all dates; the filters above don't apply here.")
    wet_h = img_usable.groupby("hour_ts")["is_wet"].mean().reset_index()
    fig = px.bar(wet_h, x="hour_ts", y="is_wet", color_discrete_sequence=[style.SERIES[1]],
                 labels={"hour_ts": "", "is_wet": "wet frames"})
    fig.update_traces(hovertemplate="%{x|%a %d %b %H:00}: %{y:.0%} of frames wet<extra></extra>")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig_style(fig, "Wet roads across the 100 cameras, hour by hour", 220), width="stretch")
    eff, es = rain_results(img_usable, "v1")
    names = {"n_car": "Cars", "n_two_wheeler": "Motorbikes", "n_heavy": "Buses & trucks", "pcu": "All traffic (PCU)"}
    e = eff[eff.measure.isin(names)].copy()
    e["label"] = e.measure.map(names)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(
            x=e.change_pct, y=e.label, orientation="h",
            marker_color=[VEH[m][1] if m in VEH else style.INK_3 for m in e.measure],
            error_x=dict(type="data", symmetric=False, array=e.ci_high - e.change_pct, arrayminus=e.change_pct - e.ci_low,
                         color=style.INK, thickness=1.2),
            customdata=np.stack([e.ci_low, e.ci_high, e.cameras], axis=1),
            hovertemplate="%{y}: %{x:+.1f}%<br>95%% CI %{customdata[0]:+.1f} to %{customdata[1]:+.1f}%<br>%{customdata[2]} cameras<extra></extra>"))
        fig.add_vline(x=0, line_color=style.INK_3)
        fig.update_xaxes(title="change on wet roads (%)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_style(fig, "Effect of rain, same camera & hour"), width="stretch")
    with c2:
        g = es[es.measure.isin(["n_car", "n_two_wheeler"])].copy()
        fig = go.Figure()
        for m in ["n_car", "n_two_wheeler"]:
            s = g[g.measure == m]
            fig.add_trace(go.Scatter(x=s.lag_min, y=s.mean_rel, name=VEH[m][0], mode="lines+markers",
                                     line=dict(color=VEH[m][1], width=2), marker=dict(size=8, line=dict(color="white", width=1.5)),
                                     hovertemplate="%{x:+d} min: %{y:.2f}× normal<extra>" + VEH[m][0] + "</extra>"))
        fig.add_hline(y=1, line_dash="dash", line_color=style.INK_3)
        fig.add_vline(x=0, line_color=style.INK_3)
        fig.update_xaxes(title="minutes from the moment the road turns wet")
        fig.update_yaxes(title="vs normal for camera & hour")
        fig.update_layout(legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_style(fig, "Around the moment a road turns wet"), width="stretch")
    with st.expander("Table and caveats"):
        st.dataframe(eff.round(3), width="stretch", hide_index=True)
        st.markdown("* The scraped Open-Meteo rain (~9 km grid) smears storms into all-day drizzle and shows no clear "
                    "effect; the photos themselves are the better rain gauge (notebook 04, section 4).\n"
                    "* Rain can blur the lens; `sharpness` falls only ~4 % on wet frames. Cars (big, easy to detect) "
                    "are the control: if detection were the cause, cars would drop as much as motorbikes.")

# ------------------------------------------------------------------------------------------- places
with tab_place:
    st.subheader("Where: the shape of a camera's day depends on what is around it")
    if "cluster" not in summ:
        st.info("Run notebook 05 to compute the camera clusters.")
    else:
        prof = topics.hourly_profiles(img_usable, "weekday")
        prof.columns = prof.columns.astype(int)
        prof = prof.join(summ.set_index("camera_id")[["cluster", "cluster_name"]])
        sizes = summ.cluster_name.value_counts()
        cen = (prof.drop(columns="cluster").groupby("cluster_name").mean()
               .stack().rename("rel").rename_axis(["cluster_name", "hour"]).reset_index())
        cen["name"] = cen.cluster_name.map(lambda c: f"{c} · {sizes.get(c, 0)} cameras")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = px.line(cen, x="hour", y="rel", color="name", color_discrete_sequence=style.SERIES,
                          labels={"rel": "traffic ÷ daily mean", "name": ""})
            fig.add_hline(y=1, line_dash="dash", line_color=style.INK_3)
            fig.update_layout(legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig_style(fig, "Weekday shapes (k-means on each camera's hourly profile)"), width="stretch")
        with c2:
            place = st.selectbox("Place type within 500 m", topics.POI_COLS, index=topics.POI_COLS.index("mall"))
            outcome = st.selectbox("Traffic feature", ["weekend_ratio", "morning_peak", "share_two_wheeler", "peak_to_mean", "mean_vehicles"])
            s = summ.dropna(subset=[outcome]).copy()
            s["has"] = np.where(s[f"n_{place}"] > 0, f"has {place}", f"no {place}")
            fig = px.box(s, x="has", y=outcome, points="all", color="has",
                         color_discrete_sequence=[style.SERIES[0], style.INK_3], hover_name="name_en",
                         labels={"has": ""})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig_style(fig, f"{outcome} by {place} nearby"), width="stretch")
            t = topics.place_tests(summ, outcome, f"n_{place}")
            if "p" in t:
                st.caption(f"Mann-Whitney p = {t['p']:.3f} (n = {t['n_near']} vs {t['n_far']}; not corrected for "
                           "trying many pairs here — see notebook 05 for the pre-stated tests).")

# --------------------------------------------------------------------------------------- complaints
with tab_comp:
    st.subheader("Does anyone notice? Yes, *when* it jams — but not *where* it jams worst")
    wk = img_usable[img_usable.day_type == "weekday"].groupby("hour")["pcu_index"].mean()
    cw = comp[(comp.timestamp >= "2026-08-25") & (comp.timestamp < "2026-09-01") & (comp.timestamp.dt.day_of_week < 5)]
    ct = cw[cw.is_traffic].groupby(cw.timestamp.dt.hour).size()
    hh = pd.DataFrame({"traffic": wk, "complaints": ct}).dropna().reset_index(names="hour")
    h1, h2 = st.columns(2)
    with h1:
        fig = px.line(hh, x="hour", y="traffic", markers=True, color_discrete_sequence=[style.SERIES[0]],
                      labels={"traffic": "traffic vs normal"})
        fig.update_traces(hovertemplate="%{x}:00 · %{y:.2f}× normal<extra></extra>")
        st.plotly_chart(fig_style(fig, "Weekday traffic seen by the cameras", 260), width="stretch")
    with h2:
        fig = px.bar(hh, x="hour", y="complaints", color_discrete_sequence=[style.SERIES[1]],
                     labels={"complaints": "traffic complaints filed"})
        fig.update_traces(marker_line_color="white", marker_line_width=1.5, hovertemplate="%{x}:00 · %{y} complaints<extra></extra>")
        st.plotly_chart(fig_style(fig, "Traffic complaints filed, same hours (25–31 Aug)", 260), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(summ, x="mean_area", y="complaints_traffic", hover_name="name_en",
                         labels={"mean_area": "how full the road is (share of frame covered by vehicles)",
                                 "complaints_traffic": "traffic complaints within 500 m"},
                         color_discrete_sequence=[style.SERIES[0]])
        fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1.5)))
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig_style(fig, "Where: congestion vs traffic complaints (100 cameras)"), width="stretch")
        st.caption("No relationship (Spearman ρ ≈ 0.08). Complaints instead follow malls (ρ ≈ 0.51), rail stations "
                   "(ρ ≈ 0.47) and markets (ρ ≈ 0.41) within 500 m — where people are.")
    with c2:
        place = st.selectbox("Places within 500 m", ["mall", "rail_station", "market", "office", "school"])
        fig = px.scatter(summ, x=f"n_{place}", y="complaints_traffic", hover_name="name_en",
                         color_discrete_sequence=[style.SERIES[2]],
                         labels={f"n_{place}": f"{place.replace('_', ' ')}s within 500 m",
                                 "complaints_traffic": "traffic complaints within 500 m"})
        fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1.5)))
        st.plotly_chart(fig_style(fig, f"Complaints vs {place.replace('_', ' ')}s nearby"), width="stretch")
    with st.expander("Complaints near a camera on the map"):
        cams = summ[["camera_id", "name_en", "latitude", "longitude", "complaints_traffic"]]
        cw = comp[(comp.timestamp >= "2026-08-25") & (comp.timestamp < "2026-09-01")]
        layer_c = pdk.Layer("ScatterplotLayer", cw[cw.is_traffic][["lat", "lon", "main_type_en"]], get_position=["lon", "lat"],
                            get_fill_color=[235, 104, 52, 90], get_radius=60, pickable=True)
        layer_cam = pdk.Layer("ScatterplotLayer", cams, get_position=["longitude", "latitude"], get_fill_color=[42, 120, 214, 230],
                              get_radius=150, pickable=True)
        st.pydeck_chart(pdk.Deck(map_style=pdk.map_styles.CARTO_LIGHT, layers=[layer_c, layer_cam],
                                 initial_view_state=pdk.ViewState(latitude=13.76, longitude=100.54, zoom=10.6),
                                 tooltip={"text": "{name_en}{main_type_en}"}), height=420)
        st.caption("Blue = cameras; orange = traffic-related complaints in the photo week.")

# ---------------------------------------------------------------------------------- camera explorer
with tab_cam:
    opts = summ.sort_values("name_en").set_index("camera_id")["name_en"].to_dict()
    cid = st.selectbox("Camera", list(opts), format_func=lambda c: f"{c} · {opts[c]}")
    row = summ.set_index("camera_id").loc[cid]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Vehicles per frame (day)", f"{row.mean_vehicles:.1f}")
    c2.metric("Peak hour", f"{int(row.peak_hour)}:00" if pd.notna(row.peak_hour) else "–")
    c3.metric("Traffic complaints ≤500 m", f"{int(row.complaints_traffic)}")
    c4.metric("Road class (OSM)", str(row.get("road_class", "–")))
    one = img_usable[img_usable.camera_id == cid]
    left, right = st.columns([1.2, 1])
    with left:
        g = one.groupby(["hour", "day_type"])[list(VEH)].mean().reset_index().melt(["hour", "day_type"], var_name="type", value_name="n")
        g["type"] = g["type"].map(lambda t: VEH[t][0])
        fig = px.line(g, x="hour", y="n", color="type", line_dash="day_type",
                      color_discrete_map={v[0]: v[1] for v in VEH.values()}, labels={"n": "per frame", "type": "", "day_type": ""})
        fig.update_layout(legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig_style(fig, "Vehicles per frame by hour"), width="stretch")
    with right:
        # With the data bundle only a sample of photos is on disk: offer those, and say so.
        on_disk = one[one.path.map(photos.exists)]
        frames = (on_disk if len(on_disk) else one).sort_values("timestamp").image_id.tolist()
        if len(on_disk) < len(one):
            st.caption(f"{len(on_disk)} of {len(one)} photos of this camera are on this computer (data-bundle sample). "
                       "Unzip the course photo zip into `data/raw/` to browse them all.")
        label = lambda i: pd.Timestamp(i.split("_", 1)[1].replace("_", " ")).strftime("%a %d %b %H:%M")  # noqa: E731
        ts = st.select_slider("Photo", options=frames, format_func=label) if len(frames) > 1 else frames[0]
        r = one.set_index("image_id").loc[ts]
        im = photos.read(r.path, rgb=False)  # BGR, because cv2 draws the boxes below
        bx = pd.read_parquet(config.BOXES, filters=[("image_id", "==", ts)])
        bx = bx[bx.conf >= bx.cls.map(config.CLASS_CONF).fillna(config.YOLO_CONF)]
        col = {"car": style.VEHICLE["car"], "motorcycle": style.VEHICLE["two_wheeler"], "bicycle": style.VEHICLE["two_wheeler"],
               "person": style.VEHICLE["two_wheeler"], "bus": style.VEHICLE["heavy"], "truck": style.VEHICLE["heavy"]}
        for _, b in bx.iterrows():
            h = col[b.cls].lstrip("#")
            cv2.rectangle(im, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), tuple(int(h[i:i + 2], 16) for i in (4, 2, 0)), 1)
        st.image(im[..., ::-1], width="stretch",
                 caption=f"cars {int(r.n_car)} · motorbikes {int(r.n_two_wheeler)} · buses/trucks {int(r.n_heavy)} · "
                         f"road {'wet' if r.get('is_wet') else 'dry'} (CLIP {r.get('p_wet', float('nan')):.2f}) · {r.lighting}")

# ------------------------------------------------------------------------------------------ quality
with tab_quality:
    st.subheader("From 61,319 photos to one table")
    q = img_all
    funnel = pd.DataFrame({"step": ["Photos in the zip", "Readable", "Not offline / blank", "Not corrupt", "Usable"],
                           "photos": [len(q), q.readable.sum(), (q.readable & ~q.is_blank & ~q.is_off_size).sum(),
                                      (q.readable & ~q.is_blank & ~q.is_off_size & ~q.is_corrupt).sum(), q.usable.sum()]})
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(funnel, x="photos", y="step", orientation="h", text="photos", color_discrete_sequence=[style.SERIES[0]])
        fig.update_traces(texttemplate="%{text:,}", textposition="inside", hovertemplate="%{y}: %{x:,}<extra></extra>")
        fig.update_yaxes(autorange="reversed", title="")
        st.plotly_chart(fig_style(fig, "Quality funnel"), width="stretch")
    with c2:
        acc, n = accuracy_table()
        st.markdown(f"**Detection vs human counts ({n} hand-counted photos)**")
        st.dataframe(acc, hide_index=True, width="stretch")
        st.caption("The model ranks busy vs quiet frames well but misses small far-away vehicles, so counts are "
                   "a lower bound. All comparisons are within a camera.")
    ocr = config.INTERIM / "ocr_clock_check.parquet"
    if ocr.exists():
        o = pd.read_parquet(ocr)
        st.markdown("**Printed camera clock vs file-name time (OCR, one noon photo per camera per day)**")
        st.dataframe(o.clock_status.value_counts().rename_axis("status").reset_index(name="photos"), hide_index=True)
    st.markdown("**Pipeline:** ingest → quality → (OCR check) → YOLO11x detection → join weather, places, complaints → "
                "DuckDB/Parquet → this dashboard. Orchestrated with Prefect (`pipeline/flow.py`).")
