# Places & Flows — Landscape Arousal Inference Tool

A simulation tool for predicting physiological arousal responses to landscape
modifications at historical fort sites. Draw landcover changes directly onto a
map, and see the predicted arousal impact along the walking path in real time.

Built as part of the Places & Flows applied research project at Breda University
of Applied Sciences (BUas).

---

## What it does

This tool allows you to load trained models and lets you ask **"what if?"** questions:

- What happens to predicted arousal if this field becomes a forest?
- Does adding a tree line along the path increase engagement?
- How does elevating a berm change what's visible — and how does that affect arousal?

You draw rectangular modification zones directly onto the landcover map. The tool
intersects those zones with the real polygon geometry, rebuilds the spatial
features (viewshed, distances, elevation context), and reruns the ensemble model
to show the predicted change across the entire path.

The output is a before/after heatmap of predicted phasic EDA Z-score along the
path, with a Δ summary showing the mean arousal shift.

---

## Forts

| Fort | Status | CRS |
|------|--------|-----|
| **Lier** | ✅ Active | EPSG:31370 |
| **Roovere** | ✅ Active | EPSG:28992 |
| **Sabina** | ✅ Active | EPSG:28992 |
| Leopold | ⚠️ Excluded | — |

> **Leopold** was recorded within a fort, which made the gps data unusable

---

## Project structure

```
Places_and_Flows_Fort/
│   app.py                          ← main application, run this
│   requirements.txt
│   README.md
│
├───cache/                          
│       spatial_db_Lier.pkl
│       spatial_db_Roovere.pkl
│       spatial_db_Sabina.pkl
│       v10_1_features_test_Lier.pkl
│       v10_1_features_test_Roovere.pkl
│       v10_1_features_test_Sabina.pkl
│       v10_1_df_test_smoothed.pkl
│
├───models_v10_1/                   ←
│       ensemble_Lier.pkl
│       ensemble_Roovere.pkl
│       ensemble_Sabina.pkl
│       feature_cols.pkl
│       results.pkl
│
└───Landcover+Elevation+Geomorphon/ 
        Lier_landcover_elevation_geomorphon.geojson
        Sabina_landcover_elevation_geomorphon.geojson
        Leopold_landcover_elevation_geomorphon.geojson  ← unused for now
        README.pdf                                      ← geojson field documentation
```

---

## Setup

**Python 3.10 or 3.11 recommended.** Python 3.12 has known compatibility issues
with some geospatial dependencies.

```bash
pip install -r requirements.txt
```

### Requirements

```
numpy
pandas
geopandas
matplotlib
scipy
shapely
PyQt6
rasterio
xgboost
scikit-learn
```

> **Linux users:** PyQt6 may require `libxcb` system packages. If the app fails
> to open, run:
> ```bash
> sudo apt install libxcb-xinerama0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0
> ```

---

## Running

```bash
python app.py
```

The app will load all models and data on startup (this takes 10–30 seconds
depending on hardware), then open the interface.

---

## Using the tool

The interface has three panels:

| Panel | Description |
|-------|-------------|
| **Left** | Landcover map — this is where you draw modifications |
| **Centre** | Baseline arousal heatmap (path predictions without any changes) |
| **Right** | Modified arousal heatmap (updates after you hit Apply) |

### Workflow

1. **Select a fort** from the dropdown at the top of the sidebar
2. **Select a landcover type** from the radio buttons (e.g. Forest, Water, Grass)
3. **Set an elevation offset** if you want to simulate raised or lowered terrain
   (0 m = flat, +5 m = berm or tree line, −3 m = excavation or pond)
4. **Draw a box** on the left panel by clicking and dragging
5. **Repeat** steps 2–4 to stack multiple modifications
6. **Press Apply** — the tool intersects your boxes with the real polygon geometry,
   recomputes spatial features for all affected path cells, and updates the right panel
7. **Press Clear All** to reset to baseline and start over

The Δ value in the title of the right panel shows the mean arousal shift across
the entire path. A positive Δ means the modification is predicted to increase
arousal; negative means a calmer experience.

---

## How arousal is modelled

Arousal is predicted as a **phasic EDA Z-score** — the normalised skin conductance
response stripped of tonic baseline, smoothed spatially across nearby path points.

The model is a **stacked ensemble**: XGBoost + Random Forest + Gradient Boosting,
with a linear meta-learner on top. It was trained on spatially matched arousal
measurements from the Lier and Sabina walking experiments.

Features fall into four groups:

- **Local landcover** — what type of land the participant is standing on
- **Distance features** — proximity to water, forest, buildings, etc.
- **Viewshed features** — what is actually *visible* from each point, computed
  using a hybrid method:
  - Within 50 m: full experiential zone (everything assumed visible)
  - 50–200 m: line-of-sight check with terrain occlusion
- **Composite features** — enclosure, vista, nature ratio, forest immersion, etc.

When you draw a modification box, the tool splits the underlying polygons at the
box boundary, reassigns landcover and elevation inside, and recomputes all
viewshed and distance features for every path cell within 200 m of the change.

---
