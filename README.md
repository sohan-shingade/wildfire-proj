# Wildfire Risk Heatmap for California

This repo is my end to end geospatial project for exploring wildfire ignition risk in California at a weekly grid level. I built it to practice geospatial Python, remote sensing, and basic wildfire modeling in preparation for my Muon Space interview.

The core idea is simple:  
take historical fires plus weather, fuels, human activity, and geography, train a model to predict ignition at the level of a 4 km grid cell and week, then visualize the resulting risk as an interactive heatmap.

---

## High level overview

Target:

- Binary classification at `(cell_id, week)`  
- `fire_occurred = 1` if a fire starts in that grid cell within that week, else `0`

Main steps:

1. Build a grid over California using gridMET cell geometry.
2. Attach labels from historical fire ignition points.
3. Engineer weather features from gridMET.
4. Attach static features like population density, fuels, and distance to parks.
5. Add a proxy for human presence using National Park visitor counts.
6. Train logistic regression and random forest models.
7. Score each cell and week, and visualize risk with an interactive folium map.

---

## Data sources

I did not check any of these into the repo due to size and licenses. The notebook explains where to download them and how to store them under `data/raw/`.

- **Wildfire ignitions**  
  - Historic fires from the U.S. Forest Service Fire Program Analysis Fire Occurrence Database (FPA FOD).  
  - Filtered to California, 2000 onward. Used discovery location and date as ignition proxies.

- **Weather and climate (gridMET)**  
  - Daily maximum temperature for CONUS as netCDF.  
  - Clipped to the California bounding box.  
  - Aggregated into rolling 7 day mean at each grid cell.

- **Fuels and land cover (LANDFIRE)**  
  - LANDFIRE fire behavior fuel model raster for CONUS.  
  - Clipped to California.  
  - Per grid cell I summarise dominant fuel type.

- **Population density**  
  - Census TIGER/Line census tracts for California.  
  - ACS population estimates via Census API.  
  - Population density is joined from tracts to grid cells by centroid in polygon.

- **Burn history**  
  - CAL FIRE wildfire perimeter polygons (2000 to 2020).  
  - For each grid cell I compute the most recent burn year and then years since last fire.

- **Parks and visitors**  
  - NPS unit boundaries from the National Park Service.  
  - Recreation visits per park per year from 1979 to 2024 (Melanie Walsh dataset).  
  - Filtered to California National Parks.  
  - Compute distance from each grid cell to nearest park and join the park’s annual visit counts.  
  - Log transform of visits used as a crude human presence feature.

---

## Tech stack

Main libraries:

- `pandas`, `numpy` for tabular work
- `geopandas` for vector data, joins, and spatial operations
- `xarray`, `rioxarray`, `rasterio` for netCDF and GeoTIFF rasters
- `scikit-learn` for modeling
- `folium` and `branca` for interactive web maps
- `matplotlib` and `seaborn` for EDA plots

Everything runs in a conda environment I called `geo`.

---

## Repository structure

The important pieces are:

- `wildfire_risk_heatmap_template.ipynb`  
  Main notebook. Walks from raw data to risk heatmap.

- `data/`  
  - `raw/`  
    Where all downloaded datasets live. Not in version control.  
  - `processed/`  
    Outputs created by the notebook, like clipped rasters and feature tables.

- Optionally an `environment.yml` if I export my conda env.

---

## Pipeline in more detail

### 1. California grid

1. Clip a gridMET tmmx file to California using a state boundary shapefile.
2. Use the gridMET affine transform and dimensions to build polygons for each 4 km grid cell.
3. Assign each cell a `cell_id` and save the grid as a GeoPackage.

This grid is the base unit that everything else joins onto.

### 2. Labels: fire occurrence by cell and week

1. Load filtered FPA FOD for California.
2. Convert discovery dates to timestamps and reproject to EPSG:4326.
3. Spatial join fire points to grid cells with `gpd.sjoin` using `within`.
4. For each `(cell_id, week)` count fires and set `fire_occurred = 1` if count > 0.
5. Save `labels_cell_week_full.parquet`.

This table encodes when and where fires started.

### 3. Remote sensing and weather features

Using gridMET maximum temperature:

1. Open clipped gridMET dataset with `xarray`.
2. Compute 7 day rolling mean along the time dimension.
3. Stack `(lat, lon)` into a single `cell` index.
4. Convert to a DataFrame and join to the grid cell ids.
5. Aggregate to weekly features per `(cell_id, week)` and save as `weather_features_cell_week.parquet`.

This is where the remote sensing part shows up most clearly. I am working directly with gridded netCDF, clipping in space and aggregating in time.

### 4. Human and geographic features

Per grid cell I compute:

- Population density  
  Using census tracts and ACS population, joined by centroids.

- Fuel model  
  Using LANDFIRE raster. For each cell polygon I clip the raster window and summarise the dominant fuel class.

- Burn history  
  Intersect CAL FIRE perimeter polygons with cells and compute the most recent burn year. Convert this to `years_since_last_fire` with a reference year. Clip negative values to zero for grid cells outside the fire record.

- Distance to nearest park  
  Using `gpd.sjoin_nearest` with centroids and park polygons.

- Park visitors  
  Annual visit totals per park, log transformed. Joined to cells via the nearest park and then broadcast to all weeks for that cell.

These build up a static feature table keyed by `cell_id`.

### 5. Modeling

I merge everything into a single modeling dataset of shape roughly 2.4 million rows:

- `cell_id`, `week`
- `fire_occurred` and `fire_count`
- `tmmx_7day_mean`
- `pop_density`
- `fuel_mode`
- `dist_to_park_m`
- `log_visits`
- `years_since_last_fire`

I then:

1. Split on time.  
   - Train on early years.  
   - Validate on a middle span.  
   - Test on the latest part of 2019–2020.

2. Scale numeric features and fit two models:
   - Logistic regression with class weights.  
   - Random forest classifier with class weights and limited depth.

3. Evaluate with:
   - ROC AUC  
   - Precision recall AUC for the positive class  
   - Brier score  
   - Confusion matrix at a chosen probability threshold

The class imbalance is extreme. Only a tiny fraction of cell weeks have fires. ROC AUC is in a reasonable range, but precision recall AUC is low, which is expected with this imbalance.

I treat this as a learning project rather than a production model.

### 6. Feature importance and EDA

I use the random forest to get feature importance and plot:

- Distribution of 7 day mean Tmax for weeks with and without fires.
- Population density vs fire occurrence.
- Years since last fire vs fire occurrence.
- Park visitor log counts vs fire occurrence.

This gives some intuition about which features matter and how they relate to ignition.

### 7. Risk heatmap and interactive map

I score each `(cell_id, week)` with the chosen model and write out `risk_scores_cell_week.parquet`.

Then I use folium to build an interactive map function:

- For a selected week:
  - Merge risk scores with grid cell centroids.
  - Normalize risk and feed it into a `HeatMap` layer.
  - Overlay fire points that ignite during that week.
  - Add a colorbar legend that explains low vs high risk.

The result is a scrollable and zoomable map of California where I can visually inspect how the model thinks about ignition risk and where actual fires happened.

---

## How to run this project

1. Create and activate a geospatial environment

   ```bash
   conda create -n geo python=3.11
   conda activate geo

   conda install -c conda-forge geopandas rasterio rioxarray xarray netcdf4 shapely fiona pyproj scikit-learn folium branca
   pip install seaborn
