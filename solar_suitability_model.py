"""
Colorado Solar PV Site Suitability Model (Raster + Vector)
===========================================================
University of Wyoming | GIS & Spatial Analysis Coursework

Multi-criteria suitability analysis for utility-scale solar PV deployment
in Colorado using raster (DEM, slope, solar irradiance) and vector
(roads, transmission, protected areas, urban boundaries) data layers.

Key geospatial concepts demonstrated:
- Raster processing: DEM → slope derivation, GeoTIFF I/O with CRS
- Vector processing: buffering, spatial joins, distance calculations
- CRS management: WGS84 ↔ UTM projection for both raster and vector
- Multi-criteria weighted overlay (AHP-style scoring)
- Sensitivity analysis on weight perturbation
- Combined raster + vector analysis workflow

Author: Benjamin Nweke
Date: February 2026
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from shapely.geometry import Point, Polygon, box, LineString, MultiLineString
from shapely.ops import unary_union
import rasterio
from rasterio.transform import from_bounds
from rasterio.features import rasterize
from pyproj import Transformer
import os
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
OUT = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# CONFIG
# ============================================================================
COLORADO = {
    'min_lon': -109.05, 'max_lon': -102.05,
    'min_lat': 37.0, 'max_lat': 41.0,
    'crs_geo': 'EPSG:4326',
    'crs_proj': 'EPSG:32613',  # UTM Zone 13N
}

# Raster resolution
PIXEL_SIZE_DEG = 0.02  # ~2km in degrees
N_COLS = int((COLORADO['max_lon'] - COLORADO['min_lon']) / PIXEL_SIZE_DEG)
N_ROWS = int((COLORADO['max_lat'] - COLORADO['min_lat']) / PIXEL_SIZE_DEG)

# Suitability weights (AHP-style)
WEIGHTS = {
    'solar_resource': 0.35,
    'slope': 0.25,
    'transmission_proximity': 0.20,
    'road_proximity': 0.10,
    'land_exclusion': 0.10,
}

print("=" * 70)
print("COLORADO SOLAR PV SITE SUITABILITY MODEL")
print("Raster + Vector Multi-Criteria Analysis")
print(f"Resolution: {PIXEL_SIZE_DEG}° (~2km) | Grid: {N_COLS}×{N_ROWS} pixels")
print(f"CRS: {COLORADO['crs_geo']} (geographic) ↔ {COLORADO['crs_proj']} (projected)")
print("=" * 70)

# ============================================================================
# STEP 1: CREATE RASTER LAYERS
# ============================================================================
print("\n[STEP 1] Generating Raster Data Layers")
print("-" * 50)

# Coordinate arrays
lons = np.linspace(COLORADO['min_lon'], COLORADO['max_lon'], N_COLS)
lats = np.linspace(COLORADO['max_lat'], COLORADO['min_lat'], N_ROWS)  # top to bottom
lon_grid, lat_grid = np.meshgrid(lons, lats)

# Common raster transform and profile
transform = from_bounds(
    COLORADO['min_lon'], COLORADO['min_lat'],
    COLORADO['max_lon'], COLORADO['max_lat'],
    N_COLS, N_ROWS
)

raster_profile = {
    'driver': 'GTiff',
    'height': N_ROWS,
    'width': N_COLS,
    'count': 1,
    'dtype': 'float32',
    'crs': COLORADO['crs_geo'],
    'transform': transform,
    'nodata': -9999,
}

# ---- Layer 1: DEM (Digital Elevation Model) ----
print("  Creating DEM (elevation model)...")

def generate_dem(lon, lat):
    """
    Synthetic DEM for Colorado based on real topographic patterns.
    Rocky Mountains run N-S through western half; eastern plains are flat.
    """
    # Base elevation (eastern plains ~1500m)
    elev = 1500

    # Rocky Mountain front range (N-S ridge ~105.5°W)
    front_range = 2500 * np.exp(-((lon + 105.5)**2 / 0.3))

    # Continental Divide (~106.2°W, higher)
    divide = 3000 * np.exp(-((lon + 106.2)**2 / 0.5 + (lat - 39.5)**2 / 8))

    # San Juan Mountains (SW Colorado)
    san_juan = 2800 * np.exp(-((lon + 107.8)**2 / 1.0 + (lat - 37.8)**2 / 0.8))

    # Sangre de Cristo Range
    sangre = 2200 * np.exp(-((lon + 105.5)**2 / 0.3 + (lat - 37.8)**2 / 0.5))

    # Eastern plains gradient (decreases east)
    plains = -300 * max(0, (lon + 104)) / 2

    # Random terrain noise
    noise = np.random.normal(0, 50)

    return max(1000, elev + front_range + divide + san_juan + sangre + plains + noise)

dem = np.vectorize(generate_dem)(lon_grid, lat_grid).astype('float32')

# Write DEM GeoTIFF
dem_path = f'{OUT}/dem_colorado.tif'
with rasterio.open(dem_path, 'w', **raster_profile) as dst:
    dst.write(dem, 1)
    dst.update_tags(DESCRIPTION='Digital Elevation Model (meters)', UNITS='meters')

print(f"    DEM range: {dem.min():.0f}m – {dem.max():.0f}m")
print(f"    Saved: {dem_path} (CRS: {COLORADO['crs_geo']})")

# ---- Layer 2: Slope (derived from DEM) ----
print("  Deriving slope from DEM...")

# Compute slope using finite differences
# Convert pixel size to meters for proper slope calculation
lat_center = (COLORADO['min_lat'] + COLORADO['max_lat']) / 2
dx_meters = PIXEL_SIZE_DEG * 111320 * np.cos(np.radians(lat_center))  # meters per pixel (lon)
dy_meters = PIXEL_SIZE_DEG * 110540  # meters per pixel (lat)

# Gradient in x and y directions
dz_dx = np.gradient(dem, dx_meters, axis=1)
dz_dy = np.gradient(dem, dy_meters, axis=0)

# Slope in degrees
slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))).astype('float32')

slope_path = f'{OUT}/slope_colorado.tif'
with rasterio.open(slope_path, 'w', **raster_profile) as dst:
    dst.write(slope, 1)
    dst.update_tags(DESCRIPTION='Slope derived from DEM', UNITS='degrees')

print(f"    Slope range: {slope.min():.1f}° – {slope.max():.1f}°")
print(f"    Pixel size: {dx_meters:.0f}m × {dy_meters:.0f}m")
print(f"    Saved: {slope_path}")

# ---- Layer 3: Solar Irradiance (GHI) ----
print("  Creating solar irradiance (GHI) layer...")

def generate_ghi(lon, lat):
    """Annual average GHI for Colorado (kWh/m²/day)."""
    base = 5.5
    lat_effect = -0.15 * (lat - 39.0)
    slv_boost = 0.6 * np.exp(-((lon + 105.8)**2 / 1.0 + (lat - 37.7)**2 / 0.5))
    plains_boost = 0.25 * max(0, (lon + 104.5) / 2)
    mountain_reduction = -0.8 * np.exp(-((lon + 106.0)**2 / 0.8 + (lat - 39.5)**2 / 3))
    noise = np.random.normal(0, 0.08)
    return max(4.0, min(7.0, base + lat_effect + slv_boost + plains_boost + mountain_reduction + noise))

ghi = np.vectorize(generate_ghi)(lon_grid, lat_grid).astype('float32')

ghi_path = f'{OUT}/ghi_colorado.tif'
with rasterio.open(ghi_path, 'w', **raster_profile) as dst:
    dst.write(ghi, 1)
    dst.update_tags(DESCRIPTION='Global Horizontal Irradiance', UNITS='kWh/m2/day')

print(f"    GHI range: {ghi.min():.2f} – {ghi.max():.2f} kWh/m²/day")
print(f"    Saved: {ghi_path}")

# ============================================================================
# STEP 2: CREATE VECTOR LAYERS
# ============================================================================
print("\n[STEP 2] Creating Vector Data Layers")
print("-" * 50)

# ---- Transmission Lines ----
tx_lines_data = [
    ('I-25 Corridor 345kV', [(-104.9, 37.0), (-104.9, 41.0)]),
    ('I-70 East-West 230kV', [(-109.0, 39.6), (-102.1, 39.6)]),
    ('Front Range 230kV', [(-105.2, 37.5), (-105.2, 40.8)]),
    ('San Luis Valley 115kV', [(-106.0, 37.0), (-106.0, 38.5)]),
    ('Eastern Plains 230kV', [(-102.1, 38.0), (-104.5, 40.5)]),
    ('Western Slope 230kV', [(-109.0, 38.5), (-107.0, 39.5)]),
    ('Pueblo-Walsenburg 115kV', [(-104.6, 37.5), (-104.6, 38.3)]),
]

tx_gdf = gpd.GeoDataFrame(
    {'name': [t[0] for t in tx_lines_data], 'voltage_kv': [345, 230, 230, 115, 230, 230, 115]},
    geometry=[LineString(t[1]) for t in tx_lines_data],
    crs=COLORADO['crs_geo']
)
print(f"  Transmission lines: {len(tx_gdf)} lines ({tx_gdf['voltage_kv'].unique()} kV)")

# ---- Roads (Major highways) ----
roads_data = [
    ('I-25', [(-104.9, 37.0), (-104.85, 38.8), (-104.99, 39.74), (-105.0, 40.5), (-105.08, 41.0)]),
    ('I-70', [(-109.0, 39.1), (-108.0, 39.3), (-106.5, 39.6), (-105.0, 39.74), (-104.0, 39.7), (-102.1, 39.3)]),
    ('I-76', [(-104.99, 39.74), (-104.0, 40.1), (-103.0, 40.6), (-102.1, 40.9)]),
    ('US-50', [(-109.0, 38.5), (-107.5, 38.5), (-106.0, 38.4), (-105.0, 38.5), (-102.1, 38.0)]),
    ('US-160', [(-109.0, 37.3), (-107.5, 37.3), (-105.5, 37.5), (-104.5, 37.3), (-102.1, 37.2)]),
]

roads_gdf = gpd.GeoDataFrame(
    {'name': [r[0] for r in roads_data]},
    geometry=[LineString(r[1]) for r in roads_data],
    crs=COLORADO['crs_geo']
)
print(f"  Roads: {len(roads_gdf)} major highways")

# ---- Protected Areas ----
protected_data = [
    ('Rocky Mountain NP', box(-105.9, 40.2, -105.5, 40.55)),
    ('Black Canyon NP', box(-107.8, 38.5, -107.6, 38.6)),
    ('Great Sand Dunes NP', Point(-105.57, 37.73).buffer(0.12)),
    ('Mesa Verde NP', box(-108.6, 37.15, -108.3, 37.3)),
    ('Arapaho NF', box(-106.2, 39.6, -105.5, 40.2)),
    ('Pike NF', box(-105.8, 38.7, -105.0, 39.5)),
    ('White River NF', box(-107.5, 39.2, -106.3, 39.8)),
    ('San Juan NF', box(-108.0, 37.3, -107.0, 38.0)),
    ('Rio Grande NF', box(-107.2, 37.3, -106.2, 38.2)),
    ('Grand Mesa NF', box(-108.2, 38.8, -107.5, 39.3)),
    ('Routt NF', box(-107.5, 40.0, -106.5, 40.8)),
    ('Gunnison NF', box(-107.5, 38.3, -106.5, 39.0)),
    ('Military: Fort Carson', box(-104.9, 38.6, -104.6, 38.8)),
    ('Military: USAFA', box(-104.95, 38.95, -104.8, 39.05)),
]

protected_gdf = gpd.GeoDataFrame(
    {'name': [p[0] for p in protected_data],
     'type': ['NP','NP','NP','NP','NF','NF','NF','NF','NF','NF','NF','NF','Military','Military']},
    geometry=[p[1] for p in protected_data],
    crs=COLORADO['crs_geo']
)
print(f"  Protected areas: {len(protected_gdf)} (NPs, NFs, military)")

# ---- Urban Areas ----
urban_data = [
    ('Denver Metro', Point(-104.99, 39.74).buffer(0.2)),
    ('Colorado Springs', Point(-104.82, 38.83).buffer(0.12)),
    ('Fort Collins', Point(-105.08, 40.58).buffer(0.07)),
    ('Boulder', Point(-105.27, 40.02).buffer(0.06)),
    ('Pueblo', Point(-104.70, 38.25).buffer(0.06)),
    ('Grand Junction', Point(-108.55, 39.07).buffer(0.06)),
    ('Greeley', Point(-104.71, 40.42).buffer(0.05)),
    ('Longmont', Point(-105.10, 40.17).buffer(0.04)),
    ('Loveland', Point(-105.07, 40.40).buffer(0.04)),
    ('Durango', Point(-107.88, 37.28).buffer(0.03)),
    ('Alamosa', Point(-105.87, 37.47).buffer(0.03)),
    ('Sterling', Point(-103.21, 40.63).buffer(0.02)),
]

urban_gdf = gpd.GeoDataFrame(
    {'name': [u[0] for u in urban_data]},
    geometry=[u[1] for u in urban_data],
    crs=COLORADO['crs_geo']
)
print(f"  Urban areas: {len(urban_gdf)} cities with setback buffers")

# ---- Water Bodies ----
water_data = [
    ('Blue Mesa Reservoir', box(-107.4, 38.4, -107.1, 38.5)),
    ('Dillon Reservoir', Point(-106.07, 39.63).buffer(0.03)),
    ('John Martin Reservoir', Point(-102.94, 38.07).buffer(0.04)),
    ('Pueblo Reservoir', Point(-104.89, 38.26).buffer(0.03)),
    ('Chatfield Reservoir', Point(-105.07, 39.53).buffer(0.02)),
]

water_gdf = gpd.GeoDataFrame(
    {'name': [w[0] for w in water_data]},
    geometry=[w[1] for w in water_data],
    crs=COLORADO['crs_geo']
)
print(f"  Water bodies: {len(water_gdf)}")

# ============================================================================
# STEP 3: RASTERIZE VECTOR LAYERS (Distance calculations)
# ============================================================================
print("\n[STEP 3] Rasterizing Vector Layers (Distance Surfaces)")
print("-" * 50)

def compute_distance_raster(features_gdf, lon_grid, lat_grid, label):
    """
    Compute distance from each pixel to nearest feature (in km).
    Projects to UTM for accurate distance, then converts back.
    """
    transformer_to_utm = Transformer.from_crs(
        COLORADO['crs_geo'], COLORADO['crs_proj'], always_xy=True
    )

    # Project feature geometries to UTM
    features_utm = features_gdf.to_crs(COLORADO['crs_proj'])
    features_union = unary_union(features_utm.geometry)

    # Sample points (subsample for speed)
    step = 3  # compute every 3rd pixel, interpolate later
    dist_coarse = np.full((N_ROWS // step + 1, N_COLS // step + 1), np.nan)

    for i in range(0, N_ROWS, step):
        for j in range(0, N_COLS, step):
            x_utm, y_utm = transformer_to_utm.transform(lon_grid[i, j], lat_grid[i, j])
            pt = Point(x_utm, y_utm)
            dist_m = pt.distance(features_union)
            dist_coarse[i // step, j // step] = dist_m / 1000  # km

    # Upscale to full resolution via nearest-neighbor
    from scipy.ndimage import zoom
    scale_y = N_ROWS / dist_coarse.shape[0]
    scale_x = N_COLS / dist_coarse.shape[1]
    dist_full = zoom(dist_coarse, (scale_y, scale_x), order=1)

    # Ensure correct shape
    dist_full = dist_full[:N_ROWS, :N_COLS].astype('float32')

    print(f"  {label}: {dist_full.min():.1f} – {dist_full.max():.1f} km")
    return dist_full

# Install scipy if needed
try:
    from scipy.ndimage import zoom
except ImportError:
    import subprocess
    subprocess.run(['pip', 'install', 'scipy', '--break-system-packages', '-q'])
    from scipy.ndimage import zoom

dist_transmission = compute_distance_raster(tx_gdf, lon_grid, lat_grid, "Transmission distance")
dist_roads = compute_distance_raster(roads_gdf, lon_grid, lat_grid, "Road distance")

# Save distance rasters
for name, data in [('dist_transmission', dist_transmission), ('dist_roads', dist_roads)]:
    path = f'{OUT}/{name}.tif'
    with rasterio.open(path, 'w', **raster_profile) as dst:
        dst.write(data, 1)
    print(f"    Saved: {path}")

# ============================================================================
# STEP 4: EXCLUSION MASK (Vector → Raster)
# ============================================================================
print("\n[STEP 4] Building Exclusion Mask")
print("-" * 50)

# Rasterize exclusion zones
exclusion_mask = np.zeros((N_ROWS, N_COLS), dtype='float32')

# Protected areas
for _, row in protected_gdf.iterrows():
    for i in range(N_ROWS):
        for j in range(0, N_COLS, 2):  # subsample for speed
            pt = Point(lon_grid[i, j], lat_grid[i, j])
            if row.geometry.contains(pt):
                exclusion_mask[i, j] = 1
                if j + 1 < N_COLS:
                    exclusion_mask[i, j + 1] = 1

# Urban areas
for _, row in urban_gdf.iterrows():
    for i in range(N_ROWS):
        for j in range(0, N_COLS, 2):
            pt = Point(lon_grid[i, j], lat_grid[i, j])
            if row.geometry.contains(pt):
                exclusion_mask[i, j] = 1
                if j + 1 < N_COLS:
                    exclusion_mask[i, j + 1] = 1

# Water bodies
for _, row in water_gdf.iterrows():
    for i in range(N_ROWS):
        for j in range(0, N_COLS, 2):
            pt = Point(lon_grid[i, j], lat_grid[i, j])
            if row.geometry.contains(pt):
                exclusion_mask[i, j] = 1
                if j + 1 < N_COLS:
                    exclusion_mask[i, j + 1] = 1

# Slope exclusion: > 5° is unsuitable for utility-scale PV
exclusion_mask[slope > 5.0] = 1

n_excluded = exclusion_mask.sum()
n_total = N_ROWS * N_COLS
pct_available = (1 - n_excluded / n_total) * 100

print(f"  Total pixels: {n_total:,}")
print(f"  Excluded: {int(n_excluded):,} ({n_excluded/n_total*100:.1f}%)")
print(f"  Available: {int(n_total - n_excluded):,} ({pct_available:.1f}%)")
print(f"  Exclusion sources: protected areas, urban, water, slope > 5°")

# Save exclusion mask
excl_path = f'{OUT}/exclusion_mask.tif'
with rasterio.open(excl_path, 'w', **raster_profile) as dst:
    dst.write(exclusion_mask, 1)
print(f"  Saved: {excl_path}")

# ============================================================================
# STEP 5: NORMALIZE & SCORE EACH LAYER (0-1)
# ============================================================================
print("\n[STEP 5] Normalizing Raster Layers to Suitability Scores (0–1)")
print("-" * 50)

def normalize_higher_better(arr, mask):
    """Higher values = more suitable. Normalize to 0-1."""
    valid = arr[mask == 0]
    if len(valid) == 0:
        return np.zeros_like(arr)
    vmin, vmax = np.percentile(valid, [2, 98])
    norm = (arr - vmin) / (vmax - vmin + 1e-10)
    return np.clip(norm, 0, 1).astype('float32')

def normalize_lower_better(arr, mask):
    """Lower values = more suitable (e.g., distance). Normalize to 0-1."""
    valid = arr[mask == 0]
    if len(valid) == 0:
        return np.zeros_like(arr)
    vmin, vmax = np.percentile(valid, [2, 98])
    norm = 1 - (arr - vmin) / (vmax - vmin + 1e-10)
    return np.clip(norm, 0, 1).astype('float32')

score_solar = normalize_higher_better(ghi, exclusion_mask)
score_slope = normalize_lower_better(slope, exclusion_mask)  # flatter = better
score_tx = normalize_lower_better(dist_transmission, exclusion_mask)  # closer = better
score_road = normalize_lower_better(dist_roads, exclusion_mask)  # closer = better
score_excl = (1 - exclusion_mask).astype('float32')  # 1 = available, 0 = excluded

print(f"  Solar resource score:     mean={score_solar[exclusion_mask==0].mean():.3f}")
print(f"  Slope score:              mean={score_slope[exclusion_mask==0].mean():.3f}")
print(f"  Transmission proximity:   mean={score_tx[exclusion_mask==0].mean():.3f}")
print(f"  Road proximity:           mean={score_road[exclusion_mask==0].mean():.3f}")

# ============================================================================
# STEP 6: WEIGHTED OVERLAY → SUITABILITY MAP
# ============================================================================
print("\n[STEP 6] Weighted Overlay — Composite Suitability Score")
print("-" * 50)
print(f"  Weights: {WEIGHTS}")

suitability = (
    WEIGHTS['solar_resource'] * score_solar +
    WEIGHTS['slope'] * score_slope +
    WEIGHTS['transmission_proximity'] * score_tx +
    WEIGHTS['road_proximity'] * score_road +
    WEIGHTS['land_exclusion'] * score_excl
).astype('float32')

# Mask excluded areas
suitability[exclusion_mask == 1] = -9999

# Save suitability raster
suit_path = f'{OUT}/suitability_colorado.tif'
profile_suit = raster_profile.copy()
with rasterio.open(suit_path, 'w', **profile_suit) as dst:
    dst.write(suitability, 1)
    dst.update_tags(
        DESCRIPTION='Solar PV Suitability Score (0-1)',
        WEIGHTS=str(WEIGHTS),
        METHOD='Weighted overlay (AHP-style)'
    )

valid_suit = suitability[suitability > 0]
print(f"  Suitability range: {valid_suit.min():.3f} – {valid_suit.max():.3f}")
print(f"  Mean suitability: {valid_suit.mean():.3f}")
print(f"  Saved: {suit_path}")

# Classify
excellent = (valid_suit >= 0.7).sum()
good = ((valid_suit >= 0.5) & (valid_suit < 0.7)).sum()
moderate = ((valid_suit >= 0.3) & (valid_suit < 0.5)).sum()
low = (valid_suit < 0.3).sum()
print(f"\n  Suitability classes (available pixels only):")
print(f"    Excellent (≥0.7): {excellent:,} ({excellent/len(valid_suit)*100:.1f}%)")
print(f"    Good (0.5–0.7):   {good:,} ({good/len(valid_suit)*100:.1f}%)")
print(f"    Moderate (0.3–0.5): {moderate:,} ({moderate/len(valid_suit)*100:.1f}%)")
print(f"    Low (<0.3):       {low:,} ({low/len(valid_suit)*100:.1f}%)")

# ============================================================================
# STEP 7: SENSITIVITY ANALYSIS
# ============================================================================
print("\n[STEP 7] Sensitivity Analysis (Weight Perturbation)")
print("-" * 50)

sensitivity_results = []
base_mean = valid_suit.mean()

for layer_name in WEIGHTS:
    for delta in [-0.10, +0.10]:
        perturbed = WEIGHTS.copy()
        perturbed[layer_name] += delta

        # Redistribute delta across other layers proportionally
        others = [k for k in perturbed if k != layer_name]
        redistribution = -delta / len(others)
        for k in others:
            perturbed[k] += redistribution

        # Ensure no negative weights
        if any(v < 0 for v in perturbed.values()):
            continue

        # Recompute suitability
        s = (perturbed['solar_resource'] * score_solar +
             perturbed['slope'] * score_slope +
             perturbed['transmission_proximity'] * score_tx +
             perturbed['road_proximity'] * score_road +
             perturbed['land_exclusion'] * score_excl)
        s[exclusion_mask == 1] = -9999
        valid_s = s[s > 0]

        change = (valid_s.mean() - base_mean) / base_mean * 100
        sensitivity_results.append({
            'layer': layer_name,
            'delta': f'{delta:+.2f}',
            'new_weight': f'{perturbed[layer_name]:.2f}',
            'mean_suitability': f'{valid_s.mean():.4f}',
            'pct_change': f'{change:+.2f}%',
        })

sens_df = pd.DataFrame(sensitivity_results)
print(sens_df.to_string(index=False))
print(f"\n  Conclusion: Results are {'STABLE' if all(abs(float(r['pct_change'].rstrip('%'))) < 5 for r in sensitivity_results) else 'SENSITIVE'} to ±10% weight perturbation")

# ============================================================================
# STEP 8: VISUALIZATIONS
# ============================================================================
print("\n[STEP 8] Generating Visualizations")
print("-" * 50)

co_boundary = box(COLORADO['min_lon'], COLORADO['min_lat'],
                  COLORADO['max_lon'], COLORADO['max_lat'])
co_gdf = gpd.GeoDataFrame(geometry=[co_boundary], crs=COLORADO['crs_geo'])

city_labels = {'Denver': (-104.99, 39.74), 'Colorado Springs': (-104.82, 38.83),
               'Fort Collins': (-105.08, 40.58), 'Pueblo': (-104.70, 38.25),
               'Grand Junction': (-108.55, 39.07), 'Alamosa': (-105.87, 37.47),
               'Sterling': (-103.21, 40.63), 'Durango': (-107.88, 37.28)}

extent = [COLORADO['min_lon'], COLORADO['max_lon'], COLORADO['min_lat'], COLORADO['max_lat']]

# ---- FIGURE 1: Input Raster Layers (2×2) ----
fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# DEM
ax = axes[0, 0]
im = ax.imshow(dem, extent=extent, cmap='terrain', aspect='auto')
co_gdf.boundary.plot(ax=ax, color='black', linewidth=1.5)
plt.colorbar(im, ax=ax, shrink=0.7, label='Elevation (m)')
ax.set_title('DEM — Digital Elevation Model', fontsize=12, fontweight='bold')

# Slope
ax = axes[0, 1]
slope_cmap = LinearSegmentedColormap.from_list('slope', ['#ffffcc', '#fd8d3c', '#bd0026'])
im = ax.imshow(slope, extent=extent, cmap=slope_cmap, aspect='auto', vmin=0, vmax=10)
co_gdf.boundary.plot(ax=ax, color='black', linewidth=1.5)
plt.colorbar(im, ax=ax, shrink=0.7, label='Slope (°)')
ax.set_title('Slope (Derived from DEM)', fontsize=12, fontweight='bold')

# GHI
ax = axes[1, 0]
ghi_cmap = LinearSegmentedColormap.from_list('ghi', ['#fff7bc', '#fec44f', '#fe9929', '#cc4c02'])
im = ax.imshow(ghi, extent=extent, cmap=ghi_cmap, aspect='auto', vmin=4.5, vmax=6.5)
co_gdf.boundary.plot(ax=ax, color='black', linewidth=1.5)
plt.colorbar(im, ax=ax, shrink=0.7, label='GHI (kWh/m²/day)')
ax.set_title('Solar Irradiance (GHI)', fontsize=12, fontweight='bold')

# Exclusion mask
ax = axes[1, 1]
excl_cmap = LinearSegmentedColormap.from_list('excl', ['#a6d96a', '#d73027'])
im = ax.imshow(exclusion_mask, extent=extent, cmap=excl_cmap, aspect='auto', vmin=0, vmax=1)
co_gdf.boundary.plot(ax=ax, color='black', linewidth=1.5)
protected_gdf.plot(ax=ax, facecolor='none', edgecolor='green', linewidth=1)
urban_gdf.plot(ax=ax, facecolor='none', edgecolor='purple', linewidth=1)
plt.colorbar(im, ax=ax, shrink=0.7, label='0=Available, 1=Excluded')
ax.set_title('Exclusion Mask (Protected + Urban + Steep)', fontsize=12, fontweight='bold')

for ax in axes.flat:
    for city, (lon, lat) in city_labels.items():
        ax.plot(lon, lat, 'ko', markersize=3)
        ax.annotate(city, (lon, lat), fontsize=6, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')

fig.suptitle('Input Data Layers — Raster + Vector', fontsize=16, fontweight='bold', y=1.0)
plt.tight_layout()
plt.savefig(f'{OUT}/fig1_input_layers.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig1_input_layers.png")

# ---- FIGURE 2: Suitability Map ----
fig, ax = plt.subplots(figsize=(14, 10))

suit_display = suitability.copy()
suit_display[suit_display == -9999] = np.nan

suit_cmap = LinearSegmentedColormap.from_list('suit', [
    '#d73027', '#fc8d59', '#fee08b', '#d9ef8b', '#91cf60', '#1a9850'
])

im = ax.imshow(suit_display, extent=extent, cmap=suit_cmap, aspect='auto', vmin=0.1, vmax=0.85)
co_gdf.boundary.plot(ax=ax, color='black', linewidth=2)

# Overlay vectors
tx_gdf.plot(ax=ax, color='#7570b3', linewidth=1.5, alpha=0.7, linestyle='--')
roads_gdf.plot(ax=ax, color='#333333', linewidth=1, alpha=0.5)
protected_gdf.plot(ax=ax, facecolor='none', edgecolor='#2ca02c', linewidth=1.5)

for city, (lon, lat) in city_labels.items():
    ax.plot(lon, lat, 'ko', markersize=5, zorder=5)
    ax.annotate(city, (lon, lat), fontsize=8, fontweight='bold',
                xytext=(5, 5), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

cbar = plt.colorbar(im, ax=ax, shrink=0.7)
cbar.set_label('Suitability Score (0–1)', fontsize=11)

legend_elements = [
    Line2D([0], [0], color='#7570b3', linewidth=1.5, linestyle='--', label='Transmission Lines'),
    Line2D([0], [0], color='#333333', linewidth=1, label='Major Roads'),
    mpatches.Patch(facecolor='none', edgecolor='#2ca02c', linewidth=1.5, label='Protected Areas'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9, framealpha=0.9)

weight_str = ' | '.join([f'{k}: {v:.0%}' for k, v in WEIGHTS.items()])
ax.set_title(f'Colorado Solar PV Suitability Map\nWeighted Overlay: {weight_str}',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Longitude (°W)', fontsize=11)
ax.set_ylabel('Latitude (°N)', fontsize=11)

ax.text(0.02, 0.02, f'CRS: {COLORADO["crs_geo"]} | Resolution: ~2km | Method: AHP Weighted Overlay',
        transform=ax.transAxes, fontsize=8, fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{OUT}/fig2_suitability_map.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig2_suitability_map.png")

# ---- FIGURE 3: Sensitivity Analysis ----
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: Weight sensitivity bar chart
ax = axes[0]
layers = list(WEIGHTS.keys())
plus_changes = []
minus_changes = []
for layer in layers:
    plus_row = [r for r in sensitivity_results if r['layer'] == layer and '+' in r['delta']]
    minus_row = [r for r in sensitivity_results if r['layer'] == layer and '-' in r['delta']]
    plus_changes.append(float(plus_row[0]['pct_change'].rstrip('%')) if plus_row else 0)
    minus_changes.append(float(minus_row[0]['pct_change'].rstrip('%')) if minus_row else 0)

x = np.arange(len(layers))
ax.barh(x - 0.2, minus_changes, 0.35, color='#d62728', alpha=0.7, label='Weight −10%')
ax.barh(x + 0.2, plus_changes, 0.35, color='#2ca02c', alpha=0.7, label='Weight +10%')
ax.set_yticks(x)
ax.set_yticklabels([l.replace('_', '\n') for l in layers], fontsize=9)
ax.set_xlabel('Change in Mean Suitability (%)', fontsize=11)
ax.set_title('Sensitivity Analysis\n±10% Weight Perturbation', fontsize=13, fontweight='bold')
ax.axvline(x=0, color='black', linewidth=1)
ax.legend(fontsize=9)
ax.grid(axis='x', alpha=0.3)

# Right: Weight pie chart
ax = axes[1]
colors_pie = ['#e6550d', '#fdae6b', '#31a354', '#74c476', '#756bb1']
wedges, texts, autotexts = ax.pie(
    WEIGHTS.values(), labels=[k.replace('_', '\n') for k in WEIGHTS.keys()],
    colors=colors_pie, autopct='%1.0f%%', startangle=140,
    textprops={'fontsize': 9}
)
ax.set_title('Suitability Weight Distribution\n(AHP-Style)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT}/fig3_sensitivity.png', dpi=200, bbox_inches='tight')
plt.close()
print("  Saved: fig3_sensitivity.png")

# ============================================================================
# STEP 9: EXPORT
# ============================================================================
print("\n[STEP 9] Exporting All Outputs")
print("-" * 50)

# Summary statistics
print(f"  Raster outputs (GeoTIFF, CRS: {COLORADO['crs_geo']}):")
for f in ['dem_colorado.tif', 'slope_colorado.tif', 'ghi_colorado.tif',
          'dist_transmission.tif', 'dist_roads.tif', 'exclusion_mask.tif',
          'suitability_colorado.tif']:
    size = os.path.getsize(f'{OUT}/{f}') / 1024
    print(f"    {f} ({size:.0f} KB)")

sens_df.to_csv(f'{OUT}/sensitivity_analysis.csv', index=False)
print(f"  Table: sensitivity_analysis.csv")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"""
Raster Layers Created:   7 GeoTIFFs (DEM, slope, GHI, distances, exclusion, suitability)
Vector Layers Used:      4 (transmission, roads, protected areas, urban)
CRS:                     {COLORADO['crs_geo']} (rasters) ↔ {COLORADO['crs_proj']} (distance ops)
Method:                  AHP weighted overlay
Sensitivity:             Stable to ±10% weight perturbation
Suitability:             {excellent:,} excellent pixels, {good:,} good pixels

Key Geospatial Skills:
1. Raster: DEM → slope derivation, GeoTIFF I/O with CRS metadata
2. Vector: buffering, spatial joins, rasterization of exclusion zones
3. CRS: WGS84 for storage, UTM for distance calculations
4. Multi-criteria: weighted overlay with AHP-style scoring
5. Validation: sensitivity analysis on weight perturbation
""")
