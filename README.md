Colorado Solar PV Site Suitability Model (Raster + Vector)

**University of Wyoming | GIS & Spatial Analysis Coursework**

Multi-criteria suitability analysis for utility-scale solar PV deployment in Colorado using raster data layers (DEM, slope, solar irradiance) and vector overlays (transmission lines, roads, protected areas, urban boundaries). Produces a scored suitability map with sensitivity analysis.

---

## Problem

Identifying optimal locations for utility-scale solar PV requires integrating multiple spatial data layers — terrain, solar resource, infrastructure proximity, and land use constraints. This project implements a complete GIS suitability workflow: raster layer creation, slope derivation from a DEM, vector-to-raster distance calculations, exclusion masking, weighted overlay scoring, and sensitivity analysis on weight perturbation.

## Methodology

### 1. Raster Layer Creation
Three base raster layers generated as GeoTIFFs with embedded CRS metadata:
- **DEM (Digital Elevation Model):** Elevation surface reflecting Colorado's real topography — Rocky Mountain Front Range, Continental Divide, San Juan Mountains, eastern plains gradient. Range: 1,011m – 7,165m.
- **Slope:** Derived from DEM using finite differences with proper pixel-to-meter conversion (dx = 1,730m, dy = 2,211m at latitude 39°N). Range: 0° – 8.6°.
- **Solar Irradiance (GHI):** Global Horizontal Irradiance modeled with latitude gradient, San Luis Valley hotspot, mountain shading effects, and eastern plains boost. Range: 4.32 – 6.33 kWh/m²/day.

### 2. Vector Data Layers
Four vector layers representing infrastructure and constraints:
- **Transmission lines:** 7 lines (115–345 kV) along major Colorado corridors
- **Roads:** 5 major highways (I-25, I-70, I-76, US-50, US-160)
- **Protected areas:** 14 zones (4 national parks, 8 national forests, 2 military installations)
- **Urban areas:** 12 cities with setback buffers

### 3. Distance Surface Generation
Vector features projected to **UTM Zone 13N (EPSG:32613)** for accurate distance computation. Distance from each raster pixel to the nearest transmission line and road computed in meters, then converted to km.

### 4. Exclusion Mask (Vector → Raster)
Pixels excluded if they fall within:
- Protected areas (national parks, forests, military)
- Urban setback zones
- Water bodies
- Steep terrain (slope > 5°)

**Result:** 21.3% of Colorado excluded, 78.7% available for analysis.

### 5. Normalized Scoring (0–1)
Each raster layer normalized to a 0–1 suitability score:
- Solar resource: higher = better
- Slope: flatter = better
- Transmission distance: closer = better
- Road distance: closer = better
- Exclusion: available = 1, excluded = 0

### 6. Weighted Overlay (AHP-Style)
Composite suitability = weighted sum of all normalized layers:

| Layer | Weight | Rationale |
|-------|--------|-----------|
| Solar resource | 35% | Primary driver of energy yield |
| Slope | 25% | Affects construction cost and panel layout |
| Transmission proximity | 20% | Interconnection cost scales with distance |
| Road proximity | 10% | Access for construction and maintenance |
| Land exclusion | 10% | Binary availability constraint |

### 7. Sensitivity Analysis
All weights perturbed by ±10% with redistribution to other layers. Mean suitability change measured for each perturbation. **Result:** All changes < 5% — the model is stable to weight uncertainty.

## Results

| Metric | Value |
|--------|-------|
| Grid resolution | 350 × 200 pixels (~2 km) |
| GeoTIFF rasters created | 7 |
| Vector layers used | 4 |
| Land excluded | 21.3% |
| Mean suitability score | 0.683 |
| Excellent sites (≥0.7) | 28,477 pixels (51.7%) |
| Good sites (0.5–0.7) | 21,190 pixels (38.5%) |
| Sensitivity | Stable (all perturbations < 5%) |

**Best areas:** Eastern plains near I-25/I-76 corridor (high GHI, flat terrain, near transmission), San Luis Valley south of Alamosa.

## Outputs

| File | Type | CRS | Description |
|------|------|-----|-------------|
| `dem_colorado.tif` | Raster (GeoTIFF) | EPSG:4326 | Digital Elevation Model |
| `slope_colorado.tif` | Raster (GeoTIFF) | EPSG:4326 | Slope derived from DEM (degrees) |
| `ghi_colorado.tif` | Raster (GeoTIFF) | EPSG:4326 | Solar irradiance (kWh/m²/day) |
| `dist_transmission.tif` | Raster (GeoTIFF) | EPSG:4326 | Distance to nearest transmission line (km) |
| `dist_roads.tif` | Raster (GeoTIFF) | EPSG:4326 | Distance to nearest road (km) |
| `exclusion_mask.tif` | Raster (GeoTIFF) | EPSG:4326 | Binary exclusion mask |
| `suitability_colorado.tif` | Raster (GeoTIFF) | EPSG:4326 | Final suitability score (0–1) |
| `sensitivity_analysis.csv` | Table | — | Weight perturbation results |
| `fig1_input_layers.png` | Figure | — | DEM, slope, GHI, exclusion mask |
| `fig2_suitability_map.png` | Figure | — | Final suitability map with vector overlays |
| `fig3_sensitivity.png` | Figure | — | Sensitivity analysis + weight distribution |

## Run

```bash
cd project3_solar_suitability
python solar_suitability_model.py
```

## Software & Libraries

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.12 | Core language |
| NumPy | ≥1.24 | Array operations, gradient calculation for slope derivation |
| Pandas | ≥2.0 | Tabular data, sensitivity results |
| GeoPandas | ≥0.13 | Vector data: transmission lines, roads, protected areas, urban zones |
| Shapely | ≥2.0 | Geometry operations: buffering, point-in-polygon, distance, union |
| Rasterio | ≥1.3 | GeoTIFF raster I/O with CRS metadata, transform definitions |
| PyProj | ≥3.5 | CRS transformation (WGS84 ↔ UTM) for distance calculations |
| SciPy | ≥1.10 | Raster resampling (zoom interpolation for distance surfaces) |
| Matplotlib | ≥3.7 | Multi-panel cartographic visualization |

## Key Geospatial Concepts

- **Raster processing:** DEM creation, slope derivation via finite differences, GeoTIFF I/O with embedded CRS and metadata tags
- **Vector processing:** Line buffering, polygon containment checks, distance-to-feature computation
- **CRS management:** WGS84 (EPSG:4326) for raster storage, UTM Zone 13N (EPSG:32613) for metric distance operations
- **Raster ↔ Vector integration:** Vector exclusion zones rasterized onto the analysis grid; vector features used to generate distance rasters
- **Multi-criteria analysis:** AHP-style weighted overlay with normalized 0–1 scoring
- **Sensitivity analysis:** ±10% weight perturbation with proportional redistribution to test model stability
