# Dynamic Hypergraph Vegetation Layout Optimization

This repository contains the working code, data tables, and manuscript figures for a study on dynamic-hypergraph-informed vegetation layout optimization around buildings.

The workflow links candidate tree layouts, EnergyPlus annual simulations, annual-smoothed ray-tracing features, dynamic hypergraph feature aggregation, LightGBM surrogate modeling, Pareto screening, and EnergyPlus re-simulation of representative optimized layouts.

## Repository Structure

- `src/`: Python scripts for building localization, layout sampling, EnergyPlus automation, ray-tracing feature construction, surrogate modeling, optimization, figure generation, and manuscript updates.
- `data/`: prototype inputs, processed layout/candidate tables, weather file, hypergraph data, and selected sensitivity-analysis inputs.
- `outputs/figures/`: manuscript-ready PNG/SVG/PDF figures.
- `outputs/tables/`: result tables, diagnostics, and source data for figures.
- `outputs/reports/`: text summaries and manuscript-update notes.
- `environment_veg_energy.yml`: Python environment specification.

## Large Generated Files

Large TIFF exports, bulk EnergyPlus run artifacts, generated IDF batches, candidate-pool feature tables, and trained local model binaries are intentionally excluded from Git tracking. These files remain available locally and should be archived separately or tracked with Git LFS if full reproducibility archives are required.

## Main Research Objects

- Nanjing-localized DOE/PNNL Medium Office prototype
- Candidate tree positions around all facades with corner-aware layouts
- Dynamic tree-window/facade-zone-time hypergraph features
- Annual-smoothed overlap-aware ray-tracing solar-blocking features
- Multi-objective optimization for total HVAC energy, peak cooling load, heating penalty, and tree-number trade-offs

