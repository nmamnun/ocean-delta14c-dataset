# ocean-delta14c-dataset

Python scripts and Jupyter notebooks used to compile the dataset and generate figures for Mamnun et al. (in prep), *A Comprehensive Global Ocean Radiocarbon Dataset (1700–2024) for Climate Applications*, to be submitted to [Earth System Science Data (ESSD)](https://www.earth-system-science-data.net/).

The compilation has two products: **ship-based DIC Δ¹⁴C** and **biogenic-carbonate Δ¹⁴C**. Run the individual source notebooks first; then the compilation notebooks.

## Setup

```bash
git clone https://github.com/nmamnun/ocean-delta14c-dataset.git
cd ocean-delta14c-dataset
conda env create -f environment.yml
conda activate ocean-delta14c
```

Work from `Notebooks/`. Shared helpers live in `PYTHON_FUNCTIONS/`. Processed CSVs and figures are written locally (`Data/processed/`, `Figures/`) and are not stored in git.

## Ship-based DIC Δ¹⁴C

1. Per-study literature notebooks (`*_et_al_*.ipynb`, Nydal, Graven historical, Drake Passage, Graven 740H, and related exports).
2. `glodap2_radiocarbon.ipynb` and `glodap3_radiocarbon.ipynb` (GLODAP master files are downloaded if missing).
3. `cchdo_radiocarbon_not_in_glodap2.ipynb` and `cchdo_radiocarbon_not_in_glodap3.ipynb`.
4. For the GLODAP3-era product: `glodap2_radiocarbon_not_in_glodap3.ipynb`, then `glodap_radiocarbon.ipynb`.
5. `castrillejo_radiocarbon.ipynb`.
6. `compile_delc14_literature.ipynb`.
7. `compile_ship_dic_delta14c.ipynb`.

## Biogenic-carbonate Δ¹⁴C

1. Per-record notebooks that write or update `.dat` files in `Data/raw/biogenic_carbonate/` (most archives are already in the repository).
2. Primary QC notebooks, which sync raw archives into `Data/processed/biogenic_carbonate/`: `biogenic_carbonate_coral_qc.ipynb`, `biogenic_carbonate_bivalve_qc.ipynb`, `biogenic_carbonate_gastropod_qc.ipynb`, `biogenic_carbonate_sclerosponge_qc.ipynb`.
3. `compile_delc14_biogenic_carbonate.ipynb`.

## Figures

After both compilations: `essd_manuscript_figure_1.ipynb` … `essd_manuscript_figure_6.ipynb`.
