# battery-gnn-fault-localization

Graph neural network for cell and sensor fault localization in EV battery packs
with interleaved voltage measurement. The repository contains the pack
simulator, the proposed heterogeneous message-passing model, the baselines and
the scripts that reproduce every table of the paper.

> R. Altın, "Message-passing graph learning for fault localization in electric
> vehicle battery packs with interleaved voltage measurement", submitted to *Journal of Electrical
> Engineering*, 2026.

## Contents

| File | Purpose |
|---|---|
| `gnn_battery_v3.py` | Pack simulator (series/parallel configurations, standard and interleaved sensing), features, proposed GNN, node-wise MLP, flat MLP, rule-based baseline, training, split conformal prediction |
| `gnn_battery_v4.py` | Imports v3 unchanged; adds the parameter-matched GCN baseline, multi-seed evaluation, robustness settings, per-fault-type metrics and the CPU benchmark |
| `gnn_battery_real.py` | Evaluation on real EV field data (Li et al., 2026), including the correlation-based method of Kang et al. (2019) |

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

A GPU is optional. All experiments also run on a CPU (the field-data experiment
takes a few minutes per model; Google Colab is sufficient).

## Simulation experiments

```bash
# interleaved measurement, trained on 12S1P, tested on all configurations, 3 seeds
python gnn_battery_v4.py --layout interleaved --tag int

# standard measurement (one sensor per block)
python gnn_battery_v4.py --layout standard --tag std
```

Each run writes a text summary and CSV/JSON result files whose names end with
the given `--tag`. Add `--quick` for a short pipeline check.

## Real EV field data

The data are published by Li et al. (Energy Storage Materials, 2026,
doi:10.1016/j.ensm.2026.105638) under CC BY 4.0 and are **not** redistributed
here.

1. Download `Data__Code.rar` from Zenodo: https://doi.org/10.5281/zenodo.23980122
2. Extract it (7-Zip on Windows, `unrar x Data__Code.rar` on Linux). This creates
   the folder `Data & Code/` with `Data/` and `Label/`.
3. Run

```bash
python gnn_battery_real.py --data "Data & Code" --inject_frac 1.0 --tag real_inj1
python gnn_battery_real.py --data "Data & Code" --inject_frac 0.5 --tag real
```

The script uses the snapshots with at most one faulty cell, builds the
interleaved (or standard) sensor readings from the measured cell voltages,
adds constant sensor offsets of 5–20 mV to copies of fault-free snapshots, and
evaluates the rule-based method, the method of Kang et al. (2019), the node-wise
MLP, the GCN and the proposed model over three seeds with a stratified
contiguous 55/15/15/15 split. Results are written to `summary_<tag>.txt`,
`tables_<tag>.csv` and `results_<tag>.json`.

## Citation

If you use this code, please cite the paper above and the archived software
release (Zenodo DOI given on the repository page).

## License

MIT, see `LICENSE`. The field data remain under the license of their authors.
