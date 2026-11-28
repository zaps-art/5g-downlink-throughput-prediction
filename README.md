# Predicting 5G Downlink Throughput from Radio and Context Measurements

A reproducible, leakage-safe supervised-regression study of the Irish 5G production-network dataset. We model the downlink rate from client-side radio KPIs and session context, compare linear, tree, forest and boosting models under **trace-grouped** cross-validation, and evaluate once on held-out drives. The headline finding is methodological and practical: a random row split reports R² ≈ 0.68 against 0.25 for an honest grouped split, and on unseen traces a two-line application × mobility mean matches or beats every model that uses the radio KPIs. The selected five-feature context model is therefore the deployable choice, not the most complex one.

## Data and licence

Source: [UCC 5G dataset](https://github.com/uccmisl/5Gdataset) ([Zenodo record](https://zenodo.org/record/3751194)), collected with G-NetTrack Pro on a major Irish operator. The dataset repository is licensed **GPLv3**; this project analyses a local copy under `data/raw/` and never modifies it. 83 sessions (188,711 one-second rows, 26 columns) become 127,177 active-download samples after idle zeros are removed; 66 traces train, 17 are held out. Please cite the MMSys 2020 paper below.

## Dataset setup

The original dataset is not included in this repository.

1. Download the dataset from the [UCC 5G Dataset repository](https://github.com/uccmisl/5Gdataset).
2. Place the original CSV files under `data/raw/`, preserving the expected directory structure.
3. Install the required Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the reproduction pipeline:

   ```bash
   python -m scripts.run_all
   ```

**Note:** The raw dataset is excluded from this repository. Please consult the original dataset repository and its licence before downloading or redistributing the data.

## Reproduce

```bash
pip install -r requirements.txt
python -m scripts.run_all          # rebuild data, execute 01–04, build report + deck
python -m scripts.build_report     # regenerate only report.docx / slides.pptx
```

`scripts/run_all.py --skip-nb` regenerates the data and report from the saved tables without re-running the (slow) modelling notebook. Notebooks can also be executed individually with `python -m nbconvert --to notebook --execute --inplace notebooks/03_modeling.ipynb`.

## Results

| Model | Features | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---:|---:|---:|---:|---:|
| Dummy (mean) | 0 | — | 50.46 | 24.83 | -0.027 |
| Condition mean | 2 | — | 40.92 | 20.71 | +0.325 |
| Linear (full) | 33 | — | 43.69 | 22.24 | +0.230 |
| LightGBM Tweedie (tuned) | 33 | 34.22 | 50.04 | 19.98 | -0.010 |
| **HistGB (context only)** (selected) | 5 | 36.86 | 41.15 | 19.99 | +0.317 |

RMSE/MAE in Mbit/s. Intervals and per-trace errors are in `reports/tables/final_test_metrics.csv` and `per_trace_test.csv`; one held-out static-download session supplies 79% of the pooled squared error, so the point estimate is unstable at n = 17.

## Two key figures

**Leakage diagnostic** — neighbouring seconds from the same drive turn a random split into memorisation:

![Random vs grouped split neighbours](reports/figures/fig_leakage_neighbours.png)

**Held-out predictions** — the model compresses the high-throughput tail:

![Predicted vs actual on held-out traces](reports/figures/fig_pred_vs_actual.png)

## Repository map

```text
data/raw/                       read-only source CSVs (not committed)
data/interim/                   cleaned tables + frozen 66/17 trace split
notebooks/01_audit_eda.ipynb    raw-data audit and EDA figures
notebooks/02_cleaning_features.ipynb  cleaning, causal features, split
notebooks/03_modeling.ipynb     baselines, grouped CV, ablation, tuning, selection
notebooks/04_evaluation_report.ipynb  held-out evaluation and interpretation
src/load.py                     loading, cleaning rules, cleaning log
src/features.py                 feature families and causal transforms
src/pipeline.py                 sklearn preprocessing + estimator pipelines
src/evaluate.py                 metrics, trace bootstrap, segmentation, plots
scripts/build_notebooks.py      render notebooks from the .py sources
scripts/run_all.py              end-to-end reproduction
scripts/build_report.py         DOCX report + 10-slide PPTX
reports/tables/                 every result table used by the report
reports/figures/                EDA, model and interpretation figures
reports/report.docx             main report
reports/slides.pptx             10-slide deck
```

## Limitations

- Single operator, single country, one device class; not a universal 5G model.
- Client-side measurements only: no cell load, scheduling, MIMO rank, bandwidth part or backhaul, which dominate the instantaneous rate.
- Streaming is application-limited, so the target is not always the channel capacity.
- 17 held-out traces: pooled RMSE/R² are dominated by one session; per-trace metrics are the honest unit of reporting.
- Cell identity and GPS are excluded because they risk memorising routes, so generalisation to new routes is not measured.
- The radio KPIs are LTE-centric; in non-standalone 5G the NR leg can deliver high throughput while the LTE anchor's KPIs look ordinary.

## Citation

Raca, D., Leahy, D., Sreenan, C. J., & Quinlan, J. J. (2020). Beyond Throughput, the Next Generation: A 5G Dataset with Channel and Context Metrics. *ACM MMSys 2020*. doi:10.1145/3339825.3394938.

```bibtex
@inproceedings{raca2020beyond,
  title={Beyond Throughput, the Next Generation: A 5G Dataset with Channel and Context Metrics},
  author={Raca, D. and Leahy, D. and Sreenan, C. J. and Quinlan, J. J.},
  booktitle={Proceedings of the 11th ACM International Conference on Multimedia Systems},
  year={2020},
  doi={10.1145/3339825.3394938}
}
```
