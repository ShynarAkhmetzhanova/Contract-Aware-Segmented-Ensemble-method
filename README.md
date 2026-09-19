# Monthly volume forecasting for a medical waste collection portfolio

This package holds the anonymised operational data, the analysis code and the computed results for a study of monthly waste volume forecasting at the level of the individual service contract.

An operator only collects waste from the institutions it currently has a contract with, and that set of institutions changes every month. The code therefore estimates contract survival separately and sums survival-weighted contract forecasts to get the city and company totals, instead of extrapolating the company total directly.

---

## 1. Data

The records cover 1,560 service contracts in 13 cities over 47 months, from January 2022 to November 2025. Six cities with continuous observation form the main sample and hold 1,179 contracts. Two further cities are kept aside for an external check.

| File | Contents |
|---|---|
| `data/panel_anonymised.csv` | contract-month panel: `contract_id`, `city`, `sample`, `date`, `kg`, `term_end` |
| `data/contract_meta.csv` | one row per contract: observation window, stated expiry, sample membership |
| `data/city_monthly.csv` | monthly total mass by city |
| `data/company_monthly.csv` | monthly company aggregate with its observation mask |

`sample` takes the values `main`, `holdout` and `excluded`. Masses are in kilograms, rounded to the gram. `term_end` is the stated contract expiry.

### What is not included

Contracts carry opaque sequential keys (`C0001`, `C0002` and so on). Client names, business identification numbers, the contracting entity and the monetary fields (payments, unit prices, contracted sums, contracted volumes) have been removed. The analysis does not read any of those fields, which can be confirmed by searching the code for them.

The source workbooks are not distributed, so `01_parse_workbooks.py` and `02_build_panel.py` will not run. They are included so that the parsing and panel-construction rules can be inspected. `00_build_inputs.py` replaces them and rebuilds the two intermediate files that the analysis needs.

### Notes on the data

A stated expiry could not be extracted for 6.8% of contracts, which is 4.2% of contract-origin pairs. The code sets the expiry indicator to zero for those. The effect is small. Re-estimating the hazard without that feature at all moves the single-period survival probability by 0.002 on average and by 0.041 at most, with a correlation of 0.9998.

Among contract-months with a non-zero mass in the main sample, 85.4% also carry a recorded payment. Payment is not used anywhere in the analysis.

---

## 2. Code

| Stage | Script | Output |
|---|---|---|
| parse source workbooks | `01_parse_workbooks.py` | *(reference only, inputs withheld)* |
| build the panel | `02_build_panel.py` | *(reference only)* |
| rebuild analysis inputs | `00_build_inputs.py` | `wide_kg.csv`, `meta.csv` |
| base forecasts | `pass1.py` | `base_agg.csv`, `base_node.csv`, `state.pkl` |
| assembly and weighting | `pass2.py` | `res_agg.csv`, `res_node.csv`, `weights_log.csv` |
| benchmarks | `evaluate.py`, `revision.py` | `res_agg_full.csv`, `res_baselines.csv` |
| new-business term | `nu_variants.py` | `res_nu.csv` |
| final configuration | `revision3.py` | **`res_agg_v2.csv`** |
| held-out cities | `holdout.py` | `res_holdout.csv` |
| hyperparameter sensitivity | `sensitivity.py` | `tab_sensitivity.csv` |
| intervals and tests | `evaluate2.py` | `tab_pi.csv`, `tab_seg.csv`, `tab_theta.csv`, `tab_dm*.csv` |
| bootstrap intervals | `bootstrap.py` | `tab_boot_*.csv` |
| look-ahead verification | `test_leakage.py` | console report |
| accuracy and decomposition plots | `plot_results.py` | `figure_accuracy.*`, `figure_decomposition.*` |

Most of the method sits in two modules. `ksia.py` has the discrete-time survival hazard, the minimum-variance combination with covariance and James–Stein shrinkage, the MinT reconciliation, the conformal quantiles and the CUSUM break detector. `fastmodels.py` has the base model pool: simple exponential smoothing, damped Holt, Theta, decomposition plus smoothing, Croston, the Syntetos–Boylan approximation, TSB, ADIDA and the naive family.

The output labels refer to layers. **L0** is contract survival, **L1** demand-pattern segmentation, **L2** the class-specific model pool, **L3** minimum-variance combination, **L4** hierarchical reconciliation and **L5** conformal intervals. The recommended configuration is L0 to L3 with bottom-up aggregation and appears in the column `core_v2`. The column `ksia` is the full configuration, reconciliation included.

---

## 3. Running it

```bash
cd code
python3 00_build_inputs.py
python3 pass1.py
python3 pass2.py
python3 evaluate.py && python3 revision.py && python3 nu_variants.py
python3 revision3.py
python3 holdout.py && python3 evaluate2.py && python3 bootstrap.py
python3 test_leakage.py
```

`evaluate.py`, `revision.py` and `nu_variants.py` can be run in any order among themselves, but all three have to finish before `revision3.py`, which reads what they write.

`pass1.py` takes about fifteen seconds and the whole chain a few minutes on one core. `sensitivity.py` is the exception. It re-runs the entire pipeline under eight hyperparameter settings and takes much longer.

### Verification

Running the chain above on the anonymised data reproduces the contents of `results/`. Over nine forecast series and four horizons the largest relative deviation from the `results/res_agg_v2.csv` supplied here is 1.8 × 10⁻⁸. That comes from rounding the released masses to the gram. All values agree to four decimal places.

`test_leakage.py` checks that no layer uses information from beyond the forecast origin. At an origin covering 381 contracts it replaces every value at or after the origin with random draws, then confirms that the segmentation classes, hazard coefficients and base forecasts come out unchanged. As a control it computes the same classes over the full history, which changes them for 276 of the 381 contracts. The test therefore does pick up leakage when leakage is present.

---

## 4. A warning about sensitivity.py

`sensitivity.py` re-runs `pass1.py` and `pass2.py` under altered hyperparameters and **overwrites `res_agg.csv` and `res_node.csv`** while it does so. It restores the baseline when it finishes, but an interrupted run leaves those two files holding the last hyperparameter setting. To regenerate the baseline:

```bash
env -u ADI_CUT -u CV2_CUT -u ALPHA_INT -u NOSEG -u TAU python3 pass1.py && python3 pass2.py
```

---

## 5. Environment

Python 3.11 with numpy, pandas, scipy and matplotlib. The code was run on numpy 1.26 with pandas 2.2 and on numpy 2.4 with pandas 3.0, and gives the same results on both. No GPU and no network access are needed.

---

## 6. Terms of use

The data are released so that the results computed from them can be verified. Redistribution is not permitted, nor is any attempt to re-identify the contracts or the institutions behind them.
