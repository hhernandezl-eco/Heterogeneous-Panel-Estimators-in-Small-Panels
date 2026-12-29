# Heterogeneous-Panel Estimators in Small Regional Macro Panels

Replication package for the article *Heterogeneous-Panel Estimators in Small Regional Macro Panels: Monte-Carlo Evidence and an Application to Digital Adoption and Income in Latin America* (H. Hernández-Lasso), revised version (second round of revisions, *Econometrics*, MDPI).

The package regenerates every number, table and figure of the article and of its Supplementary Materials from the raw data and the simulation draws. The manuscript itself is not included in the repository.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.9+; R >= 4.2 with plm and cointReg only for the external cross-check
python code/run_all.py                   # data -> panel -> diagnostics -> estimation -> calibration -> Monte-Carlo summaries -> validation (cached draws)
python code/run_all.py --download        # also refresh the raw data (World Bank WDI, WDI archives, UNDP)
python code/run_all.py --montecarlo      # also re-run every Monte-Carlo experiment and the size/power study (several hours on 12 cores)
Rscript validation/check_r.R             # external cross-check in R (run from validation/), then python validation/compare_external.py
```

`output/tables/macros.tex` (every number quoted in the text) is rebuilt from scratch on each run.

## Layout

| Folder | Content |
|---|---|
| `data/raw/` | Raw files exactly as downloaded: World Development Indicators (World Bank API), four earlier WDI releases of the Internet-use series (WDI Database Archives, 2018-2024) and the UNDP Human Development Report 2025 time series; `download_metadata.json` documents the vintages. |
| `data/processed/` | Analysis panels: 17 countries x 24 years (2000-2023) without imputation, an extended panel (adds Nicaragua) and the full wide file. |
| `code/` | Empirical pipeline `01_download_data.py` ... `09_accounting.py`; `01b_download_vintages.py` (WDI archives); `10_montecarlo.py` and `mc_summary.py` (Monte-Carlo experiments and summaries); `11_cce_anatomy.py` (retention ratio of the CCE projection); `12_calibration.py` (logistic diffusion curves, moments of the adoption share, revisions across releases, corrected reliability arithmetic, simulated method of moments); `13_pmg_weakid.py` (PMG inference as adjustment speeds approach zero); `14_inference_checks.py` (residual cross-sectional dependence of every fitted model); `15_pooled_targets.py` (pooled targets of CCE-P, IFE and the CupFM-type estimator); `16_reliability_check.py` (simulation check of the reliability formula when the CCE averages contain measurement error); `lib/econ.py` (estimators and tests); `lib/dgp.py` (all data-generating processes); `run_all.py`. |
| `output/mc_r1/` | Cached Monte-Carlo draws, one file per experiment and cell (`<experiment>__<cell>.npz`) with the blocks `base` (nine estimators), `extra` (dynamic augmentations), `rev` (IFE, CupFM-type, CCE with known factors, half-panel jackknife CCE), `pmg` (convergence diagnostics), `info` (equal-weight and pooled targets) and `mom` (moments of the simulated adoption share); `power_pvalues.npz` (size/power study). |
| `output/tables/`, `output/figures/` | LaTeX tables, `macros.tex`, `calibration.json` and vector figures. |
| `tests/` | `validate_code.py` (internal validation), `export_validation.py`, `power_cointegration.py` (size, size-adjusted power and CIPS power), `check_references.py` (checks every DOI of the bibliography against Crossref). |
| `validation/` | External cross-check against R (`plm`, `cointReg`, and independent R implementations of PMG, CS-DL and interactive effects) and Stata scripts (`xtpmg`, `xtdcce2`, `xtwest`); see `validation/README.md`. |

## What the code does

* **Empirical case.** Digital adoption (share of the population using the Internet) and GDP per capita in 17 Latin American countries, 2000-2023: cross-sectional dependence, CIPS with simulated critical values, slope homogeneity, Kao / Pedroni-type (independent-random-walk and dependence-robust calibrations) / Westerlund cointegration tests, static benchmarks, FMOLS, DOLS, PMG (maximised from 106 starting values with first- and second-order condition checks, admissible version with phi_i <= 0, likelihood profile), MG, CCE-MG/P, CS-DL, interactive fixed effects, CupFM-type, half-panel jackknife CCE, first-difference models, local projections (LP-IV multiplier, sample by horizon and common-sample check), Dumitrescu-Hurlin causality, robustness (within-country standard-deviation units, common sample for the three digital measures) and an instrumental-variable exercise. Inference with 17 clusters uses wild-cluster bootstrap (Webb weights) and t(G-1) p-values; residual cross-sectional dependence of every model is reported.
* **Calibration.** Country-by-country logistic diffusion curves; the deviations of the simulated share from its logistic path are chosen by simulated method of moments to match the data; measurement-error designs are moment-matched; revisions across WDI releases provide an external anchor for the size of the error.
* **Monte-Carlo study.** N = 17 (and 10, 15, 25, 40), T in {20, 24, 30, 50, 100}, 2,000 replications at T = 24 and 1,000 otherwise, a bounded adoption share calibrated to the data. Fourteen designs (S1N, S1, S1U, S1L, S2, S3, S1H, S2H, S1C, S1F, S1M, S1P, S1R, S4), diffusion scaled with T, exposure to common factors, a measurement-error grid, reverse causality and a structured 48-cell factorial grid (built after the empirical results were known; every cell is in `output/tables/mc_grid_results.csv`). Performance is reported against the population mean, the equal-weight mean of the country slopes and the pooled target, together with the share of successful replications of every estimator and the PMG convergence diagnostics.
* **Validation.** Independent re-implementations, correctly specified designs, and an external cross-check in R (CCE-MG, CCE-P, TWFE, DOLS-GM (0,0), CS-DL, interactive effects and PMG coincide to four decimals; FMOLS-GM within 0.009).

## Reproducibility notes

* All random draws use `numpy.random.SeedSequence` keyed by replication, T and N (common random numbers across designs), so results do not depend on the number of processes.
* The PMG estimate is the highest maximum found from many starting values among solutions that satisfy the first- and second-order conditions; with a multimodal likelihood no finite search guarantees the global maximum. The highest maximum of the baseline (log-likelihood 1662.304, Internet slope 0.565) is reproduced with every seed and platform tried; the list of lower maxima in `tab_pmg_modes.tex` can differ slightly across platforms (on one computer, 101 instead of 100 runs converge and a seventh, degenerate maximum with a nearly singular Hessian is found).
* Since the second round of revisions, `08_robustness.py` maximises PMG from the same 106 starting values as the baseline (306 in the two subregional samples). With the six standard starting values used before, the search stopped at a lower local maximum in the sample ending in 2019, with mobile subscriptions, in the South American sample and in the sample without Panama.
* The Stata cross-check scripts are provided but were not run (no valid licence at the time).
* The draws of the original submission (folder `output/mc/`, removed in this version) can be recovered from the first commit of the repository.

## Data sources

World Bank, World Development Indicators and WDI Database Archives (Indicators API); UNDP, Human Development Report 2025, composite indices time series (mean years of schooling).
