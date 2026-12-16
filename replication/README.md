# Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models

This folder contains the R code for the simulation studies in Section 6 and the two cancer survival analyses in Section 7. We use [SSTL 1.6.1](https://github.com/andyljk/SSTL/tree/31770f2b0a3cd900740fa4d2ca7b7359f5a6d28c) throughout. Some of the original simulations used an earlier version of the package, so the numerical results may differ slightly.

## Running one example

To try the method, we suggest starting with one replicate of the linear regression simulation in Table 1. Clone or download the SSTL repository, open a terminal in its `replication/` folder and run

```sh
Rscript 00_install_packages.R sstl
cd Simulations/Section_6_2_Method_Comparison/01_Linear_Regression
Rscript run.R 1 1 nlp
Rscript summarize.R
```

This fits SSTL with the nonlocal slab using 2 and 8 source studies. The two rows in `summary.tsv` correspond to these two settings. The last column gives the number of replicates. For Table 1, we average over 100 replicates.

The first two arguments to `run.R` give the first and last replicate to run, inclusive. The third specifies the method. For example, `Rscript run.R 2 100 nlp` completes the remaining 99 replicates for the same slab. The full simulations are computationally intensive. Ranges that do not overlap can be run separately.

## Installing the packages

We tested the code with R 4.5. The SSTL package and several competing methods require a C++17 compiler. Run `Rscript 00_install_packages.R` from the top folder to install the R packages for all analyses. To install only the packages for a given analysis, add one argument to the command.

| Argument | Packages to install |
| --- | --- |
| `sstl` | SSTL, simulation data generation and plotting |
| `comparisons` | The above and the other methods in Section 6.2 |
| `ovarian` | Ovarian cancer analysis, including the Bioconductor data package |
| `tcga` | TCGA analysis, including TCGAretriever |

**TransSurv** is the only method that also requires Python. We include the R and Python scripts for fitting the model. The authors distribute their solver separately. Download [tc_cox](https://anonymous.4open.science/r/tc_cox-E316/) from the link in [Qu et al. (2026)](https://doi.org/10.1093/bib/bbag532). From the downloaded folder containing `pyproject.toml`, run `python3 -m pip install .` in a Python 3.10 or later environment. Run the R scripts in the same environment. If needed, set `SSTL_PYTHON` to the full path of that Python executable. You can run the other methods without Python.

The `comparisons` and `all` options also download the original [CONCERT](https://github.com/RuqianZhang/CONCERT/tree/fea55703c39655a196d3aa5296d1851f0fd53547) and [Trans-Lasso](https://github.com/saili0103/TransLasso/tree/285009edf3e638567474108f823adcc1dc6c7c4a) source files into `Simulations/common/competing_methods/`. Run the installer from `replication/` before using those methods.

## Simulation studies

Change to the folder for the analysis of interest. Run `Rscript run.R` without arguments for all methods and replicates, followed by `Rscript summarize.R`. Each fit writes a separate file in `results/`. Repeating a fit replaces that file. The summary uses all available results in that folder, so check the replicate counts before comparing with the paper.

| Manuscript | Folder under `Simulations/` | Setting |
| --- | --- | --- |
| Figure 2 and Figure S3 | `Section_6_1_Slab_Comparison` | Gaussian regression with 10 sources and 5, 10 or 20 active coefficients |
| Table 1A | `Section_6_2_Method_Comparison/01_Linear_Regression` | Normal errors |
| Table 1B | `Section_6_2_Method_Comparison/02_Survival_Analysis` | Weibull AFT model with 30% right censoring |
| Figure S4 | `Section_6_2_Method_Comparison/03_High_Dimensional` | 1,000 covariates and 15 active coefficients |
| Table S1 | `Section_6_2_Method_Comparison/04_Robust_Regression` | Run each of `Student_t`, `Contaminated_Normal` and `Skew_t` for panels A, B and C |
| Table S2 | `Section_6_2_Method_Comparison/05_Logistic_Regression` | Binary outcomes |
| Table S3 | `Section_6_2_Method_Comparison/06_Poisson_Regression` | Count outcomes with covariates truncated at ±0.5 |
| Table S4 | `Section_6_2_Method_Comparison/07_Quantile_Regression` | Run each of `tau_025`, `tau_050` and `tau_075` for the three quantiles |
| Figure S1 | `Supplementary/Empirical_Bayes` | Run `Rscript 01_lambda_paths.R` before `run.R` and `summarize.R` |

We use the same simulated datasets across methods within each setting. The random number streams start from seed 714. The scripts in `common/` generate the data and compute the operating characteristics. Each `run.R` lists the available methods. The three SSTL slabs are denoted by `exp`, `nlp` and `poly`. In Section 6.1, `TO` and `pool` denote the target-only and pooled analyses. We vary the number of homogeneous sources from 0 to 10. Each heterogeneous source differs from the target on 60% of the active coordinates and on a subset of the inactive coordinates.

For the comparisons in Section 6.2, half of the sources share the target coefficients. In the 500-dimensional setting the remaining sources share the first five active coefficients, with the coefficients on positions 6 through 25 drawn separately. For the censored data, we increase the sample sizes to obtain approximately 100 events in the target and 200 events per source. The higher-dimensional design is given in its own `data_generation.R`.

The summaries report the mean relative squared error (MRSE), Brier score and F1 score where applicable. `Brier100` is 100 times the Brier score. For coverage, interval length and interval score, the suffixes 1 and 0 refer to the active and inactive coefficients. A missing interval summary indicates that the method does not provide intervals. The figure scripts also produce PDFs. Panel (c) of Figures 2 and S3 requires the `nlp` fits with five homogeneous sources.

**Interpretation of Table S4.** For quantile regression the scripts use the default initialization and average over all available replicates. At $K=8$ and $\tau=0.25$ or $0.75$, the reported SSTL nlp fits used the true target and bias supports for initialization, with $v_j=\psi+0.1$ and active slab values of $+0.5$. After inspecting the results, we excluded 14 and 7 replicates, respectively, in which at least one active target coefficient had a $[0,0]$ interval under SSTL nlp. The scripts therefore give the full simulation results and will differ from those entries.

## Real data analyses

Run the numbered scripts from `Real_Data_Analysis/Ovarian` or `Real_Data_Analysis/TCGA`. For example, to run the SSTL analysis for one ovarian cancer study, use

```sh
Rscript 01_prepare_data.R
Rscript 02_run_SSTL.R GSE14764_eset
Rscript 06_summarize_results.R
```

The preparation step is needed only once per dataset. It writes the inputs to `Prepared_Data/`. The ovarian cancer script uses `curatedOvarianData`. The TCGA script retrieves expression and survival data from cBioPortal and requires an internet connection. No patient data are included in the archive.

To obtain all five columns of methods in Table 2, run scripts 02 through 05 without arguments and then run script 06. Script 03 fits both the target-only Lasso-AFT and Trans-AFT models. Scripts 04 and 05 fit Transfer Cox and TransSurv. Each script accepts target study names as arguments, e.g., `Rscript 02_run_SSTL.R BLCA KIRC` in the TCGA folder. The file `Table_2.tsv` reports the mean and standard deviation of the integrated Brier score and C-index across the five validation folds.

We use each of the nine ovarian studies in turn as the target. For TCGA, we report results for BLCA, HNSC, KIRC, LUAD and THCA. The source pool also includes LAML, SARC, STAD and UCEC. Each target analysis uses the other eight cohorts as sources.

**Interpretation of Table 2.** We fit the Weibull AFT model with the nonlocal slab for every target. The table in the manuscript allows the outcome model and slab to vary by target, so some SSTL entries will differ. All methods here use the same target folds. The code also corrects the indexing of censoring weights for times before the first training observation, which can change the integrated Brier scores.

As in the original analyses, we screen the genes once using the full target study and then fit the models by five-fold cross-validation. The reported performance is conditional on this screening step. Using the validation outcomes in screening can make the estimated prediction performance optimistic.
