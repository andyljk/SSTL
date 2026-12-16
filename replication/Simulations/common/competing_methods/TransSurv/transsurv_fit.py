"""TransSurv (Qu, Zhang, Nathanson, Fang, Li & Wang 2026, Briefings in Bioinformatics, bbag532).

Pipeline of the paper (main-text Methods; SI Section 1 Algorithm 1; SI Sections 7.2-7.3) on top of
the authors' released solver tc_cox (src/tc_cox, used unmodified):
  1. standardize covariates within cohort (SI 7.2 Remark 5);
  2. pilot joint target-centered Cox fit over the target and all K candidate sources (SI
     Algorithm 1) with the penalties of the authors' own screening simulation (_one_rep_S3 in
     tc_cox): lambda_omega = sqrt(log p / (n0 K)), lambda_delta_k = 0.15 sqrt(log p / n_k)
     (at the bare theoretical rates every fitted contrast is exactly zero on our data, which makes
     the ranking uninformative); D_k = ||delta_k||_1; event gate I_k >= 0.05 (tc_cox default
     min_event_frac); rank sources by D_k, ties broken in a random order (never by source index);
  3. 5-fold cross-validation on the target (Harrell C-index of the held-out fold, SI 7.3):
     for retained count m = 1, 2, ... along the ranking, pick (c_omega, c_delta) from the
     multiplier grid {0.01, ..., 300} (SI 7.3) applied to the theoretical rates of SI Section 6
     (lambda_omega = c_omega sqrt(log p / (n0 + nA)), lambda_delta_k = c_delta sqrt(log p / n_k),
     nA = total sample size of the retained sources); increase m only while
     the best CV C-index improves;
  4. refit on the full target and the m retained sources with the chosen multipliers.
Usage: python transsurv_fit.py <dir>; <dir> holds dims.txt and x<k>.bin / t<k>.bin / e<k>.bin
(float64, X column-major) for cohort k = 0 (target), 1..K (sources). Writes omega.bin (target
log hazard ratios on the original covariate scale) and info.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "tc_cox" / "src"))
from tc_cox import TLConfig, harrell_cindex, solve_tl_cox, warmup_numba  # noqa: E402

GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
NFOLD = 5
MIN_EVENT_FRAC = 0.05

t_start = time.time()
d = Path(sys.argv[1])
dims = np.loadtxt(d / "dims.txt", dtype=int, ndmin=2)
cohorts, sd0 = [], None
for k, (n, p) in enumerate(dims):
    X = np.fromfile(d / f"x{k}.bin", dtype=np.float64).reshape((p, n)).T
    sd = X.std(axis=0)
    if k == 0:
        sd0 = sd
    cohorts.append({"X": np.ascontiguousarray((X - X.mean(axis=0)) / sd),
                    "time": np.fromfile(d / f"t{k}.bin", dtype=np.float64),
                    "event": np.fromfile(d / f"e{k}.bin", dtype=np.float64).astype(np.int8)})
K = len(cohorts) - 1
p = cohorts[0]["X"].shape[1]
n_k = np.array([len(c["time"]) for c in cohorts[1:]], dtype=float)
logp = np.log(p)
warmup_numba()

# Pilot fit and ranking (SI Algorithm 1; penalties as in tc_cox._impl._one_rep_S3)
_, deltas_pilot, _ = solve_tl_cox(cohorts, TLConfig(lam_beta=np.sqrt(logp / (len(cohorts[0]["time"]) * K)),
                                                    lam_delta_k=0.15 * np.sqrt(logp / n_k)))
D = np.array([np.abs(dk).sum() for dk in deltas_pilot])
ev = np.array([c["event"].mean() for c in cohorts[1:]])
perm = np.random.default_rng(2).permutation(K)
ranking = [int(perm[i]) for i in np.argsort(D[perm], kind="mergesort") if ev[perm[i]] >= MIN_EVENT_FRAC]

# Target folds, built once so that tc_cox's per-array risk-set cache stays valid
n0 = len(cohorts[0]["time"])
fold_id = np.random.default_rng(1).permutation(n0) % NFOLD
folds = []
for f in range(NFOLD):
    tr, te = fold_id != f, fold_id == f
    folds.append(({"X": np.ascontiguousarray(cohorts[0]["X"][tr]), "time": cohorts[0]["time"][tr],
                   "event": cohorts[0]["event"][tr]},
                  (cohorts[0]["X"][te], cohorts[0]["time"][te], cohorts[0]["event"][te])))

cv_rows = []
best = None
for m in range(1, len(ranking) + 1):
    keep = ranking[:m]
    nA = n_k[keep].sum()
    best_m = None
    for cw in GRID:
        for cd in GRID:
            cidx = []
            for tgt, (Xte, tte, ete) in folds:
                lam_w = cw * np.sqrt(logp / (len(tgt["time"]) + nA))
                beta, _, _ = solve_tl_cox([tgt] + [cohorts[k + 1] for k in keep],
                                          TLConfig(lam_beta=lam_w, lam_delta_k=cd * np.sqrt(logp / n_k[keep])))
                cidx.append(harrell_cindex(tte, ete, Xte @ beta))
            row = {"m": m, "c_omega": cw, "c_delta": cd, "cv_cindex": float(np.nanmean(cidx))}
            cv_rows.append(row)
            # ties go to the larger (sparser) penalties: GRID is increasing, so use >=
            if best_m is None or row["cv_cindex"] >= best_m["cv_cindex"]:
                best_m = row
    print(f"m={m} sources={[k + 1 for k in keep]} best={best_m} elapsed={time.time() - t_start:.0f}s", flush=True)
    if best is not None and best_m["cv_cindex"] <= best["cv_cindex"]:
        break
    best = best_m

keep = ranking[:best["m"]]
nA = n_k[keep].sum()
omega, deltas, fit_info = solve_tl_cox([cohorts[0]] + [cohorts[k + 1] for k in keep],
                                       TLConfig(lam_beta=best["c_omega"] * np.sqrt(logp / (n0 + nA)),
                                                lam_delta_k=best["c_delta"] * np.sqrt(logp / n_k[keep])))
(omega / sd0).astype(np.float64).tofile(d / "omega.bin")
json.dump({"D": D.tolist(), "event_frac": ev.tolist(), "ranking": [k + 1 for k in ranking],
           "retained": [k + 1 for k in keep], "c_omega": best["c_omega"], "c_delta": best["c_delta"],
           "cv_cindex": best["cv_cindex"], "final_iters": fit_info["iters"],
           "nz_delta": [int(np.count_nonzero(dk)) for dk in deltas], "cv": cv_rows,
           "seconds": time.time() - t_start}, open(d / "info.json", "w"))
