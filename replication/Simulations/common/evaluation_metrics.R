# Metrics of Section 6.2 (Manu.pdf) as computed in the Experiment_3 scripts.
#   beta_hat: point estimate of the target slopes (intercept excluded)
#   sel:      inclusion probability, or a 0/1 selection indicator for point-estimate methods
#   lower, upper: 95% interval bounds (all NA when the method gives none)
#   beta0:    true target slopes
# Brier is reported as 10^2 x Brier in the tables, not here.
sim_metrics <- function(beta_hat, sel, lower, upper, beta0) {
  act <- beta0 != 0
  pr <- sel >= 0.5
  tp <- sum(pr & act); fp <- sum(pr & !act); fn <- sum(!pr & act)
  iscore <- (upper - lower) + 2 / 0.05 * (lower - beta0) * (beta0 < lower) +
    2 / 0.05 * (beta0 - upper) * (beta0 > upper)
  c(MRSE = sum((beta_hat - beta0)^2) / sum(beta0^2),
    Brier = mean((sel - act)^2),
    F1 = if (tp == 0) 0 else 2 * tp / (2 * tp + fp + fn),
    TP = tp, FP = fp,
    Cov1 = mean(lower[act] <= beta0[act] & beta0[act] <= upper[act]),
    Cov0 = mean(lower[!act] <= beta0[!act] & beta0[!act] <= upper[!act]),
    Len1 = mean(upper[act] - lower[act]),
    Len0 = mean(upper[!act] - lower[!act]),
    Int1 = mean(iscore[act]),
    Int0 = mean(iscore[!act]),
    Intall = mean(iscore))
}
