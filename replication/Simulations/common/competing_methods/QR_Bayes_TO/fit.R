# Target-only Bayesian quantile regression: pqrBayes 1.2.2 (CRAN), robust (asymmetric Laplace
# working likelihood) sparse linear model with the package's default spike-and-slab prior
# (prior = "SS", default hyperparameters), 10000 MCMC iterations with the first half as burn-in
# (package defaults). The intercept is added by pqrBayes and is not penalized.
# beta = posterior mean; lower/upper = 2.5% / 97.5% posterior quantiles;
# sel = posterior inclusion probability (share of draws with a nonzero coefficient).
library(pqrBayes)

fit_QR_Bayes_TO <- function(dat, tau) {
  fit <- pqrBayes(dat$target$x, dat$target$y, quant = tau, model = "linear")
  B <- fit$coefficients$GS.beta
  list(beta = colMeans(B), sel = colMeans(B != 0),
       lower = apply(B, 2, quantile, 0.025), upper = apply(B, 2, quantile, 0.975),
       info = list(intercept = mean(fit$coefficients$GS.alpha), n_draws = nrow(B)))
}
