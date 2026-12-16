# Data shared lasso (Gross & Tibshirani 2016, CSDA), in the GLM form of Ollier & Viallon
# (2017, Biometrika; arXiv 1508.05476, Section 2): for strata g = target, source 1..K,
#   eta_g = a_g + X_g (beta + gamma_g),
# fitted as one lasso on the design [X | blockdiag(X_g / tau_g)] with tau_g = tau0 sqrt(n_g / N),
# stratum intercepts unpenalized, glmnet with standardize = FALSE (standardizing would undo the
# 1 / tau_g scaling; X has unit-variance columns). As in Ollier & Viallon, lambda and tau0 are
# chosen by 5-fold CV (folds drawn within strata, shared across the tau0 grid
# {0.25, 0.5, 1, 2, 4}). Target slopes = beta + gamma_target. Families: gaussian, binomial, poisson.
# Point estimate; selection = round(beta, 3) != 0.
library(glmnet)
library(Matrix)

fit_DSL <- function(dat) {
  fam <- c(LM = "gaussian", Logistic = "binomial", Poisson = "poisson")[[dat$model]]
  Xs <- c(list(dat$target$x), lapply(dat$sources, `[[`, "x"))
  y <- c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y")))
  n_g <- sapply(Xs, nrow); G <- length(Xs); N <- sum(n_g); p <- ncol(Xs[[1]])
  strata <- rep(seq_len(G), n_g)
  foldid <- unlist(lapply(n_g, function(n) sample(rep(1:5, length.out = n))))
  dummies <- Matrix(model.matrix(~ factor(strata))[, -1, drop = FALSE], sparse = TRUE)
  cvs <- lapply(c(0.25, 0.5, 1, 2, 4), function(tau0) {
    Z <- cbind(dummies, Matrix(do.call(rbind, Xs), sparse = TRUE),
               bdiag(lapply(seq_len(G), function(g) Xs[[g]] / (tau0 * sqrt(n_g[g] / N)))))
    list(tau0 = tau0, cv = cv.glmnet(Z, y, family = fam, foldid = foldid, standardize = FALSE,
                                     penalty.factor = c(rep(0, G - 1), rep(1, p * (G + 1)))))
  })
  best <- cvs[[which.min(sapply(cvs, function(o) min(o$cv$cvm)))]]
  b <- as.numeric(coef(best$cv, s = "lambda.min"))[-(1:G)]  # drop the intercept and G - 1 dummies
  # the fitted coefficient of the target block X_T / tau_T is tau_T * gamma_target
  beta <- b[1:p] + b[p + 1:p] / (best$tau0 * sqrt(n_g[1] / N))
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(tau0 = best$tau0))
}
