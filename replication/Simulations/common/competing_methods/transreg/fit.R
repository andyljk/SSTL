# transreg (Rauschenberger, Landoulsi, van de Wiel & Glaab 2023, Bioinformatics 39:btad680),
# CRAN package transreg, defaults (alpha = 1, isotonic calibration, simultaneous stacking,
# source selection, 10-fold CV). transreg takes "prior effects" (a p x k matrix), not source
# data, so each source contributes its own lasso estimate (cv.glmnet, lambda.min, same family)
# as one column. Families: gaussian, binomial (for poisson transreg stops with "Family not implemented").
# The fitted coefficients are not sparse (prior effects enter all coordinates), so the
# selection rule round(beta, 3) != 0 selects many coordinates.
library(transreg)
library(glmnet)

fit_transreg <- function(dat) {
  fam <- c(LM = "gaussian", Logistic = "binomial", Poisson = "poisson")[[dat$model]]
  prior <- sapply(dat$sources, function(s) as.numeric(coef(cv.glmnet(s$x, s$y, family = fam), s = "lambda.min"))[-1])
  fit <- transreg(y = dat$target$y, X = dat$target$x, prior = prior, family = fam)
  beta <- as.numeric(coef(fit)$beta)
  p <- length(beta)
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(weights = weights(fit)))
}
