# Pretrained lasso (Craig et al., JRSSB 2026), CRAN package ptLasso, input-grouped data with
# the target as group 1 and each source as its own group. cv.ptLasso with its defaults
# (alpha grid 0, 0.1, ..., 1; 10-fold CV; overall model at lambda.1se, group models at
# lambda.min; alphahat.choice = "overall"). The target prediction is
# (1 - alpha) * overall linear predictor + pretrained target model, so the target slopes are
# (1 - alpha) * beta_overall + beta_pretrain. Families: gaussian, binomial (no Poisson).
# Point estimate; selection = round(beta, 3) != 0.
library(ptLasso)

fit_ptLasso <- function(dat) {
  fam <- c(LM = "gaussian", Logistic = "binomial")[[dat$model]]
  X <- rbind(dat$target$x, do.call(rbind, lapply(dat$sources, `[[`, "x")))
  y <- c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y")))
  groups <- rep(seq_len(length(dat$sources) + 1), c(nrow(dat$target$x), sapply(dat$sources, function(s) nrow(s$x))))
  p <- ncol(X)
  cvfit <- cv.ptLasso(X, y, groups = groups, family = fam)
  a <- cvfit$alphahat
  ptfit <- cvfit$fit[[which(cvfit$alphalist == a)]]
  b_over <- as.numeric(coef(ptfit$fitoverall, s = ptfit$fitoverall.lambda))
  b_over <- b_over[length(b_over) - (p - 1):0]           # slopes after the intercept and group dummies
  b_pre <- as.numeric(coef(ptfit$fitpre[[1]], s = "lambda.min"))[-1]
  beta <- (1 - a) * b_over + b_pre
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(alphahat = a))
}
