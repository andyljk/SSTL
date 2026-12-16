# Target-only l1-penalized quantile regression with rqPen (CRAN, version 4.2).
# rq.pen.cv defaults: LASSO penalty, rq.pen's default algorithm ("huber" approximation),
# default lambda grid, 10-fold CV with the check loss; coefficients at the CV minimum (cvmin = TRUE).
# Point estimate only: sel = round(beta, 3) != 0, no intervals.
library(rqPen)

fit_QR_rqPen_TO <- function(dat, tau) {
  cvf <- rq.pen.cv(dat$target$x, dat$target$y, tau = tau, penalty = "LASSO")
  b <- coef(cvf)[, 1]
  beta <- unname(b[-1])
  p <- length(beta)
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(intercept = unname(b[1]), lambda = cvf$btr$lambda))
}
