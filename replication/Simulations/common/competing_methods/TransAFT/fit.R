# Trans-AFT: Kaplan-Meier weighted, centred least squares with two-step transfer lasso.
# Point estimate. A coefficient is selected if it is nonzero after rounding to three decimals.
library(glmnet)
source("Simulations/common/competing_methods/TransAFT/src/Trans_AFT_functions.R")

fit_TransAFT <- function(dat) {
  n_t <- nrow(dat$target$x); n_s <- nrow(dat$sources[[1]]$x); K <- length(dat$sources)
  aft_data <- KM.Weight.Center(n0 = n_t, nk = n_s, K = K,
    Xylist = list(X = rbind(dat$target$x, do.call(rbind, lapply(dat$sources, `[[`, "x"))),
                  y = c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y"))),
                  status = c(dat$target$d, unlist(lapply(dat$sources, `[[`, "d")))))
  beta <- Trans.AFT(X = aft_data$X, y = aft_data$y, n0 = n_t, nk = n_s, K = K)$beta
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, length(beta)),
       upper = rep(NA, length(beta)), info = list())
}
