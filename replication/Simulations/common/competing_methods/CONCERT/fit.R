# CONCERT (variational Bayes, conditional spike-and-slab), authors' Rcpp code (see SOURCE.txt).
# Tuning as in the authors' simulation scripts (src/*/simu/simu_setting_*.R): tau = 1, eta = 1,
# q_0 = 0.1, and q_k = min over sources of the share of coordinates whose ridge (cv.glmnet,
# alpha = 0, lambda.min) estimates differ from the target's by at most 0.008 (linear) or 0.05
# (logistic). The high-dimensional comparison in Figure S4 uses separate tuning.
# beta = gamma_Z * m_beta0 and sel = gamma_Z (variational inclusion probability), as in those
# scripts; no intervals. The C++ code calls an R function lasso_est_R from the global
# environment for its initial values, whose family differs between the two versions.
library(glmnet)
concert_lin <- new.env(); concert_bin <- new.env()
Rcpp::sourceCpp("Simulations/common/competing_methods/CONCERT/src/Linear/Concert.cpp", env = concert_lin,
                cacheDir = file.path(tempdir(), "concert_lin"))
Rcpp::sourceCpp("Simulations/common/competing_methods/CONCERT/src/Binary/Concert-binary.cpp", env = concert_bin,
                cacheDir = file.path(tempdir(), "concert_bin"))

fit_CONCERT <- function(dat) {
  binary <- dat$model == "Logistic"
  fam <- if (binary) "binomial" else "gaussian"
  assign("lasso_est_R", function(X, y, lambda) as.numeric(glmnet::glmnet(X, y, family = fam, lambda = lambda)$beta),
         envir = globalenv())
  X <- rbind(dat$target$x, do.call(rbind, lapply(dat$sources, `[[`, "x")))
  y <- c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y")))
  n_vec <- c(nrow(dat$target$x), sapply(dat$sources, function(s) nrow(s$x)))
  K <- length(dat$sources); p <- ncol(X)
  r0 <- cv.glmnet(dat$target$x, dat$target$y, family = fam, alpha = 0)
  b0 <- as.numeric(r0$glmnet.fit$beta[, which(r0$lambda == r0$lambda.min)])
  q_k <- 1
  for (k in 1:K) {
    rk <- cv.glmnet(dat$sources[[k]]$x, dat$sources[[k]]$y, family = fam, alpha = 0)
    bk <- as.numeric(rk$glmnet.fit$beta[, which(rk$lambda == rk$lambda.min)])
    q_k <- min(q_k, sum(abs(b0 - bk) <= (if (binary) 0.05 else 0.008)) / p)
  }
  res <- (if (binary) concert_bin else concert_lin)$Concert(X, y, n_vec, tau = rep(1, K), q_k = q_k, eta = 1, q_0 = 0.1)
  gz <- as.numeric(res$gamma_Z)
  list(beta = gz * as.numeric(res$m_beta0), sel = gz, lower = rep(NA, p), upper = rep(NA, p),
       info = list(q_k = q_k, gamma_I = colMeans(as.matrix(res$gamma_I))))
}
