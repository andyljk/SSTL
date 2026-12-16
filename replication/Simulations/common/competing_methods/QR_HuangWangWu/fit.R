# Transfer learning for high-dimensional quantile regression of Huang, Wang and Wu,
# "Estimation and inference for transfer learning with high-dimensional quantile regression",
# arXiv 2211.14578v3 (6 Nov 2023). No code was released; this is a reimplementation of
#   Section 2  two-step estimator: l1-QR on target + detected sources, then l1-QR on the target for
#              the contrast delta;
#   Section 4  transferability detection (target split in two halves, epsilon_0 = 0.01);
#   Section 3  "double transfer" one-step debiased estimator and its 95% confidence intervals
#              (Powell kernel Hessian with the paper's bandwidth b_k, two-step nodewise lasso).
#
# Tuning (Section 5 of the paper): l1-QR by hqreg (method = "quantile"), all tuning parameters by
# five-fold CV (lambda.min); nodewise lasso by glmnet with five-fold CV (lambda.min).
# Every fit has an unpenalized intercept (our design has a nonzero quantile intercept); in the
# nodewise regressions the intercept is an unpenalized nuisance coordinate.
# When no source is detected the estimator is the target-only l1-QR (the paper: "Oracle-Trans
# (reduced to Non-Trans)" when the transferable set is empty).
#
# beta = the two-step estimator hat beta_0 (sparse); lower/upper = 95% CI around the one-step
# estimator tilde beta_0m (Theorem 3.3); sel = CI excludes 0 (README convention for interval
# methods); info$sel_support = support of hat beta_0 (the paper's selection, Theorems 2.4-2.5).
# ci_idx: coordinates that get a CI (default all; others NA).
library(hqreg)
library(glmnet)

fit_QR_HuangWangWu <- function(dat, tau, ci_idx = seq_len(ncol(dat$target$x))) {
  X0 <- dat$target$x; y0 <- dat$target$y
  n0 <- nrow(X0); p <- ncol(X0); K <- length(dat$sources)
  eps0 <- 0.01
  rho <- function(u) u * (tau - (u <= 0))
  # l1-penalized QR, five-fold CV; returns (intercept, slopes). cv.hqreg prints one line per fold.
  l1qr <- function(X, y) {
    capture.output(cv <- cv.hqreg(X, y, method = "quantile", tau = tau, nfolds = 5))
    cv$fit$beta[, match(cv$lambda.min, cv$fit$lambda)]
  }

  # Section 4: transferability detection
  tr <- sample(n0, n0 %/% 2); te <- setdiff(seq_len(n0), tr)
  b_las <- l1qr(X0[tr, ], y0[tr])
  L_las <- mean(rho(y0[te] - b_las[1] - drop(X0[te, ] %*% b_las[-1])))
  L_k <- sapply(dat$sources, function(s) {
    b <- l1qr(rbind(s$x, X0[tr, ]), c(s$y, y0[tr]))
    mean(rho(y0[te] - b[1] - drop(X0[te, ] %*% b[-1])))
  })
  T_hat <- which(L_k <= (1 + eps0) * L_las)

  # Section 2: two-step estimator
  if (length(T_hat) == 0) {
    b_hat <- l1qr(X0, y0)
  } else {
    Xs <- do.call(rbind, lapply(dat$sources[T_hat], function(s) s$x))
    ys <- unlist(lapply(dat$sources[T_hat], function(s) s$y))
    w <- l1qr(rbind(X0, Xs), c(y0, ys))
    d <- l1qr(X0, y0 - drop(X0 %*% w[-1]))
    b_hat <- c(d[1], w[-1] + d[-1])
  }
  beta <- unname(b_hat[-1])

  # Section 3: double transfer one-step estimator and CI
  Xall <- do.call(rbind, c(list(X0), lapply(dat$sources[T_hat], function(s) s$x)))
  yall <- c(y0, unlist(lapply(dat$sources[T_hat], function(s) s$y)))
  grp <- rep(c(0, T_hat), c(n0, vapply(dat$sources[T_hat], function(s) nrow(s$x), 1)))
  e <- yall - b_hat[1] - drop(Xall %*% b_hat[-1])
  # Powell kernel density weights with the bandwidth b_k of Section 3, per dataset
  bw <- sapply(c(0, T_hat), function(k) {
    ek <- e[grp == k]; nk <- length(ek)
    tb <- nk^(-1 / 3) * qnorm(0.975)^(2 / 3) * (1.5 * dnorm(qnorm(tau))^2 / (2 * qnorm(tau)^2 + 1))^(1 / 3)
    qe <- quantile(ek, c(0.25, 0.75), type = 1)
    (qnorm(tau + tb) - qnorm(tau - tb)) * min(sd(ek), (qe[2] - qe[1]) / 1.34)
  })
  bk <- bw[match(grp, c(0, T_hat))]
  f <- (abs(e) <= bk) / (2 * bk)
  keep <- f > 0; keep0 <- keep & grp == 0
  psi0 <- tau - (e[grp == 0] <= 0)

  b_tilde <- lower <- upper <- se <- rep(NA, p)
  for (m in ci_idx) {
    # crude projection direction from the pooled Hessian (target + detected sources)
    cv1 <- cv.glmnet(Xall[keep, -m], Xall[keep, m], weights = f[keep], nfolds = 5, standardize = FALSE)
    g1 <- as.numeric(coef(cv1, s = "lambda.min"))
    # refinement on the target Hessian
    r0 <- Xall[keep0, m] - g1[1] - drop(Xall[keep0, -m] %*% g1[-1])
    cv2 <- cv.glmnet(Xall[keep0, -m], r0, weights = f[keep0], nfolds = 5, standardize = FALSE)
    g <- g1 + as.numeric(coef(cv2, s = "lambda.min"))
    u <- Xall[, m] - g[1] - drop(Xall[, -m] %*% g[-1])
    u0 <- u[grp == 0]
    Hm <- mean(f[grp == 0] * X0[, m] * u0)
    b_tilde[m] <- beta[m] + mean(u0 * psi0) / Hm
    se[m] <- sqrt(tau * (1 - tau) * mean(u^2)) / (sqrt(n0) * Hm)
    lower[m] <- b_tilde[m] - qnorm(0.975) * se[m]
    upper[m] <- b_tilde[m] + qnorm(0.975) * se[m]
  }

  list(beta = beta, sel = as.numeric(!(lower <= 0 & upper >= 0)), lower = lower, upper = upper,
       info = list(intercept = unname(b_hat[1]), T_hat = T_hat, L_k = L_k, L_las = L_las,
                   b_tilde = b_tilde, se = se, bandwidth = bw,
                   sel_support = as.numeric(round(beta, 3) != 0)))
}
