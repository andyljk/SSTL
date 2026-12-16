# aTransHDGLM with debiased confidence intervals (Li, Zhang, Cai & Li, "Estimation and inference for
# high-dimensional generalized linear models with knowledge transfer", JASA 2024, 119(546):1274-1285,
# doi:10.1080/01621459.2023.2184373; full text PMC11213555; supplement figshare
# doi:10.6084/m9.figshare.22190150). No code was released: this is a reimplementation of
#   Algorithm 1 (TransHDGLM) as implemented in supplement Section E (alternating lasso fits),
#   Algorithm 2 (aTransHDGLM: thresholding + Q-aggregation with single-task GLM Lasso), and
#   the debiased estimator and intervals of Section 4.1, eqs. (11)-(13).
# Families: LM (gaussian), Logistic (binomial), Poisson. Model (1) has no intercept, so none is fitted.
# Tuning (supplement Section E: "chosen by 5-fold cross validation"): every lasso uses 5-fold
# cv.glmnet with lambda.min; c_gamma of eq. (12) is one constant for all coordinates, chosen by 5-fold CV.
library(glmnet)
library(highs)

fit_TransHDGLM <- function(dat) {
  fam <- c(LM = "gaussian", Logistic = "binomial", Poisson = "poisson")[[dat$model]]
  # cumulant function psi and its first two derivatives, model (1)
  psi <- switch(fam, gaussian = function(u) u^2 / 2,
                binomial = function(u) pmax(u, 0) + log1p(exp(-abs(u))), poisson = exp)
  dpsi <- switch(fam, gaussian = function(u) u, binomial = plogis, poisson = exp)
  ddpsi <- switch(fam, gaussian = function(u) rep(1, length(u)),
                  binomial = function(u) plogis(u) * (1 - plogis(u)), poisson = exp)
  X0 <- dat$target$x; y0 <- dat$target$y; n0 <- nrow(X0); p <- ncol(X0)
  Xs <- lapply(dat$sources, `[[`, "x"); ys <- lapply(dat$sources, `[[`, "y"); K <- length(Xs)
  t_start <- proc.time()[["elapsed"]]

  # Algorithm 2 aggregates on target samples independent of the two estimators. The paper's
  # simulations fit on 150 of 200 target samples and aggregate on the other 50 (supplement Section E);
  # we keep the 3:1 split (75 / 25 when n_T = 100).
  agg <- (round(0.75 * n0) + 1):n0
  Xf <- X0[-agg, , drop = FALSE]; yf <- y0[-agg]

  # Single-task GLM Lasso beta_init on the fitting part of the target
  b_init <- coef(cv.glmnet(Xf, yf, family = fam, nfolds = 5, intercept = FALSE, standardize = FALSE),
                 s = "lambda.min")[-1, 1]

  # Algorithm 1 (TransHDGLM), implementation of supplement Section E: start at beta_init, then
  # alternate delta_k = argmin L_k(beta + delta) + lambda_k |delta|_1 (lasso with offset X_k beta) and
  # beta = argmin sum_k L_k(beta + delta_k) + lambda_beta |beta|_1 (pooled lasso with offsets X_k delta_k).
  # The supplement reports convergence in 1 or 2 steps (T not given). In our designs it can take more, so we iterate until ||beta_t - beta_{t-1}||_2 <= 0.05 ||beta_t||_2 (the CV
  # in every step keeps the change from reaching 0), at most 20 steps.
  b <- b_init; delta <- matrix(0, p, K); change <- c()
  repeat {
    for (k in 1:K) delta[, k] <- coef(cv.glmnet(Xs[[k]], ys[[k]], family = fam, offset = as.numeric(Xs[[k]] %*% b),
                                                nfolds = 5, intercept = FALSE, standardize = FALSE),
                                      s = "lambda.min")[-1, 1]
    off <- c(rep(0, nrow(Xf)), unlist(lapply(1:K, function(k) as.numeric(Xs[[k]] %*% delta[, k]))))
    cvb <- cv.glmnet(rbind(Xf, do.call(rbind, Xs)), c(yf, unlist(ys)), family = fam, offset = off,
                     nfolds = 5, intercept = FALSE, standardize = FALSE)
    b_new <- coef(cvb, s = "lambda.min")[-1, 1]
    change <- c(change, sqrt(sum((b_new - b)^2)))
    b <- b_new
    if (change[length(change)] <= 0.05 * sqrt(sum(b^2)) || length(change) == 20) break
  }

  # Algorithm 2, step 1: threshold at lambda_beta / N. The constraint (7) is on the summed score, so
  # lambda_beta / N is glmnet's lambda of the pooled fit.
  b_t <- b * (abs(b) >= cvb$lambda.min)
  # Step 2: Q-aggregation (Dai et al. 2012; used in the paper's simulations, supplement Section E) of
  # (beta_init, beta_t) on the held-out target samples with the negative log-likelihood, nu = 1/2.
  Xa <- X0[agg, , drop = FALSE]; ya <- y0[agg]
  nll <- function(bb) { u <- as.numeric(Xa %*% bb); sum(psi(u) - ya * u) }
  l_init <- nll(b_init); l_t <- nll(b_t)
  eta <- optimize(function(e) nll(e * b_init + (1 - e) * b_t) / 2 + (e * l_init + (1 - e) * l_t) / 2,
                  c(0, 1))$minimum
  b_chk <- eta * b_init + (1 - eta) * b_t
  t_est <- proc.time()[["elapsed"]]

  # Debiasing (Section 4.1) with all target samples: Hessian at beta_check, eq. (11)-(13).
  u0 <- as.numeric(X0 %*% b_chk)
  w0 <- ddpsi(u0)
  S <- crossprod(X0 * sqrt(w0)) / n0
  sig2 <- if (fam == "gaussian") rep(mean((y0 - u0)^2), n0) else w0

  # Correction scores, eq. (12): min |g|_1 s.t. |S g - e_j|_inf <= c sqrt(log p / n),
  # max_i |x_i' g| <= c sqrt(log n), as an LP in (g+, g-) >= 0. The constraint matrix is the same for
  # all j, so one HiGHS model (default dual simplex) is reused and only the bounds of row j change.
  # Returns the p x p matrix of scores (column j = gamma_j).
  gammas <- function(S, X, cc) {
    n <- nrow(X); mu <- cc * sqrt(log(p) / n); tau <- cc * sqrt(log(n))
    sv <- highs_solver(highs_model(L = rep(1, 2 * p), lower = rep(0, 2 * p), upper = rep(Inf, 2 * p),
                                   A = rbind(cbind(S, -S), cbind(X, -X)),
                                   lhs = c(rep(-mu, p), rep(-tau, n)), rhs = c(rep(mu, p), rep(tau, n))))
    G <- matrix(NA, p, p)
    for (j in 1:p) {
      sv$cbounds(j, 1 - mu, 1 + mu)
      sv$solve()
      if (sv$status_message() != "Optimal") stop("LP (12) for j = ", j, " at c = ", cc, ": ", sv$status_message())
      z <- sv$solution()$col_value
      G[, j] <- z[1:p] - z[(p + 1):(2 * p)]
      sv$cbounds(j, -mu, mu)
    }
    G
  }
  # LP (12) is infeasible for small c, and HiGHS's dual simplex takes minutes to report that, so we
  # first find the smallest feasible c. With v = X g, S g = X' W v / n, and X (n x p, n < p) has full
  # row rank, so every v in R^n equals X g for some g. Hence LP (12) is feasible at c iff some v has
  # |v|_inf <= c sqrt(log n) and |X' W v / n - e_j|_inf <= c sqrt(log p / n); the smallest such c,
  # c_min(j), solves a small LP in (v, c). Returns max_j c_min(j).
  cmin <- function(X, w) {
    n <- nrow(X)
    if (qr(X)$rank < n) stop("the c_min LP needs rank(X) = n")
    a1 <- sqrt(log(p) / n); a2 <- sqrt(log(n)); M <- t(X * w) / n
    sv <- highs_solver(highs_model(L = c(rep(0, n), 1), lower = c(rep(-Inf, n), 0), upper = rep(Inf, n + 1),
                                   A = rbind(cbind(M, -a1), cbind(M, a1), cbind(diag(n), -a2), cbind(diag(n), a2)),
                                   lhs = c(rep(-Inf, p), rep(0, p), rep(-Inf, n), rep(0, n)),
                                   rhs = c(rep(0, p), rep(Inf, p), rep(0, n), rep(Inf, n))))
    out <- numeric(p)
    for (j in 1:p) {
      sv$cbounds(c(j, p + j), c(-Inf, 1), c(1, Inf))
      sv$solve()
      if (sv$status_message() != "Optimal") stop("c_min LP for j = ", j, ": ", sv$status_message())
      out[j] <- sv$info()$objective_function_value
      sv$cbounds(c(j, p + j), c(-Inf, 0), c(0, Inf))
    }
    max(out)
  }
  # c_gamma: one value for all j, chosen by 5-fold CV of the held-out loss g' S_test g / 2 - g_j
  # (minimised by the j-th column of the inverse Hessian), summed over j. The grid is relative to
  # c_low, the largest c_min over the full data and the five training folds, so every grid value is
  # feasible everywhere. The grid is scanned upward and the scan stops once the CV loss rises
  # (treating it as unimodal in c).
  folds <- sample(rep(1:5, length.out = n0))
  c_low <- max(cmin(X0, w0), sapply(1:5, function(f) cmin(X0[folds != f, ], w0[folds != f])))
  grid <- c_low * c(1.05, 1.1, 1.25, 1.5, 2)
  cvloss <- rep(NA, length(grid))
  for (i in seq_along(grid)) {
    cvloss[i] <- 0
    for (f in 1:5) {
      tr <- folds != f
      G <- gammas(crossprod(X0[tr, ] * sqrt(w0[tr])) / sum(tr), X0[tr, ], grid[i])
      St <- crossprod(X0[!tr, ] * sqrt(w0[!tr])) / sum(!tr)
      cvloss[i] <- cvloss[i] + sum(colSums(G * (St %*% G)) / 2 - diag(G))
    }
    if (i > 1 && cvloss[i] > cvloss[i - 1]) break
  }
  c_gamma <- grid[which.min(cvloss)]
  G <- gammas(S, X0, c_gamma)

  XG <- X0 %*% G                                     # column j: x_i' gamma_j
  b_db <- b_chk + colSums(XG * (y0 - dpsi(u0))) / n0 # eq. (11)
  se <- sqrt(colSums(XG^2 * sig2) / n0 / n0)         # sqrt(V_j / n0), eq. (13)
  lower <- b_db - qnorm(0.975) * se
  upper <- b_db + qnorm(0.975) * se

  list(beta = b_chk, sel = as.numeric(!(lower <= 0 & upper >= 0)), lower = lower, upper = upper,
       info = list(beta_db = b_db, se = se, beta_trans = b, beta_init = b_init, eta = eta,
                   lambda_beta = cvb$lambda.min, iter_change = change, c_low = c_low, c_gamma = c_gamma,
                   cv_loss = setNames(cvloss, round(grid, 3)),
                   time_est = t_est - t_start, time_db = proc.time()[["elapsed"]] - t_est))
}
