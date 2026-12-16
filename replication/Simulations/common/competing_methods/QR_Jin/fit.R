# Trans-Lasso QR (Jin, Yan, Aseltine & Chen, Technometrics 2024, doi:10.1080/00401706.2024.2315952;
# arXiv 2212.06693v4). No code is released with the paper, so this implements Sections 3.1-3.2
# with the tuning of Section 5:
#   Step 1  l1-penalized QR per dataset, lambda_0 by 10-fold CV (rqPen::rq.pen.cv, check loss).
#   Step 2  surrogate response (7) with kernel (15); bandwidth h by 10-fold CV of the quantile loss
#           of the lasso fit to the surrogate response. The paper gives no grid; candidates are
#           h = c sigma_hat sqrt(s_hat log n / n), c in {0.5, 1, 2, 4, 8} (the rate of Assumption 6,
#           s_hat = number of nonzero Step-1 slopes, at least 1, times the residual scale
#           sigma_hat = sd of the Step-1 residuals so the grid follows the error scale). f(0) for each
#           h uses all n Step-1 residuals (they come from the full-data fit anyway); the folds only
#           split the lasso fit, so a fold without residuals near 0 cannot give f(0) = 0.
#   Step 3  lasso on the pooled surrogate responses, lambda_1 by 10-fold cv.glmnet (lambda.min).
#   Step 4  lasso of the target surrogate residual on X_0 with lambda_2 = lambda_1 sqrt((n_A + n_0) / n_0).
#   Detection (Section 3.2): target split in halves I, I^c; A_hat = {k: Q0(beta^(0,k)) <= 1.01 Q0(beta_I)}.
# Adaptation: every fit has an unpenalized intercept (the paper's model has none); the l1 norms
# and the returned beta exclude it. glmnet is run with standardize = FALSE so that (8)-(9) are
# solved as written. Point estimate only: lower/upper are NA, sel = round(beta, 3) != 0.
library(rqPen)
library(glmnet)

fit_QR_Jin <- function(dat, tau) {
  p <- ncol(dat$target$x)
  G <- function(u) ifelse(abs(u) < 1, (-315 * u^6 + 735 * u^4 - 525 * u^2 + 105) / 64, 0)
  qloss <- function(u) u * (tau - (u < 0))

  # Step 1: l1-QR with 10-fold CV; returns (intercept, slopes)
  l1qr <- function(x, y) as.numeric(coef(rq.pen.cv(x, y, tau = tau, penalty = "LASSO", nfolds = 10)))

  # Step 2: surrogate response with CV-chosen bandwidth, given the Step-1 fit b
  surrogate <- function(x, y, b) {
    n <- nrow(x)
    r <- as.numeric(y - b[1] - x %*% b[-1])
    hs <- c(0.5, 1, 2, 4, 8) * sd(r) * sqrt(max(sum(b[-1] != 0), 1) * log(n) / n)
    folds <- sample(rep(1:10, length.out = n))
    cvl <- sapply(hs, function(h) {
      yt <- y - r - ((r <= 0) - tau) / (mean(G(r / h)) / h)
      lam <- glmnet(x, yt, standardize = FALSE)$lambda
      loss <- sapply(1:10, function(f) {
        tr <- folds != f
        pr <- predict(glmnet(x[tr, ], yt[tr], lambda = lam, standardize = FALSE), x[!tr, , drop = FALSE])
        colSums(qloss(y[!tr] - pr))
      })
      min(rowSums(loss)) / n
    })
    h <- hs[which.min(cvl)]
    list(y = y - r - ((r <= 0) - tau) / (mean(G(r / h)) / h), h = h, f0 = mean(G(r / h)) / h)
  }

  # Step 3: lasso on pooled surrogate responses
  fuse <- function(xs, ys) {
    cv <- cv.glmnet(do.call(rbind, xs), unlist(ys), nfolds = 10, standardize = FALSE)
    list(b = as.numeric(coef(cv, s = "lambda.min")), lambda = cv$lambda.min)
  }

  x0 <- dat$target$x; y0 <- dat$target$y; n0 <- nrow(x0)
  K <- length(dat$sources)

  # Steps 1-2 for every source (shared by detection and the final fit)
  ysrc <- lapply(dat$sources, function(s) surrogate(s$x, s$y, l1qr(s$x, s$y))$y)

  # Informative-source detection (Section 3.2)
  I <- sort(sample(n0, n0 %/% 2))
  bI <- l1qr(x0[I, ], y0[I])
  yI <- surrogate(x0[I, ], y0[I], bI)$y
  bIc <- l1qr(x0[-I, ], y0[-I])
  yIc <- surrogate(x0[-I, ], y0[-I], bIc)$y
  Q0 <- function(b) mean((yIc - b[1] - x0[-I, ] %*% b[-1])^2)
  Qk <- sapply(1:K, function(k) Q0(fuse(list(x0[I, ], dat$sources[[k]]$x), list(yI, ysrc[[k]]))$b))
  A <- which(Qk <= 1.01 * Q0(bI))

  # Oracle procedure with A_hat (Steps 1-4 on the full target)
  t0 <- surrogate(x0, y0, l1qr(x0, y0))
  fz <- fuse(c(list(x0), lapply(dat$sources[A], `[[`, "x")), c(list(t0$y), ysrc[A]))
  nA <- sum(vapply(dat$sources[A], function(s) nrow(s$x), integer(1)))
  lambda2 <- fz$lambda * sqrt((nA + n0) / n0)
  db <- as.numeric(coef(glmnet(x0, t0$y - fz$b[1] - x0 %*% fz$b[-1], lambda = lambda2, standardize = FALSE)))
  beta <- fz$b[-1] + db[-1]

  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(A_hat = A, Q_sources = Qk, Q_target_half = Q0(bI), intercept = fz$b[1] + db[1],
                   h_target = t0$h, f0_target = t0$f0, lambda1 = fz$lambda, lambda2 = lambda2))
}
