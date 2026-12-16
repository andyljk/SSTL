# Transfer learning for high-dimensional robust regression of Yuan & Ren (arXiv:2406.17567v1, 2024):
# elastic-net penalized Huber regression fitted with hqreg (SNCD), the method the paper uses.
# No code is released; implemented from the arXiv text.
#   Algorithm 1 (two-step transfer): fusion fit w on target + kept sources, then a debiasing fit delta
#     on the target alone with w as offset (done by fitting the target residuals y - z'w, which gives
#     the same Huber loss); beta = w + delta.
#   Algorithm 2 (source detection): target split into 3 equal folds; for each fold r, fit on the other
#     two folds alone and with each source added (fusion step), sum the Huber loss on fold r over the
#     3 folds, keep source k if Q_k <= (1 + eps0) Q_0.
# Tuning: lambda by 5-fold CV (paper) with cv.hqreg; coefficients at cv.hqreg's default lambda.1se;
# Huber threshold gamma = hqreg default IQR(y)/10 of each fit's response; alpha = 1 by default (paper
# reports alpha = 1 and 0.5). Not given in the paper: eps0 (0.01 here) and the gamma of the validation
# loss (IQR(target y)/10 here). Intercept fitted, unpenalized (hqreg). Point estimate, no intervals;
# selection = round(beta, 3) != 0.
# Stop if the fit at the selected lambda reaches the iteration limit.
library(hqreg)

fit_Huber_YuanRen <- function(dat, alpha = 1) {
  xT <- dat$target$x; yT <- dat$target$y; n0 <- nrow(xT); K <- length(dat$sources)
  eps0 <- 0.01
  gam <- IQR(yT) / 10
  huber <- function(r) sum(ifelse(abs(r) > gam, abs(r) - gam / 2, r^2 / (2 * gam)))
  iters <- c()
  huber_fit <- function(X, y) {
    cv <- cv.hqreg(X, y, method = "huber", alpha = alpha, nfolds = 5)
    it <- cv$fit$iter[cv$fit$lambda == cv$lambda.1se]
    if (it >= 10000) stop("hqreg reached max.iter at the selected lambda (no convergence)")
    iters <<- c(iters, it)
    coef(cv, lambda = "lambda.1se")
  }
  fold <- sample(rep(1:3, length.out = n0))
  Q <- matrix(0, 3, K + 1)
  for (r in 1:3) {
    tr <- fold != r
    b0 <- huber_fit(xT[tr, ], yT[tr])
    Q[r, 1] <- huber(yT[!tr] - b0[1] - xT[!tr, ] %*% b0[-1])
    for (k in 1:K) {
      bk <- huber_fit(rbind(xT[tr, ], dat$sources[[k]]$x), c(yT[tr], dat$sources[[k]]$y))
      Q[r, k + 1] <- huber(yT[!tr] - bk[1] - xT[!tr, ] %*% bk[-1])
    }
  }
  Qsum <- colSums(Q)
  kept <- which(Qsum[-1] <= (1 + eps0) * Qsum[1])
  X <- rbind(xT, do.call(rbind, lapply(dat$sources[kept], `[[`, "x")))
  y <- c(yT, unlist(lapply(dat$sources[kept], `[[`, "y")))
  w <- huber_fit(X, y)
  delta <- huber_fit(xT, as.numeric(yT - w[1] - xT %*% w[-1]))
  b <- as.numeric(w + delta)
  beta <- b[-1]
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, length(beta)),
       upper = rep(NA, length(beta)), info = list(kept = kept, Q = Qsum, intercept = b[1], max_iter = max(iters)))
}
