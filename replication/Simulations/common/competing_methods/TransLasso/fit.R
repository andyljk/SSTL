# Trans-Lasso (Li, Cai & Li 2022, JRSSB). Authors' functions (github.com/saili0103/TransLasso).
# Q-aggregation on two halves of the target, estimates averaged.
# Linear model only. Point estimate; selection = round(beta, 3) != 0.
source("Simulations/common/competing_methods/TransLasso/src/TransLasso_functions.R")

fit_TransLasso <- function(dat) {
  X <- rbind(dat$target$x, do.call(rbind, lapply(dat$sources, `[[`, "x")))
  y <- c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y")))
  n.vec <- c(nrow(dat$target$x), sapply(dat$sources, function(s) nrow(s$x)))
  half <- n.vec[1] %/% 2
  re1 <- Trans.lasso(X, y, n.vec, I.til = 1:half, l1 = TRUE)
  re2 <- Trans.lasso(X, y, n.vec, I.til = (half + 1):n.vec[1], l1 = TRUE)
  beta <- (re1$beta.hat + re2$beta.hat) / 2
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, ncol(X)), upper = rep(NA, ncol(X)),
       info = list())
}
