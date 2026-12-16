# BLASTreg, TelescaLab/BLASTreg at a2b4fb9. Use the accelerated sampler for K = 8.
# Inclusion probability is posterior P(|beta_j| > 0.1).
library(BLASTreg)
library(Mhorseshoe)
source("Simulations/common/competing_methods/BLAST/blast_fast.R")

fit_BLAST <- function(dat) {
  sampler <- if (length(dat$sources) == 8) blast_select_fast else blast_select
  fit <- sampler(X = rbind(dat$target$x, do.call(rbind, lapply(dat$sources, `[[`, "x"))),
                      y = c(dat$target$y, unlist(lapply(dat$sources, `[[`, "y"))),
                      n.vec = c(nrow(dat$target$x), sapply(dat$sources, function(s) nrow(s$x))),
                      burn = 5000, iter = 10000, iterEBstep = 5000)
  list(beta = as.numeric(fit$BetaHat), sel = colMeans(abs(fit$BetaSamples) > 0.1),
       lower = as.numeric(fit$LeftCI), upper = as.numeric(fit$RightCI), info = list())
}
