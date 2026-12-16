# blast_select_fast: faster drop-in for BLASTreg::blast_select, reproducing BLASTreg at
# github.com/TelescaLab/BLASTreg commit a2b4fb9.
# Same model, priors, EB step, update order and random draws. Call it exactly like blast_select.
#
# What changed (blast_fast.cpp):
#   - The EB warm-up chain and the MCMC loop run in C++ instead of R.
#   - Horseshoe Gibbs step: same operations and the same BLAS/LAPACK calls as the R code, and
#     Mhorseshoe's own rejection_sampler, so wA, delta, w0, eta, xi and sigma2 draws are
#     bit-identical to the original's. crossprod() of a stacked design is kept per gamma
#     configuration instead of recomputed every iteration.
#   - Gamma update (about 90% of the original's run time): the log marginal likelihood is computed
#     by eliminating delta first. Its target part (an n0 x n0 Cholesky) is shared by all
#     configurations in an iteration, leaving two p x p Choleskys per configuration instead of
#     about eight LU factorizations, an inverse and two p x p x p products. The configuration equal
#     to the current gamma is not recomputed (K + 1 evaluations per iteration instead of 2K).
#     These values differ from the original's by rounding only; they enter only through
#     p1 = P(gamma_k = 1), so a gamma draw changes only if the uniform falls within that rounding
#     of p1.
#   - construct_candidate_set and eb_em_max (deterministic) are BLASTreg's own functions.
old_flags <- Sys.getenv("PKG_CXXFLAGS")
Sys.setenv(PKG_CXXFLAGS = "-ffp-contract=off")
Rcpp::sourceCpp("Simulations/common/competing_methods/BLAST/blast_fast.cpp")
Sys.setenv(PKG_CXXFLAGS = old_flags)

blast_select_fast <- function(X, y, n.vec, burn = 1000, iter = 3000, a = 1/5, b = 10, s = 0.8, tau = 1,
                              sigma2 = 1, w = 1, alpha = 0.05, iterEBstep = 0, gamma_init = NULL,
                              temp_scale = NULL) {
  p <- ncol(X)
  K <- length(n.vec) - 1
  if (is.null(gamma_init)) {
    candidate_sets <- BLASTreg:::construct_candidate_set(X = X, y = y, n.vec = n.vec)
    gamma <- rep(0, K)
    gamma[candidate_sets[[1]]] <- 1
  } else {
    gamma <- gamma_init
  }
  if (is.null(temp_scale)) {
    temp_scale <- 1 / p
    adapt_temp_scale <- TRUE
  } else {
    adapt_temp_scale <- FALSE
  }
  n0 <- n.vec[1]
  kappa <- -0.5

  EB <- iterEBstep != 0
  if (EB) {
    EB_burn <- 1000
    EB_step_total <- iterEBstep + EB_burn
    eb <- blast_eb_chain(X[1:n0, , drop = FALSE], y[1:n0], EB_step_total, tau^(-2), kappa, w, s, a, b)
    kappa <- BLASTreg::eb_em_max(kappa = kappa, N = n0,
                                 xi_out = eb$xi[(EB_burn + 1):(EB_step_total + 1)],
                                 sigma2_out = eb$sigma2[(EB_burn + 1):(EB_step_total + 1)],
                                 iterEBstep = iterEBstep, eb_counter = 0, i = iterEBstep)$kappa
  }

  nmc <- burn + iter
  out <- blast_mcmc(X, y, as.integer(n.vec), as.integer(gamma), nmc, tau^(-2), kappa, EB, temp_scale,
                    adapt_temp_scale, w, s, a, b)

  # Post-processing, as in the original
  kept_idx     <- (burn + 1):nmc
  betaout      <- out$betaout[kept_idx, , drop = FALSE]
  gammaout     <- out$gammaout[kept_idx, , drop = FALSE]
  lambdaout    <- 1 / sqrt(out$etaout[kept_idx, , drop = FALSE])
  tauout       <- 1 / sqrt(out$xi_0out[kept_idx])
  sigma2_0keep <- out$sigma2_0out[kept_idx]
  list(
    BetaHat       = colMeans(betaout),
    BetaHatMedian = apply(betaout, 2, median),
    LeftCI        = apply(betaout, 2, stats::quantile, probs = alpha / 2),
    RightCI       = apply(betaout, 2, stats::quantile, probs = 1 - alpha / 2),
    Sigma2Hat     = mean(sigma2_0keep),
    TauHat        = mean(tauout),
    LambdaHat     = colMeans(lambdaout),
    BetaSamples   = betaout,
    LambdaSamples = lambdaout,
    TauSamples    = tauout,
    Sigma2Samples = sigma2_0keep,
    GammaSamples  = gammaout,
    W0Samples     = out$w0out,
    WA_Samples    = out$wAout,
    GammaSums     = colSums(gammaout)
  )
}
