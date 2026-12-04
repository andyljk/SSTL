#' Fit an SSTL regression model with optional empirical Bayes estimation
#'
#' Selects target-only, transfer learning, or grouped transfer learning from the
#' supplied data. When EB is enabled, estimates thresholds first and continues
#' from the fitted state with fixed thresholds in the main MCMC run. Both stages
#' run in compiled code.
#'
#' @param X,Y Target design matrix and response. For AFT families, supply
#'   observed survival times when log is TRUE, or logged times when log is FALSE.
#' @param X_s,Y_s Lists of source design matrices and responses. Empty lists
#'   select target-only regression. Predictor columns must match across studies.
#' @param group_map Optional consecutive integer group labels starting at 1,
#'   one per predictor. Supplying this selects grouped transfer learning.
#' @param family Outcome family: 'Gaussian', 'Logistic' (binary 0/1),
#'   'Student-t', 'Poisson' or 'Negative-binomial' (nonnegative integer counts,
#'   log link), 'Gamma' (positive response, log link), 'Beta' (response strictly
#'   between 0 and 1, logit link), 'Quantile' (asymmetric Laplace working
#'   likelihood for the quantile_level quantile, identity link, uncensored
#'   responses), 'Weibull', 'Lognormal', or 'Loglogistic'. Case-insensitive.
#'   Negative-binomial, gamma, and beta are not supported for grouped models.
#' @param EB Whether to estimate thresholds by empirical Bayes before MCMC.
#' @param N Number of main MCMC iterations, including any warmup the user discards.
#' @param burn Number of initial main MCMC iterations excluded from posterior
#'   summaries; defaults to half of N. All draws remain in the sampler output.
#' @param lambda Target threshold or its initial EB value; defaults to sqrt(p).
#' @param lambda_s Source thresholds or their initial EB values; defaults to 3
#'   per source.
#' @param C,C_s AFT observation indicators (1 = event, 0 = right-censored) for
#'   target and sources. NULL treats all observations as uncensored.
#' @param log If TRUE (default), log-transform target and source survival times.
#'   If FALSE, use the supplied logged times. Ignored for general outcome families.
#' @param intercept Whether to estimate an intercept in each study.
#' @param slab Slab transformation, one of 'exp', 'poly', 'nlp', 'nlp2', or
#'   'gaussian' (the earlier spelling 'guassian' is also accepted); passed to
#'   both EB and MCMC.
#' @param df Fixed positive degrees of freedom for Student-t outcomes.
#' @param quantile_level Quantile level q, strictly between 0 and 1, for
#'   'Quantile' outcomes (0.5, the median). The working density of y given the
#'   linear predictor eta is q (1 - q) / sigma exp(-rho_q((y - eta) / sigma)),
#'   with check loss rho_q(u) = u (q - 1{u < 0}).
#' @param EB_control Named list of EB tuning arguments. All models accept N
#'   (default 5000), burn (1000), S.max (50; 500 for grouped models), block_size
#'   (1), K_block (iterations per SAEM update, 10), gamma_power (Robbins-Monro
#'   step exponent, 0.9), lr (learning rate, 0.1), schedule (learning-rate decay
#'   exponent, 0.5), lambda_min, lambda_max (1e4), and polyak_start (0.9).
#'   Target-only models use lambda_min 1e-6. Transfer
#'   models also accept polyak (TRUE) and warm_start (TRUE: ten MCEM iterations of
#'   300 draws before SAEM), with lambda_min 1e-3. S.max and block_size given in
#'   ... also apply to EB unless set here.
#' @param verbose If 1, print stage labels and the EB/MCMC progress bars;
#'   if 0, run quietly.
#' @param sampler Update of the latent coefficient blocks in EB and MCMC:
#'   'ESS', elliptical slice sampling, or 'AGESS', adaptive generalized
#'   elliptical slice sampling (Marco and Tokdar, arXiv:2605.21659). NULL
#'   (default) selects 'ESS' for non-grouped models, where the extended moves
#'   of ess_ext are then on by default, and 'AGESS' for grouped models. Plain
#'   ESS is sampler = 'ESS' with ess_ext = FALSE. sampler = 'AGESS' with
#'   ess_ext = TRUE (non-grouped models) adds the extended moves to the AGESS
#'   sweep (see Details).
#' @param ... Additional sampler arguments:
#'   \describe{
#'     \item{S.max}{Maximum slice iterations per update (100 for target-only,
#'       500 for transfer models).}
#'     \item{block_size}{Number of coefficients updated jointly (1).}
#'     \item{debug}{If TRUE, also return latent draws, slab scales, and slice
#'       iteration counts.}
#'     \item{b.c, xi, sd_y, b0}{Target-only initial latent vector, slab-scale
#'       shadow variable (1), outcome scale, shape or precision (1), and
#'       intercept (0).}
#'     \item{bt.c, bs.c, xi, xi_s, sig_T, sig_s, b0_T, b0_s}{Transfer-model initial
#'       target and source latent parameters, slab-scale shadow variables (0.5),
#'       outcome scales (1), and intercepts (0).}
#'     \item{xi_prior}{Prior standard deviation of the target slab-scale shadow
#'       variable in non-grouped models (1): the target slab scale is tau = |xi|
#'       with xi ~ N(0, xi_prior^2). The EB stage always uses 1. Grouped models
#'       use 2 in both stages. Source slab scales are half-normal with standard
#'       deviation 0.2.}
#'     \item{fix_sigma}{Transfer models: if TRUE, hold sig_T and sig_s fixed during
#'       the main MCMC instead of updating them (FALSE). With EB = TRUE, EB still
#'       estimates them and the main MCMC holds them at EB's final draw.}
#'     \item{sigma2_prior}{'Gaussian', 'Student-t', 'Quantile' and AFT outcomes:
#'       shape and scale (a, c) of the inverse-gamma prior on each study's
#'       squared outcome scale, sigma^2 ~ IG(a, c); c(0.1, 0.1) by default.
#'       'Gaussian' scales are drawn exactly from IG(a + n / 2, c + RSS / 2); the
#'       others by log-scale Metropolis-Hastings (proposal standard deviation 0.1)
#'       with the prior in its ratio. It also applies to the EB stage. c(0, 0)
#'       restores the update of SSTL 1.4.0 and earlier, whose implied prior is
#'       p(sigma) proportional to 1 / sigma. Negative-binomial shape, gamma shape
#'       and beta precision keep their own priors (see Details).}
#'     \item{ess_ext}{Non-grouped models with at least two predictors: TRUE,
#'       FALSE, or a named list of settings for the extended sampler, which then
#'       runs in EB and the main MCMC (see Details). The default is TRUE with
#'       sampler = 'ESS' and FALSE with sampler = 'AGESS'.}
#'   }
#'   For 'Gaussian', 'Student-t', 'Quantile' and the AFT families the outcome
#'   scale is the standard deviation or scale sigma; for 'Negative-binomial' and 'Gamma' it is the shape, and for
#'   'Beta' the precision. It is fixed at 1 for 'Logistic' and 'Poisson'. EB's
#'   final state replaces the initial MCMC states when EB is TRUE.
#' @details AGESS centres and scales each block's ellipse on an adaptive
#'   estimate of its posterior mean and covariance (t auxiliary with 6 degrees
#'   of freedom; the prior-centred kernel with probability 0.05; adaptation
#'   copied on the AirMCMC schedule). It runs over the whole chain, EB
#'   included, so draws differ from ESS for the same seed.
#'
#'   Shape and precision parameters are updated by log-scale
#'   Metropolis-Hastings with proposal standard deviation 0.3. The negative-binomial shape has an
#'   inverse-gamma prior with shape 0.4 and scale 0.3; gamma shape and beta
#'   precision have Gamma(shape = 0.01, rate = 0.01) priors. The slab scales are
#'   updated by ESS on their shadow variables, in every model and with every
#'   sampler, with each residual evaluated from the unit-scale prediction.
#'
#'   The extended ESS sampler (ess_ext) keeps the ESS sweep and adds moves that
#'   each leave the same posterior invariant: direct N(0, 1) draws of inactive
#'   source weights (direct_inactive, TRUE); factor_reps joint target/source
#'   support proposals per sweep on a block of 1, 2 or 4 coordinates (4 with
#'   probability quad_prob, 0; otherwise 2 with probability pair_prob, 0.8),
#'   each a Metropolis-Hastings move whose proposal comes from a working
#'   Gaussian approximation (irls_iter = 3 iterations, prior sd working_sd times
#'   the slab scale, a t_weight = 0.2 Student-t3 component, and target masks
#'   weighted by the source mixture normalizers when mask_correction is TRUE);
#'   source_pair_reps source-only pair proposals per source; exchange_reps
#'   signed pair exchanges, each swapping the latent weights and gates of two
#'   correlated predictors (weights multiplied by the sign of their correlation)
#'   in the target and every source at once; interweaving with the active
#'   coefficients held fixed (asis, TRUE); and with probability ghf_prob (0.1)
#'   the GHF kernel: a gate refresh given the supports, one joint ESS update of
#'   all thresholds, and a prior refresh of the full coefficient state when
#'   every support is empty. In target-only models the same moves act on the
#'   target coefficients alone (no source moves). Every family is supported:
#'   the working Gaussian approximations use the score and the observed
#'   information of the log-likelihood (Fisher information for 'Beta';
#'   q (1 - q) / sigma^2 for 'Quantile'), and the moves condition on the
#'   current Student-t df, shapes, precisions and outcome scales, which keep
#'   their own updates. The added moves, GHF included, hold the
#'   intercepts fixed; the ESS sweep updates them as in plain ESS and AGESS
#'   (an elliptical slice step under their N(0, 2^2) prior). With EB = TRUE the
#'   extension also runs during EB, whose threshold updates are unchanged.
#'
#'   With sampler = 'AGESS' and ess_ext = TRUE, the AGESS sweep takes the place
#'   of the ESS sweep; the extended moves are unchanged, and the joint threshold
#'   update in GHF's H step stays an ESS update. The source sweep is then
#'   AGESS's, so direct_inactive (FALSE there) and outer_ess = FALSE are not
#'   available.
#'
#'   With a hard-indicator slab ('nlp', 'nlp2', 'gaussian') the defaults are
#'   factor_reps = 4, source_pair_reps = 0, exchange_reps = 0 and
#'   working_sd = 3; the support proposals integrate the threshold out, the
#'   interweaving updates the slab scales, and the GHF thresholds are the
#'   physical ones. With a ReLU-gate slab ('exp', 'poly') the defaults are
#'   factor_reps = 6, source_pair_reps = 1, exchange_reps = 12 and
#'   working_sd = 2 (times the prior mean of an active coefficient's size given
#'   its weight size, slab scale and threshold). The
#'   support proposals hold each weight's size, the slab scales and the
#'   thresholds fixed; the interweaving updates the active weight sizes, the
#'   inactive weights, the slab scales and the thresholds; GHF runs on an
#'   auxiliary hard selector whose thresholds are decoded into the physical
#'   thresholds and gates.
#'
#'   Outcome scales are estimated with the inverse-gamma prior sigma2_prior
#'   (default IG(0.1, 0.1)) unless fix_sigma = TRUE (transfer models, main MCMC only; EB always
#'   estimates them). For 'Gaussian' outcomes with a positive sigma2_prior GHF
#'   then integrates each sigma^2 out and redraws it afterwards, the construction under which the uniform
#'   ergodicity result for fixed noise extends to estimated noise (shown for
#'   hard gates and intercept = FALSE; the same argument applies to the ReLU
#'   selector). With intercept = TRUE, GHF in every family conditions on the
#'   current intercepts, and for the AFT families it also conditions on the
#'   current scales; both keep the posterior invariant but are not covered by
#'   that result. The ReLU kernels keep every gate a finite double strictly on its
#'   side of the threshold: a proposal that would need a gate within rounding of
#'   its threshold is rejected, which restricts the posterior to a set of
#'   essentially full probability.
#'
#'   Blocks are drawn from fixed weights: single_weights (length p), pairs and
#'   pair_weights (two-column matrix of 1-based columns; exchanges use the same
#'   pairs and weights), quads and quad_weights (four-column matrix), and
#'   source_pair_weights (one column of pair weights per source). By default
#'   quads join each predictor to its three most correlated predictors in the
#'   stacked design, and single, quad and source-pair weights put 20% uniformly
#'   and 80% on blocks touching the union of the initial supports (target and
#'   sources; target and that source for source pairs). Pairs join each
#'   predictor to its most correlated predictor (hard gates), with the same
#'   20/80 weights, or to its two most correlated predictors (ReLU gates), with
#'   pair weight the sum of the two endpoints' smoothed single weights (half of
#'   a predictor's own weight plus a quarter of the weight of each predictor
#'   that lists it as a neighbour). These weights are only as good as the
#'   starting state, since a random start aims the proposals at arbitrary
#'   predictors. With EB = TRUE, EB uses weights from its starting state and the
#'   main MCMC uses weights recomputed from EB's final state and thresholds;
#'   without EB, start from a pilot state or pass weights built from one.
#'
#'   pilot = n (0, off, by default; TRUE means n = N / 5, rounded down) trains
#'   the weights on a pilot run first
#'   (V8 of the pilot-directed allocation). The pilot runs n iterations with
#'   the weights above, after EB when EB = TRUE. Its draws after pilot_burn
#'   (default n / 4) give each predictor's target inclusion frequency p_i with
#'   variance v_i = p_i (1 - p_i), the covariance c_ij of the two target
#'   inclusions of each pair, and the inclusion variance v_ki in each source k.
#'   Write F(s) = 0.2 / m + 0.8 s / sum(s) for scores s on the m blocks of one
#'   kind (uniform when every score is zero), and w for the weights the main
#'   chain would otherwise use at its starting state, normalized. Transfer
#'   models then use single weights w / 2 + F(v_i) / 4 + F((sum_k v_ki)^2) / 4,
#'   pair weights w / 2 + F(v_i + v_j + 2 |c_ij|) / 4 +
#'   F((sum_k (v_ki + v_kj))^2) / 4, source-pair weights F(U_k) / 2 +
#'   F(U_k^2) / 2 with U_k = v_ki + v_kj, twice factor_reps and
#'   source_pair_reps = 2 (unless factor_reps or source_pair_reps is given).
#'   Target-only models use 2 w / 3 + F(.) / 3 with the target scores and 1.5
#'   times factor_reps. Quad weights stay as above; exchanges use the new pair
#'   weights. The main chain starts from the pilot's last state at the pilot's
#'   thresholds and runs without EB (the pilot's EB result is returned in EB).
#'   The pilot's draws are not part of the output. The weights depend on the
#'   pilot only and stay fixed, so every main-chain move keeps the posterior
#'   invariant. The pilot keeps all its latent draws in memory ((2p + 1)
#'   values per study and iteration).
#'
#'   outer_ess = FALSE (only with EB = FALSE, intercept = FALSE and fixed
#'   scales) skips the ESS sweep and the intercept and scale updates, for
#'   testing the added moves alone. Counts of
#'   proposals and events in the main MCMC are returned in ext_counts.
#' @return A list with post_mean, post_median, post_sd, post_interval (95% equal-tail
#'   intervals), and pip (posterior probabilities of nonzero target coefficients).
#'   Summaries exclude burn iterations. All sampler output is retained, including
#'   MC_beta and optional debug output. Additional fields are lambda
#'   (target/source thresholds), EB (the EB result or NULL), and burn. With
#'   ess_ext$pilot > 0, pilot holds the pilot's length, burn-in, run time
#'   (seconds) and thresholds, its target inclusion frequencies (pip) and source
#'   inclusion frequencies (source_inclusion, one column per source), and the
#'   weights and move counts of the main chain.
#' @export
SSTL <- function(X, Y, X_s=list(), Y_s=list(), group_map=NULL,
                 family="Gaussian", EB=FALSE, N=5000, burn=floor(N / 2),
                 lambda=NULL, lambda_s=NULL, C=NULL, C_s=NULL, log=TRUE,
                 intercept=TRUE, slab="exp", df=4, quantile_level=0.5,
                 EB_control=list(), verbose=1, sampler=NULL, ...) {
  X <- as_double_matrix(X)
  Y <- as.numeric(Y)
  X_s <- lapply(X_s, as_double_matrix)
  Y_s <- lapply(Y_s, as.numeric)
  S <- length(X_s)
  p <- ncol(X)
  if (length(Y_s) != S) stop("X_s and Y_s must contain the same number of studies.")
  if (nrow(X) != length(Y) || any(vapply(X_s, nrow, numeric(1)) != lengths(Y_s))) {
    stop("Each design matrix must have one row per response.")
  }
  if (any(vapply(X_s, ncol, numeric(1)) != p)) stop("Source design matrices must have the same columns as X.")
  if (length(N) != 1 || !is.finite(N) || N < 1 || N != floor(N)) stop("N must be a positive integer.")
  if (length(burn) != 1 || !is.finite(burn) || burn < 0 || burn != floor(burn) || burn >= N) {
    stop("burn must be a nonnegative integer smaller than N.")
  }
  if (is.null(lambda)) lambda <- sqrt(p)
  if (is.null(lambda_s)) lambda_s <- rep(3, S)
  if (length(lambda_s) != S) stop("lambda_s needs one value per source.")

  grouped <- !is.null(group_map)
  transfer <- S > 0 || grouped
  aft <- tolower(family) %in% c("weibull", "lognormal", "loglogistic")
  model <- if (grouped) "Group TL" else if (transfer) "TL" else "TO"
  sampler <- if (is.null(sampler)) (if (grouped) "AGESS" else "ESS") else toupper(sampler)
  if (length(sampler) != 1 || !sampler %in% c("AGESS", "ESS")) stop("sampler must be 'AGESS' or 'ESS'.")

  fam_map <- if (aft) c("weibull" = 1, "loglogistic" = 2, "lognormal" = 3)
             else c("gaussian" = 1, "logistic" = 2, "student-t" = 3, "poisson" = 4,
                    "negative-binomial" = 5, "gamma" = 6, "beta" = 7, "quantile" = 8)
  if (grouped && !aft) fam_map <- fam_map[c(1:4, 8)]
  fam_code <- unname(fam_map[tolower(family)])
  if (is.na(fam_code)) {
    stop("family must be one of ", paste0("'", c(names(fam_map), if (!aft) c("weibull", "lognormal", "loglogistic")),
                                          "'", collapse = ", "), " for this model.")
  }
  slab_code <- unname(c("exp" = 1, "poly" = 2, "nlp" = 3, "nlp2" = 4, "gaussian" = 5, "guassian" = 5)[tolower(slab)])
  if (is.na(slab_code)) stop("slab must be 'exp', 'poly', 'nlp', 'nlp2', or 'gaussian'.")

  if (aft) {
    if (log) {
      if (any(!is.finite(Y) | Y <= 0) || any(vapply(Y_s, function(y) any(!is.finite(y) | y <= 0), logical(1)))) {
        stop("Survival times must be positive and finite when log = TRUE.")
      }
      Y <- base::log(Y)
      Y_s <- lapply(Y_s, base::log)
    }
    if (is.null(C)) C <- rep(1, length(Y))
    if (is.null(C_s)) C_s <- lapply(Y_s, function(y) rep(1, length(y)))
    if (length(C) != length(Y) || any(!C %in% c(0, 1)) ||
        length(C_s) != S || any(lengths(C_s) != lengths(Y_s)) ||
        any(vapply(C_s, function(c) any(!c %in% c(0, 1)), logical(1)))) {
      stop("C and C_s must contain 0/1 indicators matching the target and source responses.")
    }
    C <- as.numeric(C)
    C_s <- lapply(C_s, as.numeric)
    df <- 4
  } else {
    if (!is.null(C) || !is.null(C_s)) stop("C and C_s are only used for AFT families.")
    C <- numeric(0)
    C_s <- list()
    check_glm_response(fam_code, c(list(Y), Y_s))
    if (fam_code == 3 && (length(df) != 1 || !is.finite(df) || df <= 0)) {
      stop("df must be a positive number for 'Student-t'.")
    }
    if (fam_code == 8) {
      if (length(quantile_level) != 1 || !is.finite(quantile_level) || quantile_level <= 0 || quantile_level >= 1) {
        stop("quantile_level must be a number strictly between 0 and 1.")
      }
      df <- quantile_level # the compiled code passes the quantile level in the slot of the Student-t df
    }
  }
  if (grouped) {
    group_map <- as.integer(group_map)
    validate_group_map(group_map, p)
  }

  # ---- sampler options passed through ...
  opts <- list(...)
  allowed <- c("S.max", "block_size", "debug", "sigma2_prior", "ess_ext",
               if (transfer) c("bt.c", "bs.c", "xi", "xi_s", "sig_T", "sig_s", "b0_T", "b0_s", "fix_sigma", if (!grouped) "xi_prior")
               else c("b.c", "xi", "sd_y", "b0", "xi_prior"))
  if (length(opts) && (is.null(names(opts)) || any(!names(opts) %in% allowed))) {
    bad <- if (is.null(names(opts))) "(unnamed)" else setdiff(names(opts), allowed)
    stop("Unknown sampler argument(s) for the ", model, " model: ", paste(bad, collapse = ", "),
         ". Allowed: ", paste(allowed, collapse = ", "), ".")
  }
  opt <- function(name, default) if (is.null(opts[[name]])) default else opts[[name]]
  no_scale <- !aft && fam_code %in% c(2, 4)
  mcmc <- list(N = N, S.max = opt("S.max", if (transfer) 500 else 100),
               block_size = opt("block_size", 1), debug = isTRUE(opt("debug", FALSE)),
               xi_prior = opt("xi_prior", 1), agess = sampler == "AGESS", fix_sigma = isTRUE(opt("fix_sigma", FALSE)))
  # Slab scales: half-normal priors (tau = |xi|)
  if (!grouped && (length(mcmc$xi_prior) != 1 || !is.finite(mcmc$xi_prior) || mcmc$xi_prior <= 0)) {
    stop("xi_prior must be a positive number.")
  }
  # sigma^2 ~ IG(a, c) on the outcome scale; c(0, 0) is the historical p(sigma) proportional to 1 / sigma
  has_noise <- aft || fam_code %in% c(1, 3, 8)
  s2p <- opts$sigma2_prior
  if (is.null(s2p)) s2p <- if (has_noise) c(0.1, 0.1) else c(0, 0)
  if (!is.numeric(s2p) || length(s2p) != 2 || any(!is.finite(s2p) | s2p < 0) || xor(s2p[1] > 0, s2p[2] > 0)) {
    stop("sigma2_prior must be two positive numbers, the shape and scale of the inverse-gamma prior on sigma^2, ",
         "or c(0, 0) for the historical prior p(sigma) proportional to 1 / sigma.")
  }
  if (!has_noise && any(s2p > 0)) stop("sigma2_prior applies to 'Gaussian', 'Student-t', 'Quantile' and the AFT families.")
  mcmc$sigma2_prior <- as.numeric(s2p)

  # ---- EB settings
  eb <- NULL
  if (EB) {
    eb <- list(N = 5000, burn = 1000, S.max = if (grouped) 500 else 50, block_size = 1,
               K_block = 10, gamma_power = 0.9, lr = 0.1, schedule = 0.5,
               lambda_max = 1e4, polyak_start = 0.9)
    eb <- c(eb, if (transfer) list(lambda_min = 1e-3, polyak = TRUE, warm_start = TRUE)
                else list(lambda_min = 1e-6))
    for (nm in c("S.max", "block_size")) if (!is.null(opts[[nm]])) eb[[nm]] <- opts[[nm]]
    if (length(EB_control) && (is.null(names(EB_control)) || any(!names(EB_control) %in% names(eb)))) {
      stop("EB_control must be a named list of tuning arguments: ", paste(names(eb), collapse = ", "), ".")
    }
    eb <- utils::modifyList(eb, EB_control)
    if (transfer && (!is.logical(eb$warm_start) || length(eb$warm_start) != 1 || is.na(eb$warm_start))) {
      stop("warm_start must be TRUE or FALSE.")
    }
    for (nm in c("N", "burn", "K_block")) {
      if (length(eb[[nm]]) != 1 || !is.finite(eb[[nm]]) || eb[[nm]] < 1 || eb[[nm]] != floor(eb[[nm]])) {
        stop("EB_control$", nm, " must be a positive integer.")
      }
    }
  }

  # ---- initial states, drawn in the order of the former samplers
  if (transfer) {
    G <- if (grouped) max(group_map) else p
    d <- p + G + 1
    draw_init_tl <- function(user) {
      bt <- if (is.null(user$bt.c)) rnorm(d, 0, 1) else as.numeric(user$bt.c)
      bs <- if (is.null(user$bs.c)) matrix(rnorm(d * S, 0, c(rep(0.05, p), rep(1, G + 1))), nrow = d, ncol = S)
            else matrix(as.numeric(user$bs.c), nrow = d, ncol = S)
      st <- list(bt.c = bt, bs.c = bs,
                 xi = if (is.null(user$xi)) 0.5 else user$xi,
                 xi_s = if (is.null(user$xi_s)) rep(0.5, S) else user$xi_s,
                 sig_T = if (no_scale || is.null(user$sig_T)) 1 else user$sig_T,
                 sig_s = if (no_scale || is.null(user$sig_s)) rep(1, S) else user$sig_s,
                 b0_T = if (is.null(user$b0_T)) 0 else user$b0_T,
                 b0_s = if (is.null(user$b0_s)) rep(0, S) else user$b0_s)
      if (length(st$bt.c) != d || length(st$xi_s) != S || length(st$sig_s) != S || length(st$b0_s) != S) {
        stop("Initial states have the wrong length for this model.")
      }
      if (!no_scale && (!is.finite(st$sig_T) || st$sig_T <= 0 || any(!is.finite(st$sig_s) | st$sig_s <= 0))) {
        stop("sig_T and each element of sig_s must be positive; sig_s needs one value per source.")
      }
      st
    }
    init <- if (EB) {
      # EB draws its own starting values; user intercepts are used by its burn-in.
      eb$init <- draw_init_tl(opts[c("b0_T", "b0_s")])
      list(b0_T = opt("b0_T", 0), b0_s = opt("b0_s", rep(0, S)))
    } else draw_init_tl(opts)
  } else {
    draw_init_to <- function(user) {
      st <- list(b.c = if (is.null(user$b.c)) rnorm(2 * p + 1) else as.numeric(user$b.c),
                 xi = if (is.null(user$xi)) 1 else user$xi,
                 sd_y = if (no_scale || is.null(user$sd_y)) 1 else user$sd_y,
                 b0 = if (is.null(user$b0)) 0 else user$b0)
      if (length(st$b.c) != 2 * p + 1) stop("b.c needs 2p + 1 values.")
      if (!no_scale && (length(st$sd_y) != 1 || !is.finite(st$sd_y) || st$sd_y <= 0)) {
        stop("sd_y must be a positive number.")
      }
      st
    }
    init <- if (EB) {
      eb$init <- draw_init_to(opts["b0"])
      list(b0 = opt("b0", 0))
    } else draw_init_to(opts)
  }

  # ---- extended sampler: on by default for non-grouped models with the ESS sweep; with AGESS on request
  ext <- opts$ess_ext
  if (is.null(ext)) ext <- sampler == "ESS" && !grouped && p >= 2
  if (isTRUE(ext)) ext <- list()
  if (isFALSE(ext)) ext <- NULL
  pilot <- NULL
  if (!is.null(ext)) {
    if (!is.list(ext) || (length(ext) && (is.null(names(ext)) || any(names(ext) == "")))) {
      stop("ess_ext must be TRUE, FALSE or a named list.")
    }
    if (grouped || p < 2) stop("ess_ext requires a non-grouped model and at least two predictors.")
    st0 <- if (EB) eb$init else init # the state the first stage starts from
    if (any(!is.finite(c(lambda, lambda_s)) | c(lambda, lambda_s) <= 0) || mcmc$S.max < 1 || (EB && eb$S.max < 1)) {
      stop("ess_ext requires finite positive lambda and lambda_s, and S.max of at least 1.")
    }
    if (transfer && any(c(st0$xi, st0$xi_s) == 0)) {
      stop("ess_ext requires nonzero initial xi and xi_s.")
    }
    if (!transfer && st0$xi == 0) stop("ess_ext requires a nonzero initial xi.")
    relu <- slab_code %in% 1:2
    defaults <- list(direct_inactive = sampler == "ESS", factor_reps = if (relu) 6 else 4, pair_prob = 0.8, quad_prob = 0,
                     source_pair_reps = if (relu) 1 else 0, exchange_reps = if (relu) 12 else 0, asis = TRUE,
                     ghf_prob = 0.1, t_weight = 0.2, working_sd = if (relu) 2 else 3,
                     irls_iter = 3, mask_correction = TRUE, outer_ess = TRUE,
                     single_weights = NULL, pairs = NULL, pair_weights = NULL, quads = NULL, quad_weights = NULL,
                     source_pair_weights = NULL, pilot = 0, pilot_burn = NULL)
    bad <- setdiff(names(ext), names(defaults))
    if (length(bad)) stop("Unknown ess_ext setting(s): ", paste(bad, collapse = ", "), ".")
    ext <- utils::modifyList(defaults, ext)
    for (nm in c("direct_inactive", "asis", "mask_correction", "outer_ess")) {
      if (!is.logical(ext[[nm]]) || length(ext[[nm]]) != 1 || is.na(ext[[nm]])) stop("ess_ext$", nm, " must be TRUE or FALSE.")
    }
    if (isTRUE(ext$pilot)) ext$pilot <- floor(N / 5)
    if (isFALSE(ext$pilot)) ext$pilot <- 0
    for (nm in c("factor_reps", "source_pair_reps", "exchange_reps", "irls_iter", "pilot")) {
      if (length(ext[[nm]]) != 1 || !is.finite(ext[[nm]]) || ext[[nm]] < 0 || ext[[nm]] != floor(ext[[nm]])) {
        stop("ess_ext$", nm, " must be a nonnegative integer.")
      }
    }
    for (nm in c("pair_prob", "quad_prob", "ghf_prob", "t_weight")) {
      if (length(ext[[nm]]) != 1 || !is.finite(ext[[nm]]) || ext[[nm]] < 0 || ext[[nm]] > 1) {
        stop("ess_ext$", nm, " must be a probability.")
      }
    }
    if (sampler == "AGESS" && (ext$direct_inactive || !ext$outer_ess)) {
      stop("With sampler = 'AGESS' the AGESS sweep replaces the ESS sweep; ess_ext$direct_inactive = TRUE and ",
           "ess_ext$outer_ess = FALSE need sampler = 'ESS'.")
    }
    if (length(ext$working_sd) != 1 || !is.finite(ext$working_sd) || ext$working_sd <= 0) stop("ess_ext$working_sd must be positive.")
    if (ext$irls_iter < 1) stop("ess_ext$irls_iter must be at least 1.")
    if (ext$pilot > 0) {
      if (is.null(ext$pilot_burn)) ext$pilot_burn <- floor(ext$pilot / 4)
      if (length(ext$pilot_burn) != 1 || !is.finite(ext$pilot_burn) || ext$pilot_burn < 0 ||
          ext$pilot_burn != floor(ext$pilot_burn) || ext$pilot_burn >= ext$pilot) {
        stop("ess_ext$pilot_burn must be a nonnegative integer smaller than ess_ext$pilot.")
      }
    }
    if (!ext$outer_ess && (EB || intercept || !(no_scale || mcmc$fix_sigma))) {
      stop("ess_ext$outer_ess = FALSE requires EB = FALSE, intercept = FALSE and fixed outcome scales ",
           "('Logistic' or 'Poisson', or fix_sigma = TRUE in transfer models).")
    }

    # Fixed block selectors: correlation-graph neighbours, 20% uniform and 80% on blocks
    # touching the union of the supports of a starting state
    focus <- function(touch) 0.2 / length(touch) + 0.8 * if (sum(touch) > 0) touch / sum(touch) else rep(1 / length(touch), length(touch))
    Z <- scale(do.call(rbind, c(list(X), X_s)))
    R_xx <- crossprod(Z) / (nrow(Z) - 1)
    R_xx[is.na(R_xx)] <- 0 # a constant predictor counts as uncorrelated with every other one
    R_abs <- abs(R_xx)
    diag(R_abs) <- -1
    # nb[i, ]: the (up to) three predictors most correlated with predictor i, ties to the lower index
    nb <- matrix(0L, p, min(3, p))
    for (q in seq_len(ncol(nb))) {
      nb[, q] <- max.col(R_abs, ties.method = "first")
      R_abs[cbind(seq_len(p), nb[, q])] <- -Inf
    }
    pairs <- if (!is.null(ext$pairs)) ext$pairs
             else if (relu) unique(t(apply(do.call(rbind, lapply(seq_len(min(2, p - 1)), function(q) cbind(seq_len(p), nb[, q]))),
                                           1, sort)))
             else unique(t(apply(cbind(seq_len(p), nb[, 1]), 1, sort)))
    if (!is.matrix(pairs) || ncol(pairs) != 2 || any(!pairs %in% seq_len(p)) || any(pairs[, 1] == pairs[, 2])) {
      stop("ess_ext$pairs must be a two-column matrix of distinct predictor indices.")
    }
    quads <- if (!is.null(ext$quads)) ext$quads
             else if (p >= 4) unique(t(apply(cbind(seq_len(p), nb[, 1:3]), 1, sort)))
             else matrix(0, 0, 4)
    if (!is.matrix(quads) || ncol(quads) != 4 || any(!quads %in% seq_len(p)) ||
        any(apply(quads, 1, anyDuplicated) > 0)) {
      stop("ess_ext$quads must be a four-column matrix of distinct predictor indices.")
    }
    if (ext$quad_prob > 0 && nrow(quads) == 0) stop("ess_ext$quad_prob > 0 needs at least four predictors.")
    touch <- function(blocks, u) rowSums(matrix(u[blocks], nrow = nrow(blocks))) > 0
    # Cumulative block weights from the supports of state B0 (latent vectors of the target and
    # each source, one per column) under thresholds lam. Used for the starting state and, with
    # EB, again for EB's final state before the main MCMC. raw = TRUE returns the weights themselves.
    ext_weights <- function(B0, lam, raw = FALSE) {
      thr <- qnorm(pnorm(B0[2 * p + 1, ], log.p = TRUE) / lam, log.p = TRUE)
      active <- sweep(B0[p + seq_len(p), , drop = FALSE], 2, thr, ">")
      U <- rowSums(active) > 0
      w <- list(single = if (is.null(ext$single_weights)) focus(U) else ext$single_weights)
      if (length(w$single) != p) stop("ess_ext$single_weights needs one value per predictor.")
      w$pair <- ext$pair_weights
      if (is.null(w$pair) && relu) {
        # each predictor keeps half of its single weight and passes a quarter to each of its (up to)
        # two most correlated predictors; a pair's weight is the sum of its two smoothed weights
        k <- seq_len(min(2, p - 1))
        sm <- 0.5 * w$single + 0.25 * tapply(rep(w$single, length(k)), factor(nb[, k], levels = seq_len(p)), sum, default = 0)
        w$pair <- sm[pairs[, 1]] + sm[pairs[, 2]]
      }
      if (is.null(w$pair)) w$pair <- focus(touch(pairs, U))
      w$quad <- if (is.null(ext$quad_weights)) (if (nrow(quads)) focus(touch(quads, U)) else numeric(0))
                else ext$quad_weights
      spw <- if (is.null(ext$source_pair_weights)) {
        vapply(seq_len(S), function(s) focus(touch(pairs, active[, 1] | active[, s + 1])), numeric(nrow(pairs)))
      } else ext$source_pair_weights
      if (!is.null(ext$source_pair_weights) && (S == 0 || length(spw) != nrow(pairs) * S)) {
        stop("ess_ext$source_pair_weights needs one row per pair and one column per source (transfer models only).")
      }
      spw <- matrix(spw, nrow = nrow(pairs), ncol = S)
      if (length(w$single) != p || length(w$pair) != nrow(pairs) || length(w$quad) != nrow(quads) ||
          any(!is.finite(unlist(w)) | unlist(w) < 0) || any(!is.finite(spw) | spw < 0) ||
          sum(w$single) <= 0 || sum(w$pair) <= 0 || any(colSums(spw) <= 0) || (nrow(quads) && sum(w$quad) <= 0)) {
        stop("ess_ext weights need nonnegative finite values with positive totals: single_weights of length p, ",
             "pair_weights and source_pair_weights (one column per source) with one row per pair, quad_weights per quad.")
      }
      if (raw) return(list(single = w$single, pair = w$pair, source_pair = spw))
      list(single_cw = cumsum(w$single), pair_cw = cumsum(w$pair), quad_cw = cumsum(w$quad),
           source_pair_cw = if (S > 0) matrix(apply(spw, 2, cumsum), nrow = nrow(pairs)) else matrix(0, nrow(pairs), 0))
    }
    # Pilot-trained weights (ess_ext$pilot > 0; SSTL_efficient_ESS.pdf, Section 5.4, V8): a pilot run with the
    # weights above (after EB when EB = TRUE), whose inclusion frequencies after pilot_burn set the main chain's
    # weights. The main chain starts from the pilot's last state at the pilot's thresholds, without EB.
    if (ext$pilot > 0) {
      ue <- opts$ess_ext
      ue$pilot <- NULL
      ue$pilot_burn <- NULL
      if (verbose == 1) cat("Pilot run of ", ext$pilot, " iterations for the block weights\n", sep = "")
      t0 <- proc.time()[["elapsed"]]
      pf <- do.call(SSTL, c(list(X = X, Y = Y, X_s = X_s, Y_s = Y_s, family = family, EB = EB, N = ext$pilot,
                                 burn = ext$pilot_burn, lambda = lambda, lambda_s = lambda_s, C = if (aft) C,
                                 C_s = if (aft) C_s, log = FALSE, intercept = intercept, slab = slab, df = df,
                                 quantile_level = quantile_level, EB_control = EB_control, verbose = verbose,
                                 sampler = sampler, debug = TRUE, ess_ext = ue),
                            init, opts[setdiff(names(opts), c("ess_ext", "debug", names(init)))]))
      pilot_time <- proc.time()[["elapsed"]] - t0
      keep <- seq.int(ext$pilot_burn + 1, ext$pilot)
      lam_p <- unname(pf$lambda)
      last <- ext$pilot
      # target inclusion frequencies, their variances and the inclusion covariance of each pair
      It <- pf$MC_beta[keep, , drop = FALSE] != 0
      pT <- colMeans(It)
      vT <- pT * (1 - pT)
      cT <- colMeans(It[, pairs[, 1], drop = FALSE] & It[, pairs[, 2], drop = FALSE]) - pT[pairs[, 1]] * pT[pairs[, 2]]
      if (transfer) {
        # source inclusion frequencies: gate above the threshold decoded from the last latent coordinate
        pS <- vapply(seq_len(S), function(s) {
          B <- matrix(pf$mc_bs[, s, keep], nrow = 2 * p + 1)
          thr <- qnorm(pnorm(B[2 * p + 1, ], log.p = TRUE) / lam_p[s + 1], log.p = TRUE)
          rowMeans(B[p + seq_len(p), , drop = FALSE] > rep(thr, each = p))
        }, numeric(p))
        vS <- matrix(pS * (1 - pS), nrow = p)
        init <- draw_init_tl(list(bt.c = pf$mc_bt[last, ], bs.c = pf$mc_bs[, , last], xi = pf$mc_tau_T[last],
                                  xi_s = pf$mc_tau_S[last, ], sig_T = pf$mc_sig_T[last], sig_s = pf$mc_sig_s[, last],
                                  b0_T = if (intercept) pf$mc_b0_T[last] else init$b0_T,
                                  b0_s = if (intercept) pf$mc_b0_S[last, ] else init$b0_s))
      } else {
        init <- draw_init_to(list(b.c = pf$mc_b[last, ], xi = pf$mc_tau[last], sd_y = pf$mc_sigma[last],
                                  b0 = if (intercept) pf$mc_b0[last] else init$b0))
      }
      EB <- FALSE
      eb <- NULL
      lambda <- lam_p[1]
      lambda_s <- lam_p[-1]
      st0 <- init
      # V8 mixtures with the weights the main chain would otherwise use at its starting state
      wd <- ext_weights(if (transfer) cbind(st0$bt.c, st0$bs.c) else cbind(st0$b.c), c(lambda, lambda_s), raw = TRUE)
      uT <- vT[pairs[, 1]] + vT[pairs[, 2]] + 2 * abs(cT)
      if (transfer) {
        hS <- rowSums(vS)
        ext$single_weights <- 0.5 * wd$single / sum(wd$single) + 0.25 * focus(vT) + 0.25 * focus(hS^2)
        ext$pair_weights <- 0.5 * wd$pair / sum(wd$pair) + 0.25 * focus(uT) + 0.25 * focus((hS[pairs[, 1]] + hS[pairs[, 2]])^2)
        ext$source_pair_weights <- vapply(seq_len(S), function(s) {
          U <- vS[pairs[, 1], s] + vS[pairs[, 2], s]
          0.5 * focus(U) + 0.5 * focus(U^2)
        }, numeric(nrow(pairs)))
        if (!"factor_reps" %in% names(ue)) ext$factor_reps <- 2 * ext$factor_reps
        if (!"source_pair_reps" %in% names(ue)) ext$source_pair_reps <- 2
      } else {
        ext$single_weights <- 2 / 3 * wd$single / sum(wd$single) + 1 / 3 * focus(vT)
        ext$pair_weights <- 2 / 3 * wd$pair / sum(wd$pair) + 1 / 3 * focus(uT)
        if (!"factor_reps" %in% names(ue)) ext$factor_reps <- round(1.5 * ext$factor_reps)
      }
      pilot <- list(N = ext$pilot, burn = ext$pilot_burn, time = pilot_time, lambda = pf$lambda, EB = pf$EB,
                    pip = pT, source_inclusion = if (transfer) pS, single_weights = ext$single_weights,
                    pair_weights = ext$pair_weights, source_pair_weights = ext$source_pair_weights,
                    factor_reps = ext$factor_reps, source_pair_reps = ext$source_pair_reps)
    }
    pair_sign <- sign(R_xx[pairs])
    mcmc$ext <- c(ext[c("direct_inactive", "factor_reps", "pair_prob", "quad_prob", "source_pair_reps",
                        "exchange_reps", "asis", "ghf_prob", "t_weight", "working_sd", "irls_iter",
                        "mask_correction", "outer_ess")],
                  list(pairs = pairs - 1, pair_sign = ifelse(pair_sign < 0, -1, 1), quads = quads - 1),
                  ext_weights(if (transfer) cbind(st0$bt.c, st0$bs.c) else cbind(st0$b.c), c(lambda, lambda_s)),
                  if (EB) list(reweight = ext_weights))
  }

  fit <- if (transfer) {
    sstl_fit_tl(X, Y, if (aft) C else numeric(0), X_s, Y_s, C_s,
                if (grouped) group_map else NULL,
                fam_code, aft, df, slab_code, intercept, lambda, as.numeric(lambda_s),
                init, mcmc, eb, paste0(model, ", ", family), verbose, getOption("width"))
  } else {
    sstl_fit_to(X, Y, C, fam_code, aft, df, slab_code, intercept, lambda,
                init, mcmc, eb, paste0(model, ", ", family), verbose, getOption("width"))
  }

  eb_fit <- fit$EB
  lam <- fit$lambda
  fit$EB <- NULL
  fit$lambda <- NULL
  names(lam) <- c("target", if (transfer && S > 0) paste0("source", seq_len(S)))
  out <- fit
  out$lambda <- lam
  out["EB"] <- list(eb_fit)
  out$burn <- burn
  if (!is.null(pilot)) {
    out["EB"] <- list(pilot$EB)
    pilot$EB <- NULL
    out$pilot <- pilot
  }
  beta_draws <- out$MC_beta[seq.int(burn + 1, N), , drop=FALSE]
  colnames(beta_draws) <- if (is.null(colnames(X))) paste0("X", seq_len(p)) else colnames(X)
  c(list(post_mean=colMeans(beta_draws),
         post_median=apply(beta_draws, 2, stats::median),
         post_sd=apply(beta_draws, 2, stats::sd),
         post_interval=t(apply(beta_draws, 2, stats::quantile, probs=c(0.025, 0.975))),
         pip=colMeans(beta_draws != 0)), out)
}

#' @keywords internal
#' @noRd
check_glm_response <- function(fam_code, ys) {
  bad <- function(test) any(vapply(ys, function(y) any(test(y)), logical(1)))
  if (fam_code == 2 && bad(function(y) !y %in% c(0, 1))) {
    stop("Target and source responses must contain only 0 and 1 for 'Logistic'.")
  }
  if (fam_code %in% c(4, 5) && bad(function(y) !is.finite(y) | y < 0 | y != floor(y))) {
    stop("Target and source responses must contain only nonnegative integer counts for 'Poisson' or 'Negative-binomial'.")
  }
  if (fam_code == 6 && bad(function(y) !is.finite(y) | y <= 0)) {
    stop("Target and source responses must contain only positive values for 'Gamma'.")
  }
  if (fam_code == 7 && bad(function(y) !is.finite(y) | y <= 0 | y >= 1)) {
    stop("Target and source responses must contain only values strictly between 0 and 1 for 'Beta'.")
  }
  if (fam_code == 8 && bad(function(y) !is.finite(y))) {
    stop("Target and source responses must be finite for 'Quantile'.")
  }
}
