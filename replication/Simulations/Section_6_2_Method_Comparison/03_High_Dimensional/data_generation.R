# Shared setup for Experiment_A2.
# Data generation follows the glmtrans manuscript/vignette setting where
# transferable sources are unknown, adapted to the Gaussian AFT log-time scale:
# p = 1000, n0 = 100, nk = 100, s = 15, h in {10, 20}, no censoring.
# The target coefficient is beta = (0.5 * 1_s, 0_{p-s}). The first S / 2
# sources are informative: w_k = beta + h / p * R_k, where R_k is a vector
# of independent Rademacher variables. The remaining S / 2 sources are
# noninformative: w_k = xi_k + 2h / p * R_k, where xi_k has 0.5 on
# {s + 1, ..., 2s} and on s randomly selected coordinates from {2s + 1, ..., p}.
# Noninformative sources also get a source intercept of 0.5. Target predictors
# are Gaussian with Sigma_ij = 0.9^|i-j|; source predictors are iid t_4.

experiment_a2_config <- function(n_rep = 100) {
  list(
    S_vals = c(2, 4, 6, 8, 10),
    h_vals = c(10, 20),
    p = 1000,
    n_t = 100,
    n_s = 100,
    p_0 = 15,
    h = 10,
    sd_y = 1,
    cens_pct = 0,
    n_test = 500,
    noninformative_intercept = 0.5,
    n_rep = n_rep
  )
}

generate_logC <- function(logT, target_pct) {
  if (target_pct == 0) {
    return(rep(Inf, length(logT)))
  }

  T_time <- as.numeric(exp(logT))
  obj_fn <- function(lambda) {
    mean(1 - exp(-lambda * T_time)) - target_pct
  }

  opt <- uniroot(obj_fn, interval = c(1e-10, 1e5), extendInt = "yes")
  lambda_c <- opt$root
  log(rexp(length(T_time), rate = lambda_c))
}

glmtrans_target_sigma <- function(p) {
  outer(seq_len(p), seq_len(p), function(i, j) 0.9^abs(i - j))
}

experiment_a2_cache <- new.env(parent = emptyenv())

glmtrans_target_chol <- function(p) {
  key <- paste0("target_chol_", p)
  if (!exists(key, envir = experiment_a2_cache, inherits = FALSE)) {
    assign(key, chol(glmtrans_target_sigma(p)), envir = experiment_a2_cache)
  }
  get(key, envir = experiment_a2_cache, inherits = FALSE)
}

draw_target_design <- function(n, p) {
  R <- glmtrans_target_chol(p)
  matrix(rnorm(n * p), nrow = n, ncol = p) %*% R
}

draw_source_design <- function(n, p) {
  matrix(rt(n * p, df = 4), nrow = n, ncol = p)
}

draw_rademacher <- function(p) {
  sample(c(-1, 1), size = p, replace = TRUE)
}

make_glmtrans_coefficients <- function(S, cfg = experiment_a2_config()) {
  if (S %% 2 != 0) {
    stop("Experiment_A2 requires an even number of source datasets.", call. = FALSE)
  }
  if (2 * cfg$p_0 >= cfg$p) {
    stop("2 * p_0 must be smaller than p.", call. = FALSE)
  }

  b_T <- c(rep(0.5, cfg$p_0), rep(0, cfg$p - cfg$p_0))
  informative <- seq_len(S / 2)
  source_type <- rep("noninformative", S)
  source_type[informative] <- "informative"

  b_s <- matrix(0, nrow = cfg$p, ncol = S)
  source_intercepts <- rep(0, S)
  perturbations <- vector("list", S)
  xi_sets <- vector("list", S)

  for (s in seq_len(S)) {
    perturbations[[s]] <- draw_rademacher(cfg$p)

    if (s %in% informative) {
      b_s[, s] <- b_T + cfg$h / cfg$p * perturbations[[s]]
      xi_sets[[s]] <- integer(0)
    } else {
      fixed_noninformative <- (cfg$p_0 + 1):(2 * cfg$p_0)
      random_noninformative <- sample((2 * cfg$p_0 + 1):cfg$p, cfg$p_0)
      xi_set <- c(fixed_noninformative, random_noninformative)
      xi <- rep(0, cfg$p)
      xi[xi_set] <- 0.5

      b_s[, s] <- xi + 2 * cfg$h / cfg$p * perturbations[[s]]
      source_intercepts[s] <- cfg$noninformative_intercept
      xi_sets[[s]] <- xi_set
    }
  }

  list(
    b_T = b_T,
    b_s = b_s,
    informative = informative,
    source_type = source_type,
    source_intercepts = source_intercepts,
    perturbations = perturbations,
    xi_sets = xi_sets,
    source_l1_deviation = colSums(abs(b_s - b_T))
  )
}

generate_experiment_a2_data <- function(S, cfg = experiment_a2_config()) {
  coef <- make_glmtrans_coefficients(S, cfg)

  X_T <- draw_target_design(cfg$n_t, cfg$p)
  logT <- as.numeric(X_T %*% coef$b_T + rnorm(cfg$n_t, 0, cfg$sd_y))
  logC_T <- generate_logC(logT, cfg$cens_pct)
  Y_T <- pmin(logT, logC_T)
  C_T <- as.integer(logT <= logC_T)

  X_s <- Y_s <- C_s <- logT_s <- vector("list", S)
  for (s in seq_len(S)) {
    X_s[[s]] <- draw_source_design(cfg$n_s, cfg$p)
    logT_s[[s]] <- as.numeric(
      coef$source_intercepts[s] +
        X_s[[s]] %*% coef$b_s[, s] +
        rnorm(cfg$n_s, 0, cfg$sd_y)
    )
    logC_s <- generate_logC(logT_s[[s]], cfg$cens_pct)
    Y_s[[s]] <- pmin(logT_s[[s]], logC_s)
    C_s[[s]] <- as.integer(logT_s[[s]] <= logC_s)
  }

  list(
    S = S,
    h = cfg$h,
    p = cfg$p,
    n_t = cfg$n_t,
    n_s = cfg$n_s,
    p_0 = cfg$p_0,
    sd_y = cfg$sd_y,
    cens_pct = cfg$cens_pct,
    X_T = X_T,
    logT = logT,
    Y_T = Y_T,
    C_T = C_T,
    X_s = X_s,
    logT_s = logT_s,
    Y_s = Y_s,
    C_s = C_s,
    b_T = coef$b_T,
    b_s = coef$b_s,
    informative = coef$informative,
    source_type = coef$source_type,
    source_intercepts = coef$source_intercepts,
    perturbations = coef$perturbations,
    xi_sets = coef$xi_sets,
    source_l1_deviation = coef$source_l1_deviation,
    true_active = as.numeric(coef$b_T != 0)
  )
}

flatten_sources <- function(sim) {
  list(
    X_all = rbind(sim$X_T, do.call(rbind, sim$X_s)),
    y_all = c(as.numeric(sim$Y_T), unlist(lapply(sim$Y_s, as.numeric), use.names = FALSE)),
    n_vec = c(sim$n_t, sapply(sim$X_s, nrow)),
    status_all = c(sim$C_T, unlist(sim$C_s, use.names = FALSE))
  )
}

prepare_glmtrans_data <- function(sim) {
  dat <- list()
  dat$target <- list(x = sim$X_T, y = as.numeric(sim$Y_T))
  dat$source <- vector(mode = "list", length = sim$S)

  for (s in seq_len(sim$S)) {
    dat$source[[s]] <- list(x = sim$X_s[[s]], y = as.numeric(sim$Y_s[[s]]))
  }

  dat
}

relative_mse <- function(beta_hat, beta_truth) {
  sum((beta_hat - beta_truth)^2) / sum(beta_truth^2)
}
