# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../..")
methods <- c("exp", "nlp", "poly", "CONCERT", "GLMtrans", "TransLasso")
source("Simulations/common/run_settings.R")
source(file.path(out, "data_generation.R"))
seeds <- rngtools::RNGseq(100, 714)
cfg <- experiment_a2_config()

for (method in methods) {
  if (method == "CONCERT") {
    Rcpp::sourceCpp("Simulations/common/competing_methods/CONCERT/src/Linear/Concert.cpp")
    lasso_est_R <- function(X, y, lambda) as.numeric(glmnet::glmnet(X, y, lambda = lambda)$beta)
  }
  if (method == "TransLasso") source("Simulations/common/competing_methods/TransLasso/fit.R")
  if (method == "GLMtrans") library(glmtrans)
  for (h in c(10, 20)) for (K in seq(2, 10, 2)) for (r in first:last) {
    message(method, "  h = ", h, "  K = ", K, "  replicate ", r)
    cfg$h <- h
    assign(".Random.seed", seeds[[r]], envir = .GlobalEnv)
    sim <- generate_experiment_a2_data(K, cfg)
    if (method %in% c("exp", "nlp", "poly")) {
      nlp <- method == "nlp"
      N <- if (nlp) 60000L else 20000L
      eb <- list(N = if (nlp) 30000L else 5000L, burn = 1000, gamma_power = .8, lr = .1,
                 K_block = 10, schedule = .5, lambda_min = .001, lambda_max = 1e5,
                 polyak = TRUE, polyak_start = .9, warm_start = TRUE)
      fit <- SSTL(sim$X_T, sim$Y_T, sim$X_s, sim$Y_s, C = sim$C_T, C_s = sim$C_s,
                  family = "Lognormal", log = FALSE, intercept = TRUE, slab = method,
                  EB = TRUE, EB_control = eb, lambda = 9, lambda_s = c(rep(cfg$p^1.2, K/2), rep(10, K/2)),
                  sampler = "ESS", ess_ext = TRUE, N = N, burn = N - 10000L, verbose = 0)
      b <- fit$post_mean
      rm(fit)
    } else if (method == "CONCERT") {
      flat <- flatten_sources(sim)
      fit <- Concert(flat$X_all, flat$y_all, flat$n_vec, tau = rep(1, K), q_k = .5,
                     eta = 1, q_0 = cfg$p_0 / cfg$p)
      b <- as.numeric(fit$m_beta0) * pmin(pmax(as.numeric(fit$gamma_Z), 0), 1)
    } else {
      dat <- prepare_glmtrans_data(sim)
      if (method == "GLMtrans") {
        fit <- glmtrans(dat$target, dat$source, family = "gaussian", intercept = FALSE)
        b <- tail(as.numeric(fit$beta), cfg$p)
      } else {
        b <- fit_TransLasso(list(target = dat$target, sources = dat$source))$beta
      }
    }
    row <- data.frame(method, K, h, replicate = r, MRSE = relative_mse(b, sim$b_T))
    write.table(row, file.path(results, sprintf("%s_K%d_h%d_%03d.tsv", method, K, h, r)),
                sep = "\t", row.names = FALSE, quote = FALSE)
  }
}
