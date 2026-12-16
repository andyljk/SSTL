# Transfer Cox. Select the penalty on the second half of the target sample.
# Refit on the full target. Under the Weibull AFT with scale 1 the Cox coefficient is minus the AFT slope, so
# beta = -beta_Cox. Point estimate; selection = round(beta, 3) != 0.
Rcpp::sourceCpp("Simulations/common/competing_methods/TransferCox/src/transfer_cox_rcpp.cpp",
                cacheDir = file.path(tempdir(), "tcox"))

fit_TransferCox <- function(dat) {
  X_T <- dat$target$x; Y_T <- dat$target$y; C_T <- dat$target$d
  n_t <- nrow(X_T); p <- ncol(X_T)
  X_source <- do.call(rbind, lapply(dat$sources, `[[`, "x"))
  Y_source_time <- exp(unlist(lapply(dat$sources, `[[`, "y")))
  C_source <- unlist(lapply(dat$sources, `[[`, "d"))
  num_lambda <- 50
  lambda_step <- if (min(nrow(X_source), floor(n_t / 2)) >= p) 0.0001 else 0.05
  train_id <- seq_len(floor(n_t / 2)); valid_id <- seq.int(floor(n_t / 2) + 1, n_t)
  inner_fit <- Transfer_Cox_cpp(X_T = X_T[train_id, , drop = FALSE], Y_T = exp(Y_T[train_id]), C_T = C_T[train_id],
                                X_s = X_source, Y_s = Y_source_time, C_s = C_source,
                                X_test = X_T[valid_id, , drop = FALSE], max_iter = 100, rho2 = 0.01, eps = 1e-6,
                                num_lambda = num_lambda, step = lambda_step, target_weight = 2)
  # validation C-index (cox_c_index of the original script)
  time_v <- exp(Y_T[valid_id]); event_v <- C_T[valid_id]
  valid_cindex <- sapply(seq_len(num_lambda), function(l) {
    risk <- inner_fit$test_risk[, l]
    cmp <- outer(time_v, time_v, "<") & (event_v == 1)
    sum(cmp & outer(risk, risk, ">")) / sum(cmp)
  })
  sel_l <- which.max(valid_cindex)
  fit <- Transfer_Cox_cpp(X_T = X_T, Y_T = exp(Y_T), C_T = C_T, X_s = X_source, Y_s = Y_source_time, C_s = C_source,
                          max_iter = 100, rho2 = 0.01, eps = 1e-6, num_lambda = num_lambda, step = lambda_step,
                          target_weight = 2)
  beta <- -as.numeric(fit$beta_target[, sel_l])
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(lambda_idx = sel_l))
}
