inner_nfolds <- 3L
max_iter <- 100
rho2 <- 0.01
eps <- 1e-6
num_lambda <- 50
target_weight <- 2
x_source <- do.call(rbind, lapply(sources, `[[`, "x"))
y_source_time <- unlist(lapply(sources, `[[`, "y_time"), use.names = FALSE)
c_source <- unlist(lapply(sources, `[[`, "c"), use.names = FALSE)

lambda_step <- if (min(nrow(x_source), nrow(x_train)) >= ncol(x_train)) 0.0001 else 0.05
inner_fold_id <- make_balanced_folds(c_train, nfolds = inner_nfolds, seed = seed + target_idx * 1000L + fold)
inner_c_index <- matrix(NA, nrow = inner_nfolds, ncol = num_lambda)

for (inner_fold in seq_len(inner_nfolds)) {
  inner_val_id <- which(inner_fold_id == inner_fold)
  inner_train_id <- which(inner_fold_id != inner_fold)

  inner_fit <- Transfer_Cox_cpp(
    X_T = x_train[inner_train_id, , drop = FALSE],
    Y_T = y_train_time[inner_train_id],
    C_T = c_train[inner_train_id],
    X_s = x_source,
    Y_s = y_source_time,
    C_s = c_source,
    X_test = x_train[inner_val_id, , drop = FALSE],
    max_iter = max_iter,
    rho2 = rho2,
    eps = eps,
    num_lambda = num_lambda,
    step = lambda_step,
    target_weight = target_weight
  )

  for (lambda_idx in seq_len(num_lambda)) {
    inner_c_index[inner_fold, lambda_idx] <- cox_c_index(
      time = y_train_time[inner_val_id],
      event = c_train[inner_val_id],
      risk = inner_fit$test_risk[, lambda_idx]
    )
  }
}

mean_inner_c_index <- colMeans(inner_c_index, na.rm = TRUE)
if (all(!is.finite(mean_inner_c_index))) {
  stop("All inner-CV C-index values are non-finite for ", target_name, " fold ", fold, ".", call. = FALSE)
}
selected_lambda_idx <- which.max(mean_inner_c_index)

fit <- Transfer_Cox_cpp(
  X_T = x_train,
  Y_T = y_train_time,
  C_T = c_train,
  X_s = x_source,
  Y_s = y_source_time,
  C_s = c_source,
  X_test = x_test,
  max_iter = max_iter,
  rho2 = rho2,
  eps = eps,
  num_lambda = num_lambda,
  step = lambda_step,
  target_weight = target_weight
)

pred_train_risk <- fit$target_train_risk[, selected_lambda_idx]
pred_test_risk <- fit$test_risk[, selected_lambda_idx]
