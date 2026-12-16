km_weight_center_block <- function(x, y, status) {
  y_order <- sort(y)
  x_order <- x[order(y), , drop = FALSE]
  status_order <- status[order(y)]

  n <- length(y_order)
  w <- numeric(n)
  w[1] <- status_order[1] / n
  m <- 1

  if (n > 1L) {
    for (i in 2:n) {
      m <- m * ((n - i + 1) / (n - i + 2))^status_order[i - 1]
      w[i] <- status_order[i] / (n - i + 1) * m
    }
  }

  if (sum(w) <= 0) {
    stop("Trans-AFT KM weights sum to zero; a training block has no events.", call. = FALSE)
  }

  y_bar <- sum(w * y_order) / sum(w)
  x_bar <- colSums(x_order * w) / sum(w)

  list(
    x = as.matrix(sqrt(n * w) * sweep(x_order, 2, x_bar, "-")),
    y = sqrt(n * w) * (y_order - y_bar),
    x_bar = x_bar,
    y_bar = y_bar,
    weights = w
  )
}

trans_aft_fit <- function(x, y, n0, nk, K) {
  p <- ncol(x)
  n_total <- n0 + K * nk
  lambda_base <- sqrt(2 * log(p) / n_total)
  lambda_grid <- seq(1, 0.1, length.out = 10) * lambda_base

  cv_init <- glmnet::cv.glmnet(
    x = x,
    y = y,
    nfolds = min(8L, nrow(x)),
    lambda = lambda_grid
  )
  lam_const <- cv_init$lambda.min / lambda_base
  theta_s <- as.numeric(glmnet::glmnet(x, y, lambda = lam_const * lambda_base)$beta)
  theta_s <- theta_s * (abs(theta_s) >= lam_const * lambda_base)

  target_rows <- seq_len(n0)
  eta_lambda <- lam_const * sqrt(2 * log(p) / n0)
  eta <- as.numeric(glmnet::glmnet(
    x = x[target_rows, , drop = FALSE],
    y = y[target_rows] - x[target_rows, , drop = FALSE] %*% theta_s,
    lambda = eta_lambda
  )$beta)
  eta <- eta * (abs(eta) >= eta_lambda)

  list(beta = as.numeric(theta_s + eta), theta_s = theta_s, eta = eta, lambda = cv_init$lambda.min)
}

estimate_sigma <- function(y_train, c_train, pred_train) {
  sigma_hat <- stats::sd(y_train[c_train == 1L] - pred_train[c_train == 1L])
  if (!is.finite(sigma_hat) || sigma_hat <= 0) {
    sigma_hat <- stats::sd(y_train - pred_train)
  }
  if (!is.finite(sigma_hat) || sigma_hat <= 0) {
    sigma_hat <- 1
  }
  sigma_hat
}
