make_balanced_folds <- function(event, nfolds = 5, seed = 714) {
  set.seed(seed)
  n <- length(event)
  fold_size <- rep(floor(n / nfolds), nfolds)
  if (n %% nfolds > 0) {
    fold_size[seq_len(n %% nfolds)] <- fold_size[seq_len(n %% nfolds)] + 1L
  }

  event_idx <- sample(which(event == 1L))
  cens_idx <- sample(which(event == 0L))

  event_count <- rep(floor(length(event_idx) / nfolds), nfolds)
  if (length(event_idx) %% nfolds > 0) {
    event_count[seq_len(length(event_idx) %% nfolds)] <-
      event_count[seq_len(length(event_idx) %% nfolds)] + 1L
  }
  censor_count <- fold_size - event_count

  if (any(censor_count < 0) || sum(censor_count) != length(cens_idx)) {
    stop("Cannot make balanced folds with these event counts.", call. = FALSE)
  }

  fold_id <- integer(n)
  event_start <- 1L
  cens_start <- 1L

  for (k in seq_len(nfolds)) {
    event_end <- event_start + event_count[k] - 1L
    cens_end <- cens_start + censor_count[k] - 1L

    if (event_count[k] > 0) {
      fold_id[event_idx[event_start:event_end]] <- k
    }
    if (censor_count[k] > 0) {
      fold_id[cens_idx[cens_start:cens_end]] <- k
    }

    event_start <- event_end + 1L
    cens_start <- cens_end + 1L
  }

  if (any(fold_id == 0L)) {
    stop("Some observations were not assigned to a fold.", call. = FALSE)
  }

  fold_id
}

standardize_from_train <- function(x_train, x_test) {
  x_center <- colMeans(x_train)
  x_scale <- apply(x_train, 2, stats::sd)
  x_scale[is.na(x_scale) | x_scale == 0] <- 1

  list(
    x_train = unclass(scale(x_train, center = x_center, scale = x_scale)),
    x_test = unclass(scale(x_test, center = x_center, scale = x_scale)),
    center = x_center,
    scale = x_scale
  )
}

tcga_folds <- function(event, nfolds, seed) {
  set.seed(seed)
  fold_id <- integer(length(event))
  event_idx <- sample(which(event == 1L))
  cens_idx <- sample(which(event == 0L))

  event_parts <- split(event_idx, rep(seq_len(nfolds), length.out = length(event_idx)))
  cens_parts <- split(cens_idx, rep(seq_len(nfolds), length.out = length(cens_idx)))

  for (k in seq_len(nfolds)) {
    fold_id[c(event_parts[[as.character(k)]], cens_parts[[as.character(k)]])] <- k
  }

  fold_id
}
