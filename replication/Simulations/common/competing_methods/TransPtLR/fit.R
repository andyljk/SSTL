# Trans-PtLR of Pan, Gao, Wei, Yu, Qin & Wang (2025, PLOS Comput Biol 21(1): e1012739): l1-penalized
# linear regression with t errors (EM, nu estimated), three-step transfer (source fit, target
# correction delta, pooled refit) and source detection by 2-fold validation log-likelihood (Algorithm 3).
# Authors' S1 Code (src/code/Transfer learning.R, src/code/updatebeta.cpp; two functions replaced, see
# below), called as in the demo at the bottom of that script: method = "t", lambda grid seq(0.01, 0.5, 0.05) (source fits use the code's
# default grid seq(0.01, 0.95, 0.05)), 5-fold CV for lambda, detection_kfold = 2, threshold t = 0.1
# (the paper's value). No intercept (none in the authors' model). Point estimate, no intervals;
# selection = round(beta, 3) != 0.
ptlr_dir <- "Simulations/common/competing_methods/TransPtLR/src/code"
ptlr_env <- new.env()
sys.source(file.path(ptlr_dir, "Transfer learning.R"), envir = ptlr_env)
Rcpp::sourceCpp(file.path(ptlr_dir, "updatebeta.cpp"), env = ptlr_env,
                cacheDir = file.path(tempdir(), "ptlr"))
# Two changes to the authors' code.
# (1) PLR_CV picks lambda by which(L_mean == max(L_mean)). With p = 500 and the 40-subject training folds
# of the detection step, the EM fit at the smallest lambda (0.01) interpolates and collapses to
# sigma^2 = 0, tau = 0, beta = 0; its validation t log-likelihood is then -Inf, but the code computes it as
# Inf * 0 = NaN, max() returns NaN, no lambda is picked and updatebeta() stops with "Expecting a single
# value: [extent=0]". Here the pick is which.max(L_mean), which skips NaN (i.e. treats it as the -Inf it
# should be) and is otherwise identical (first maximizer). Rest of PLR_CV unchanged.
ptlr_env$PLR_CV <- function(n, x, y, method, tek = 100, tol = 0.01,
                            lambda.interval = seq(0.01, 0.95, 0.05), lambda_kfold = 5) {
  data_split <- kfold_split(n = n, x = x, y = y, kfold = lambda_kfold)
  L_mean <- c()
  for (lambda in lambda.interval) {
    L_c <- c()
    for (i in 1:lambda_kfold) {
      traindata <- data_split$traindataset[[i]]
      testdata <- data_split$testdataset[[i]]
      model <- PLR(n = traindata$n, x = traindata$x, y = traindata$y, method = method, lambda = lambda)
      L <- loss(testdata, model, method)
      L_c <- c(L_c, L)
    }
    L_mean <- c(L_mean, mean(L_c))
  }
  opt.lambda <- lambda.interval[which.max(L_mean)]
  model <- PLR(n, x, y, method = method, lambda = opt.lambda)
  model$opt.lambda <- opt.lambda
  model$L <- L_mean
  return(model)
}
environment(ptlr_env$PLR_CV) <- ptlr_env
# (2) Their kfold_split ends with set.seed(NULL), which reseeds R's generator from the clock at every
# call, so fits are not reproducible and the random stream of whatever runs next is replaced. This is
# their kfold_split without that line.
ptlr_env$kfold_split <- function(n, x, y, kfold, seed = NULL) {
  if (is.null(seed) == F) { set.seed(seed) }
  index <- split(1:n, sample(rep(1:kfold, n / kfold)))
  traindataset <- list()
  testdataset <- list()
  for (i in 1:kfold) {
    test_index <- index[[i]]
    testdata <- list(n = length(test_index), y = y[test_index], x = x[test_index, ])
    train_index <- unlist(index[-i])
    traindata <- list(n = length(train_index), y = y[train_index], x = x[train_index, ])
    traindataset[[i]] <- traindata
    testdataset[[i]] <- testdata
  }
  return(list(traindataset = traindataset, testdataset = testdataset))
}

fit_TransPtLR <- function(dat) {
  lambda.interval <- seq(0.01, 0.5, 0.05)
  tgt <- list(n = nrow(dat$target$x), x = dat$target$x, y = dat$target$y)
  srcs <- lapply(dat$sources, function(s) list(n = nrow(s$x), x = s$x, y = s$y))
  det <- ptlr_env$source_detection(tgt, srcs, method = "t", detection_kfold = 2, t.threshold = 0.1,
                                   lambda.interval = lambda.interval)
  model0 <- ptlr_env$PLR_CV(n = tgt$n, x = tgt$x, y = tgt$y, method = "t", lambda.interval = lambda.interval)
  fit <- ptlr_env$TL(tgt, det$A, "t", model0, lambda.interval = lambda.interval)
  beta <- as.numeric(fit$beta)
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, length(beta)),
       upper = rep(NA, length(beta)),
       info = list(kept = which(det$T_index), L0 = det$L0_mean, Lk = det$Lk_mean,
                   lambda = fit$opt.lambda, nu = fit$nuhat, sigma2 = fit$sigma))
}
