# Run the numbered scripts from Ovarian or TCGA.
out <- getwd()
setwd("../..")
library(survival)
source("Real_Data_Analysis/common/folds.R")
source("Real_Data_Analysis/common/survival_metrics.R")
if ("SSTL" %in% methods) {
  library(SSTL)
  stopifnot(packageVersion("SSTL") == "1.6.1")
}
if ("Trans-AFT" %in% methods) source("Real_Data_Analysis/common/TransAFT.R")
if ("TransferCox" %in% methods)
  Rcpp::sourceCpp("Simulations/common/competing_methods/TransferCox/src/transfer_cox_rcpp.cpp")
if ("TransSurv" %in% methods) source("Simulations/common/competing_methods/TransSurv/fit.R")

ovarian <- cohort == "Ovarian"
input <- if (ovarian) "Ovarian_Cancer_CoxScreened_Top500_NTLInputs_alt.rds" else "TCGA_OS_CoxScreened_Top500_NTLInputs_alt.rds"
studies <- readRDS(file.path(out, "Prepared_Data", input))$target_prepared
targets <- names(studies)
source_pool <- if (ovarian) targets else c("BLCA", "HNSC", "KIRC", "LAML", "LUAD", "SARC", "STAD", "THCA", "UCEC")
args <- commandArgs(TRUE)
if (length(args)) {
  stopifnot(all(args %in% targets))
  targets <- args
}
results <- file.path(out, "results")
dir.create(results, showWarnings = FALSE)
seed <- 714L
for (target_name in targets) {
  target_idx <- match(target_name, source_pool)
  target <- studies[[target_name]]$target_data
  sources <- studies[[target_name]]$source_data
  fold_id <- if (ovarian) make_balanced_folds(target$c, 5, seed) else tcga_folds(target$c, 5, seed + target_idx)
  for (method in methods) for (fold in 1:5) {
    message(target_name, "  ", method, "  fold ", fold)
    train <- which(fold_id != fold)
    test <- which(fold_id == fold)
    x_train <- target$x[train, , drop = FALSE]
    x_test <- target$x[test, , drop = FALSE]
    if (ovarian) {
      scaled <- standardize_from_train(x_train, x_test)
      x_train <- scaled$x_train
      x_test <- scaled$x_test
    }
    y_train <- target$y_log_time[train]
    y_train_time <- target$y_time[train]
    y_test_time <- target$y_time[test]
    c_train <- target$c[train]
    c_test <- target$c[test]
    set.seed(seed + target_idx * 1000L + fold * 10L)
    if (method == "SSTL") {
      set.seed(seed + 300000L + target_idx * 1000L + fold * 10L + 3L)
      fit <- SSTL(X = x_train, Y = y_train, C = c_train, log = FALSE,
                  X_s = lapply(sources, `[[`, "x"), Y_s = lapply(sources, `[[`, "y_log_time"),
                  C_s = lapply(sources, `[[`, "c"), family = "Weibull", slab = "nlp",
                  lambda = 9, lambda_s = rep(3, length(sources)), intercept = TRUE,
                  EB = TRUE, EB_control = list(N = 5000, burn = 1000, gamma_power = .8,
                    lr = .1, K_block = 10, schedule = .5, polyak = TRUE, polyak_start = .9,
                    warm_start = TRUE, S.max = 100),
                  N = 25000, burn = 5000, sampler = "AGESS", ess_ext = TRUE, verbose = 0)
      keep <- (fit$burn + 1L):nrow(fit$MC_beta)
      pred_log_time <- drop(mean(fit$MC_b0_T[keep]) + x_test %*% fit$post_mean)
      sigma_hat <- mean(fit$mc_sig_T[keep])
      rm(fit)
    } else if (method %in% c("Lasso-AFT", "Trans-AFT")) {
      transfer <- method == "Trans-AFT"
      set.seed(seed + target_idx * 100L + fold * 10L + if (transfer) 3L else 1L)
      blocks <- list(km_weight_center_block(x_train, y_train, c_train))
      if (transfer) {
        blocks <- c(blocks, lapply(sources, function(z) km_weight_center_block(z$x, z$y_log_time, z$c)))
      }
      fit <- trans_aft_fit(do.call(rbind, lapply(blocks, `[[`, "x")), unlist(lapply(blocks, `[[`, "y")),
                           n0 = nrow(x_train), nk = if (transfer) mean(sapply(sources, function(z) nrow(z$x))) else 0,
                           K = length(blocks) - 1L)
      b0 <- blocks[[1]]$y_bar - sum(blocks[[1]]$x_bar * fit$beta)
      pred_log_time <- drop(b0 + x_test %*% fit$beta)
      sigma_hat <- estimate_sigma(y_train, c_train, drop(b0 + x_train %*% fit$beta))
    } else if (method == "TransferCox") {
      source("Real_Data_Analysis/common/TransferCox.R")
    } else if (method == "TransSurv") {
      dat <- list(target = list(x = x_train, y = y_train, d = c_train),
                  sources = lapply(sources, function(z) list(x = z$x, y = log(z$y_time), d = z$c)))
      fit <- fit_TransSurv(dat)
      pred_train_risk <- -drop(x_train %*% fit$beta)
      pred_test_risk <- -drop(x_test %*% fit$beta)
    }

    eval_times <- sort(unique(y_test_time[c_test == 1L & y_test_time > 0]))
    if (method %in% c("TransferCox", "TransSurv")) {
      c_index <- cox_c_index(y_test_time, c_test, pred_test_risk)
      prob <- breslow_survival(y_train_time, c_train, pred_train_risk, pred_test_risk, eval_times)
    } else {
      c_index <- concordance(Surv(y_test_time, c_test) ~ pred_log_time)$concordance
      prob <- weibull_aft_survival(eval_times, pred_log_time, sigma_hat)
    }
    censor_fit <- survfit(Surv(y_train_time, 1L - c_train) ~ 1)
    brier <- ipcw_brier_score(y_test_time, c_test, prob, eval_times, censor_fit)
    ibs <- sum(diff(eval_times) * (head(brier, -1L) + tail(brier, -1L)) / 2) / diff(range(eval_times))
    row <- data.frame(target = target_name, method, fold, IBS = ibs, C_index = c_index)
    write.table(row, file.path(results, sprintf("%s_%s_%d.tsv", target_name, method, fold)),
                sep = "\t", quote = FALSE, row.names = FALSE)
  }
}
