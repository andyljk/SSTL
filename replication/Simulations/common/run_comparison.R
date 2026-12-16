source("Simulations/common/run_settings.R")
source("Simulations/common/data_generation.R")
source("Simulations/common/evaluation_metrics.R")
family <- switch(model, LM = "Gaussian", Survival = "Weibull", StudentT = "Student-t", model)

for (method in methods) {
  sstl <- method %in% c("exp", "nlp", "poly")
  if (!sstl) {
    source(file.path("Simulations/common/competing_methods", method, "fit.R"))
    fit_method <- get(paste0("fit_", method))
  }
  for (K in c(2, 8)) for (r in first:last) {
    message(model, "  ", method, "  K = ", K, "  replicate ", r)
    dat <- generate_data(model, K, r, error, cens = censoring)
    if (sstl) {
      eb <- list(N = 8000, burn = 1000, gamma_power = 0.8, K_block = 10,
                 schedule = 0.5, polyak_start = 0.9, warm_start = FALSE)
      if (model != "Survival") eb$S.max <- 500
      fit <- do.call(SSTL, c(list(
        X = dat$target$x, Y = dat$target$y,
        X_s = lapply(dat$sources, `[[`, "x"), Y_s = lapply(dat$sources, `[[`, "y"),
        family = family, slab = method, EB = TRUE, EB_control = eb,
        lambda = sqrt(500), lambda_s = rep(sqrt(500), K),
        N = 20000, burn = 10000, intercept = TRUE, verbose = 0,
        sampler = "AGESS", ess_ext = TRUE),
        if (model == "Survival") list(C = dat$target$d, C_s = lapply(dat$sources, `[[`, "d"), log = FALSE),
        if (model == "Quantile") list(quantile_level = tau),
        if (model == "StudentT") list(df = 4)))
      metrics <- sim_metrics(fit$post_mean, fit$pip, fit$post_interval[,1], fit$post_interval[,2], dat$beta)
      rm(fit)
    } else {
      fit <- if (model == "Quantile") fit_method(dat, tau) else fit_method(dat)
      metrics <- sim_metrics(fit$beta, fit$sel, fit$lower, fit$upper, dat$beta)
    }
    row <- data.frame(method, K, replicate = r, t(metrics))
    write.table(row, file.path(results, sprintf("%s_K%d_%03d.tsv", method, K, r)),
                sep = "\t", row.names = FALSE, quote = FALSE)
  }
}
