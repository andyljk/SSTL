# Figure S1(c,d). Four sources, of which two are homogeneous.
out <- getwd()
setwd("../../..")
methods <- c("exp", "nlp", "poly")
source("Simulations/common/run_settings.R")
source("Simulations/common/data_generation.R")
for (slab in methods) for (eb in c(FALSE, TRUE)) for (r in first:last) {
  message(slab, "  EB = ", eb, "  replicate ", r)
  d <- generate_data("Survival", 4L, r, p_0 = 20, cens = .20)
  N <- if (slab == "nlp") 80000 else 20000
  if (!eb) N <- N + 2000
  fit <- SSTL(d$target$x, d$target$y, X_s = lapply(d$sources, `[[`, "x"), Y_s = lapply(d$sources, `[[`, "y"),
              C = d$target$d, C_s = lapply(d$sources, `[[`, "d"), log = FALSE,
              family = "Weibull", slab = slab, EB = eb, N = N, burn = N - 10000,
              lambda = if (eb) 9 else 500^1.2,
              lambda_s = if (eb) c(rep(500^1.2, 2), 10, 10) else rep(500^1.2, 4),
              EB_control = list(N = if (slab == "nlp") 100000 else 30000, burn = 10000,
                                gamma_power = .8, K_block = 10, schedule = .5, polyak_start = .9),
              sampler = "ESS", ess_ext = TRUE, verbose = 0)
  row <- data.frame(slab, EB = eb, replicate = r,
                    MRSE = sum((fit$post_mean - d$beta)^2) / sum(d$beta^2),
                    Brier = mean((fit$pip - (d$beta != 0))^2))
  rm(fit)
  write.table(row, file.path(results, sprintf("%s_%s_%03d.tsv", slab, eb, r)),
              sep = "\t", quote = FALSE, row.names = FALSE)
}
