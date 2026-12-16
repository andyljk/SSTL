# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../..")
methods <- c("exp", "nlp", "poly", "pool", "TO")
source("Simulations/common/run_settings.R")
RNGkind("L'Ecuyer-CMRG")
source(file.path(out, "data_generation.R"))

for (s0 in c(10L, 5L, 20L)) for (fit in methods) for (h in (if (fit == "TO") -1L else 0:10)) {
  A <- seq_len(s0)
  tl <- fit %in% c("exp", "nlp", "poly")
  for (r in first:last) {
    message("s0 = ", s0, "  ", fit, "  K0 = ", h, "  replicate ", r)
    d <- if (fit == "TO") gaussian_inform(s0, 1L, r, 1L) else balanced_data(s0, h, r, 60L)
    eb <- list(N = 8000, burn = 1000, gamma_power = .8, K_block = 10,
               schedule = .5, polyak_start = .9, S.max = if (tl) 500 else 50)
    a <- list(X = d$X[[1]], Y = d$Y[[1]], family = "Gaussian", slab = if (tl) fit else "nlp",
              EB = TRUE, intercept = FALSE, sampler = "AGESS", ess_ext = TRUE,
              N = 20000, burn = 10000, verbose = 0, lambda = if (tl) sqrt(500) else 9)
    if (tl) {
      a$X_s <- d$X[-1]
      a$Y_s <- d$Y[-1]
      a$lambda_s <- rep(sqrt(500), 10L)
      eb$warm_start <- FALSE
    }
    if (fit == "pool") {
      a$X <- do.call(rbind, d$X)
      a$Y <- unlist(d$Y, use.names = FALSE)
    }
    a$EB_control <- eb
    m <- do.call(SSTL, a)
    ci <- m$post_interval[A, , drop = FALSE]
    matching <- if (fit == "TO") NA else rowSums((d$b_s == d$beta)[A, , drop = FALSE])
    row <- data.frame(s0, h, fit, replicate = r, j = A, matching, width = ci[,2] - ci[,1],
                      MRSE = sum((m$post_mean - d$beta)^2) / sum(d$beta^2),
                      Brier = mean((m$pip - (d$beta != 0))^2))
    rm(m)
    write.table(row, file.path(results, sprintf("s%d_%s_h%d_%03d.tsv", s0, fit, h, r)),
                sep = "\t", quote = FALSE, row.names = FALSE)
  }
}
