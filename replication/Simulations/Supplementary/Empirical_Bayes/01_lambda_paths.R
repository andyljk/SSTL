# Figure S1(a,b). One target study, with the same data for all three fits.
library(SSTL)
stopifnot(packageVersion("SSTL") == "1.6.1")
source("../../common/data_generation.R")
set.seed(714)
beta <- c((2 * rbinom(20, 1, 0.5) - 1) * .5, numeric(180))
X <- MASS::mvrnorm(150, numeric(200), toeplitz(.7^(0:199)))
log_time <- drop(X %*% beta) - extRemes::revd(150, 0, 1)
log_censor <- generate_logC(log_time, .2)
Y <- pmin(log_time, log_censor)
C <- as.integer(log_time <= log_censor)

paths <- list()
scores <- list()
for (method in c("Fixed", "MC-EM", "SA-EM")) {
  if (method == "Fixed") {
    lambda <- rep(200^1.1, 30)
  } else {
    mc <- method == "MC-EM"
    block <- if (mc) 1000 else 10
    fit <- SSTL(X, Y, C = C, log = FALSE, family = "Weibull", slab = "exp",
                EB = TRUE, intercept = FALSE, lambda = 9, N = 10, burn = 5,
                EB_control = list(N = 30000, burn = 1000, K_block = block,
                  gamma_power = if (mc) 0 else .8, lr = if (mc) 1 else .1,
                  schedule = if (mc) 0 else .6, polyak_start = 1),
                sampler = "ESS", ess_ext = FALSE, verbose = 0)
    raw <- as.numeric(fit$EB$mc.lam)
    steps <- seq_along(raw) * block
    smooth <- if (mc) raw else vapply(seq_along(raw), function(i) mean(raw[max(1, i - 499):i]), numeric(1))
    paths[[method]] <- data.frame(method, steps, raw, smooth)
    lambda <- raw[steps %% 1000 == 0]
  }
  state <- list()
  for (i in seq_along(lambda)) {
    burn <- if (i == 1) 2000 else 100
    N <- burn + 8000
    fit <- do.call(SSTL, c(list(X = X, Y = Y, C = C, log = FALSE, family = "Weibull",
                   slab = "exp", intercept = FALSE, EB = FALSE, lambda = lambda[i],
                   N = N, burn = burn, verbose = 0, debug = TRUE,
                   sampler = "ESS", ess_ext = FALSE), state))
    state <- list(b.c = fit$mc_b[N, ], xi = fit$mc_tau[N], sd_y = fit$mc_sigma[N])
    scores[[length(scores) + 1L]] <- data.frame(method, steps = 1000 * i, lambda = lambda[i],
                                               MRSE = sum((fit$post_mean - beta)^2) / sum(beta^2))
  }
}
write.table(do.call(rbind, paths), "lambda_paths.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
write.table(do.call(rbind, scores), "lambda_scores.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
