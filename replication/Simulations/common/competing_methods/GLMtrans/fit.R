# GLMtrans (Tian & Feng 2023, JASA), CRAN package glmtrans, default settings
# (transfer.source.id = "auto", intercept = TRUE, cv.glmnet tuning). Intervals from
# glmtrans_inf (debiased, 95%). Select a variable when its interval excludes zero.
library(glmtrans)

fit_GLMtrans <- function(dat) {
  fam <- c(LM = "gaussian", Logistic = "binomial", Poisson = "poisson")[[dat$model]]
  target <- list(x = dat$target$x, y = dat$target$y)
  source <- lapply(dat$sources, function(s) list(x = s$x, y = s$y))
  fit <- glmtrans(target, source, family = fam)
  ci <- glmtrans_inf(target = target, source = source, family = fam, beta.hat = unname(fit$beta),
                     nodewise.transfer.source.id = fit$transfer.source.id)
  p <- ncol(dat$target$x)
  CI <- ci$CI[nrow(ci$CI) - (p - 1):0, ]   # slopes (drops the intercept row if present)
  list(beta = as.numeric(fit$beta[-1]), sel = as.numeric(!(CI$lb <= 0 & CI$ub >= 0)),
       lower = as.numeric(CI$lb), upper = as.numeric(CI$ub),
       info = list(transfer.source.id = fit$transfer.source.id, n_ci_rows = nrow(ci$CI)))
}
