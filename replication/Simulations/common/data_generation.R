library(MASS)
library(extRemes)

rep_seeds <- rngtools::RNGseq(100, 714)

generate_logC <- function(logT, target_pct) {
  # Copied from the Experiment_3 scripts: exponential censoring with the rate solving
  # mean(P(C < T_i)) = target_pct.
  if (target_pct == 0) return(rep(Inf, length(logT)))
  T_time <- as.numeric(exp(logT))
  obj_fn <- function(lambda) mean(1 - exp(-lambda * T_time)) - target_pct
  opt <- uniroot(obj_fn, interval = c(1e-10, 1e5), extendInt = "yes")
  log(rexp(length(T_time), rate = opt$root))
}

draw_response <- function(model, eta, cens) {
  n <- length(eta)
  if (model == "LM") return(list(y = as.numeric(eta + rnorm(n)), d = NULL))
  if (model == "Logistic") return(list(y = rbinom(n, 1, plogis(as.numeric(eta))), d = NULL))
  if (model == "Poisson") return(list(y = rpois(n, exp(as.numeric(eta))), d = NULL))
  if (model %in% c("Quantile", "StudentT")) return(list(y = as.numeric(eta + rt(n, 3)), d = NULL))
  if (model == "Survival") {
    logT <- eta - revd(n, 0, 1)
    logC <- generate_logC(logT, cens)
    return(list(y = as.numeric(pmin(logT, logC)), d = as.integer(logT <= logC)))
  }
  stop("unknown model ", model)
}

generate_data <- function(model, K, r, error = "t3", p_0 = 10, cens = 0) {
  RNGkind("L'Ecuyer-CMRG")
  assign(".Random.seed", rep_seeds[[r]], envir = globalenv())
  p <- 500
  # Table 1B fixes the expected event counts. Figure S1 fixes the cohort sizes.
  n_t <- if (model == "Survival" && p_0 == 10) round(100 / (1 - cens)) else 100
  n_s <- if (model == "Survival" && p_0 == 10) round(200 / (1 - cens)) else 200
  Sigma <- toeplitz(0.7^(0:(p - 1)))
  good <- seq_len(K %/% 2)
  signal <- if (model %in% c("Logistic", "Poisson", "Quantile")) 1 else 0.5
  b_T <- c((2 * rbinom(p_0, 1, 0.5) - 1) * signal, numeric(p - p_0))
  X_T <- mvrnorm(n_t, mu = rep(0, p), Sigma = Sigma)
  if (model == "Poisson") {
    X_T <- pmax(pmin(X_T,0.5),-0.5)
    tgt <- list(y=qpois(runif(n_t), exp(drop(X_T %*% b_T))),d=NULL)
  } else tgt <- draw_response(model, X_T %*% b_T, cens)

  b_s <- matrix(NA, p, K)
  sources <- vector("list", K)
  for (s in 1:K) {
    if (s %in% good) b_s[, s] <- b_T
    else b_s[, s] <- c(b_T[1:(p_0 %/% 2)], (2 * rbinom(2 * p_0, 1, 0.5) - 1) * signal,
                       rep(0, p - p_0 %/% 2 - 2 * p_0))
    X_s <- mvrnorm(n_s, mu = rep(0, p), Sigma = Sigma)
    if (model == "Poisson") {
      X_s <- pmax(pmin(X_s,0.5),-0.5)
      src <- list(y=qpois(runif(n_s), exp(drop(X_s %*% b_s[,s]))),d=NULL)
    } else src <- draw_response(model, X_s %*% b_s[, s], cens)
    sources[[s]] <- list(x = X_s, y = src$y, d = src$d)
  }
  dat <- list(target = list(x = X_T, y = tgt$y, d = tgt$d), sources = sources, beta = b_T, b_s = b_s,
       model = model, K = K, rep = r, cens = cens)
  seed <- .Random.seed
  if(error!="t3"){
    set.seed(if(error=="CN") 410000+r else 420000+r)
    n = 100+200*8
    e = if(error=="CN") rnorm(n,sd=sqrt(1+9*rbinom(n,1,.1))) else
      (abs(rnorm(n))+rnorm(n))/sqrt(2*rchisq(n,5)/5) - 4*sqrt(5/2)/(3*pi)
    dat$target$y = drop(dat$target$x %*% dat$beta) + e[1:100]
    for(k in seq_len(K)){
      dat$sources[[k]]$y = drop(dat$sources[[k]]$x %*% dat$b_s[,k]) + e[100+(k-1)*200+1:200]
    }
  }
  assign(".Random.seed", seed, envir = .GlobalEnv)
  dat
}
