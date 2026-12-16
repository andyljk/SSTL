# TransSurv (Qu, Zhang, Nathanson, Fang, Li & Wang 2026, Briefings in Bioinformatics, bbag532):
# target-centered L1 Cox model with compatibility screening of the sources. The fit runs in Python
# via transsurv_fit.py and the authors’ tc_cox solver.
# TransSurv is a Cox model. For the Weibull AFT log T = X beta + eps with eps standard minimum
# extreme value (scale 1), the hazard is exp(-X beta) t^0, so the Cox log hazard ratio is
# -beta: we report beta = -omega (same convention as our Transfer Cox script).
# dat$target$y and dat$sources[[k]]$y are log times; exp() gives the times (the Cox fit only uses
# their order).

fit_TransSurv <- function(dat) {
  dir_m <- normalizePath("Simulations/common/competing_methods/TransSurv")
  td <- tempfile("transsurv_")
  dir.create(td)
  on.exit(unlink(td, recursive = TRUE))
  cohorts <- c(list(dat$target), dat$sources)
  for (k in seq_along(cohorts)) {
    writeBin(as.numeric(cohorts[[k]]$x), file.path(td, sprintf("x%d.bin", k - 1)))
    writeBin(as.numeric(exp(cohorts[[k]]$y)), file.path(td, sprintf("t%d.bin", k - 1)))
    writeBin(as.numeric(cohorts[[k]]$d), file.path(td, sprintf("e%d.bin", k - 1)))
  }
  write.table(t(sapply(cohorts, function(co) dim(co$x))), file.path(td, "dims.txt"),
              row.names = FALSE, col.names = FALSE)
  log <- system2(Sys.getenv("SSTL_PYTHON", "python3"), shQuote(c(file.path(dir_m, "transsurv_fit.py"), td)),
                 stdout = TRUE, stderr = TRUE)
  status <- attr(log, "status")
  if (!is.null(status)) stop("transsurv_fit.py failed:\n", paste(log, collapse = "\n"))
  p <- ncol(dat$target$x)
  omega <- readBin(file.path(td, "omega.bin"), "double", p)
  info <- jsonlite::fromJSON(file.path(td, "info.json"))
  beta <- -omega
  list(beta = beta, sel = as.numeric(round(beta, 3) != 0), lower = rep(NA, p), upper = rep(NA, p),
       info = list(retained = info$retained, ranking = info$ranking, D = info$D,
                   c_omega = info$c_omega, c_delta = info$c_delta, cv_cindex = info$cv_cindex,
                   nz_delta = info$nz_delta, final_iters = info$final_iters, seconds = info$seconds,
                   cv = info$cv, log = log))
}
