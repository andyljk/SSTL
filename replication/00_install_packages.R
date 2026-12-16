# Rscript 00_install_packages.R [sstl | comparisons | ovarian | tcga | all]
args <- commandArgs(TRUE)
part <- if (length(args)) args[1] else "all"
stopifnot(part %in% c("sstl", "comparisons", "ovarian", "tcga", "all"))
options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 1200)

pkgs <- c("remotes", "Rcpp", "RcppArmadillo", "MASS", "rngtools", "extRemes",
          "ggplot2", "patchwork", "survival")
if (part %in% c("comparisons", "all")) {
  pkgs <- c(pkgs, "Mhorseshoe", "truncnorm", "RcppEigen", "glmnet", "glmtrans", "mvtnorm", "hqreg",
            "Matrix", "highs", "transreg", "ptLasso", "rqPen", "conquer", "pqrBayes", "jsonlite")
}
if (part %in% c("ovarian", "tcga", "all")) pkgs <- c(pkgs, "glmnet", "jsonlite")
if (part %in% c("ovarian", "all")) pkgs <- c(pkgs, "BiocManager", "logging")
if (part %in% c("tcga", "all")) pkgs <- c(pkgs, "TCGAretriever", "data.table")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing)) install.packages(missing)

if (!"SSTL" %in% rownames(installed.packages()) || packageVersion("SSTL") != "1.6.1") {
  remotes::install_github("andyljk/SSTL@31770f2b0a3cd900740fa4d2ca7b7359f5a6d28c",
                          upgrade = "never", force = TRUE)
}
if (part %in% c("comparisons", "all")) {
  remotes::install_github("TelescaLab/BLASTreg@a2b4fb9", upgrade = "never")
  pkgs <- c(pkgs, "BLASTreg")

  concert <- "https://raw.githubusercontent.com/RuqianZhang/CONCERT/fea55703c39655a196d3aa5296d1851f0fd53547/"
  sources <- c(
    "CONCERT/src/Linear/Concert.cpp" = paste0(concert, "Linear/Concert.cpp"),
    "CONCERT/src/Binary/Concert-binary.cpp" = paste0(concert, "Binary/Concert-binary.cpp"),
    "TransLasso/src/TransLasso_functions.R" = "https://raw.githubusercontent.com/saili0103/TransLasso/285009edf3e638567474108f823adcc1dc6c7c4a/TransLasso-functions.R"
  )
  for (path in names(sources)) {
    dest <- file.path("Simulations/common/competing_methods", path)
    dir.create(dirname(dest), recursive = TRUE, showWarnings = FALSE)
    download.file(sources[[path]], dest, mode = "wb")
  }
}
if (part %in% c("ovarian", "all")) {
  bio <- c("curatedOvarianData", "genefilter", "impute")
  missing <- setdiff(bio, rownames(installed.packages()))
  if (length(missing)) BiocManager::install(missing, update = FALSE, ask = FALSE)
  pkgs <- c(pkgs, bio)
}
stopifnot(all(pkgs %in% rownames(installed.packages())), packageVersion("SSTL") == "1.6.1")
print(installed.packages()[c("SSTL", pkgs), "Version"])
