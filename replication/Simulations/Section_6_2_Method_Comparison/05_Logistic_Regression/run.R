# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../..")
model <- "Logistic"
error <- "t3"
tau <- NA
censoring <- 0
methods <- c("exp", "nlp", "poly", "GLMtrans", "CONCERT", "TransHDGLM", "transreg", "ptLasso", "DSL")
source("Simulations/common/run_comparison.R")
