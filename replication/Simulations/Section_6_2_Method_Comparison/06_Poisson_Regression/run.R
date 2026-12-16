# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../..")
model <- "Poisson"
error <- "t3"
tau <- NA
censoring <- 0
methods <- c("exp", "nlp", "poly", "GLMtrans", "TransHDGLM", "DSL")
source("Simulations/common/run_comparison.R")
