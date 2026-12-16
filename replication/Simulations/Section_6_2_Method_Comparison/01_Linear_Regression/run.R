# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../..")
model <- "LM"
error <- "t3"
tau <- NA
censoring <- 0
methods <- c("exp", "nlp", "poly", "BLAST", "GLMtrans", "CONCERT", "TransLasso")
source("Simulations/common/run_comparison.R")
