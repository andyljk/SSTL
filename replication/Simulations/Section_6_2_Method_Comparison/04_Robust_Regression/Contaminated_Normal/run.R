# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../../..")
model <- "StudentT"
error <- "CN"
tau <- NA
censoring <- 0
methods <- c("exp", "nlp", "poly", "TransPtLR", "Huber_YuanRen")
source("Simulations/common/run_comparison.R")
