# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../..")
model <- "Survival"
error <- "t3"
tau <- NA
censoring <- 0.3
methods <- c("exp", "nlp", "poly", "TransAFT", "TransferCox", "TransSurv")
source("Simulations/common/run_comparison.R")
