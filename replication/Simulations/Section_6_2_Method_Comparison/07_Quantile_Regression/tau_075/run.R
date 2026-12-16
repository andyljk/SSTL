# Run from this scenario directory using Rscript run.R [first] [last] [method].
out <- getwd()
setwd("../../../..")
model <- "Quantile"
error <- "t3"
tau <- 0.75
censoring <- 0
methods <- c("exp", "nlp", "poly", "QR_HuangWangWu", "QR_ZhangZhu", "QR_Jin", "QR_rqPen_TO", "QR_Bayes_TO")
source("Simulations/common/run_comparison.R")
