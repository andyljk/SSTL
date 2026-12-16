args <- commandArgs(TRUE)
first <- if (length(args)) as.integer(args[1]) else 1L
last <- if (length(args) >= 2) as.integer(args[2]) else 100L
stopifnot(first >= 1, last <= 100, first <= last)
if (length(args) >= 3) {
  stopifnot(args[3] %in% methods)
  methods <- args[3]
}
results <- file.path(out, "results")
dir.create(results, showWarnings = FALSE)
library(SSTL)
stopifnot(packageVersion("SSTL") == "1.6.1")
