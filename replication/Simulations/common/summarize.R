files <- list.files("results", pattern = "[.]tsv$", full.names = TRUE)
x <- do.call(rbind, lapply(files, read.delim))
x$Brier100 <- 100 * x$Brier
cols <- c("MRSE", "Brier100", "F1", "Cov1", "Cov0", "Len1", "Len0", "Int1", "Int0", "Intall")
tab <- aggregate(x[cols], x[c("method", "K")], mean)
tab$n <- aggregate(x["replicate"], x[c("method", "K")], length)$replicate
print(tab, digits = 4, row.names = FALSE)
write.table(tab, "summary.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
