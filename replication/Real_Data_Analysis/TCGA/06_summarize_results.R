files <- list.files("results", pattern = "[.]tsv$", full.names = TRUE)
x <- do.call(rbind, lapply(files, read.delim))
stopifnot(!anyDuplicated(x[c("target", "method", "fold")]))
by_study <- x[c("target", "method")]
tab <- aggregate(x[c("IBS", "C_index")], by_study, mean)
sd_fold <- aggregate(x[c("IBS", "C_index")], by_study, sd)
tab$IBS_sd <- sd_fold$IBS
tab$C_index_sd <- sd_fold$C_index
tab$folds <- aggregate(x["fold"], by_study, length)$fold
tab <- tab[c("target", "method", "folds", "IBS", "IBS_sd", "C_index", "C_index_sd")]
print(tab, digits = 3, row.names = FALSE)
write.table(tab, "Table_2.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
