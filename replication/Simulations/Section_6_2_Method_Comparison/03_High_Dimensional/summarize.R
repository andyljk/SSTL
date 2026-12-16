library(ggplot2)
x <- do.call(rbind, lapply(list.files("results", pattern = "[.]tsv$", full.names = TRUE), read.delim))
tab <- aggregate(MRSE ~ method + K + h, x, mean)
tab$se <- aggregate(MRSE ~ method + K + h, x, function(z) sd(z) / sqrt(length(z)))$MRSE
tab$n <- aggregate(MRSE ~ method + K + h, x, length)$MRSE
print(tab)
write.table(tab, "summary.tsv", sep = "\t", row.names = FALSE, quote = FALSE)
fig <- ggplot(tab, aes(K, MRSE, color = method, shape = method)) +
  geom_point() + geom_errorbar(aes(ymin = MRSE - se, ymax = MRSE + se), width = .2) +
  facet_wrap(~h, labeller = label_both) + scale_x_continuous(breaks = seq(2, 10, 2)) +
  labs(x = "Number of sources", color = NULL, shape = NULL) + theme_bw() + theme(legend.position = "bottom")
if (length(unique(tab$K)) > 1) fig <- fig + geom_line()
ggsave("Figure_S4.pdf", fig, width = 9, height = 4.5)
