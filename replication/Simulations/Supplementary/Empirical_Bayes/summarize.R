library(ggplot2)
library(patchwork)
paths <- read.delim("lambda_paths.tsv")
scores <- read.delim("lambda_scores.tsv")
x <- do.call(rbind, lapply(list.files("results", pattern = "[.]tsv$", full.names = TRUE), read.delim))
tab <- aggregate(cbind(MRSE, Brier) ~ slab + EB, x, mean)
tab$n <- aggregate(replicate ~ slab + EB, x, length)$replicate
print(tab)
write.table(tab, "summary.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
a <- ggplot(paths, aes(steps, smooth, colour = method)) + geom_line() +
  labs(x = "MCMC iterations", y = expression(lambda), title = "(a) Optimization", colour = NULL)
b <- ggplot(aggregate(MRSE ~ method, scores, mean), aes(method, MRSE)) +
  geom_col(fill = "#1E69B1") + labs(x = NULL, title = "(b) Estimation error")
p <- ggplot(tab, aes(slab, fill = EB)) + labs(x = "Slab")
c1 <- p + geom_col(aes(y = MRSE), position = "dodge") + labs(title = "(c) Coefficient estimation")
d <- p + geom_col(aes(y = Brier), position = "dodge") + labs(title = "(d) Variable selection")
fig <- ((a | b) / (c1 | d)) + plot_layout(guides = "collect") & theme_bw()
ggsave("Figure_S1.pdf", fig, width = 10, height = 7)
