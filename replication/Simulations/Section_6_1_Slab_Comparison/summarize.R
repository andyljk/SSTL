library(ggplot2)
library(patchwork)
x <- do.call(rbind, lapply(list.files("results", pattern = "[.]tsv$", full.names = TRUE), read.delim))
v <- subset(x, j == 1)
to <- subset(v, fit == "TO")
v <- subset(v, fit != "TO")
if (nrow(to)) for (k in 0:10) v <- rbind(v, transform(to, h = k))
by_cell <- v[c("s0", "h", "fit")]
scores <- aggregate(v[c("MRSE", "Brier")], by_cell, mean)
se <- aggregate(v[c("MRSE", "Brier")], by_cell, function(z) sd(z) / sqrt(length(z)))
scores$mrse_se <- se$MRSE
scores$brier_se <- se$Brier
scores$n <- aggregate(v["replicate"], by_cell, length)$replicate
write.table(scores, "summary.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
print(scores)
intervals <- subset(x, fit == "nlp" & h == 5 & matching %in% c(6, 8, 10))
if (nrow(intervals)) {
  bars <- aggregate(width ~ s0 + matching, intervals, mean)
  write.table(bars, "intervals.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
  for (sizes in list(10, c(5, 20))) {
    d <- subset(scores, s0 %in% sizes)
    b <- subset(bars, s0 %in% sizes)
    if (!nrow(b)) next
    cols <- c(exp = "#CF3F3B", nlp = "#1E69B1", poly = "#268650", pool = "#20292F", TO = "#747E88")
    p <- ggplot(d, aes(h, colour = fit, group = fit)) +
      scale_color_manual(values = cols, labels = c(exp="exp", nlp="nlp", poly="poly", pool="Pooled", TO="Target only")) +
      scale_x_continuous(breaks = 0:10) +
      labs(x = expression(paste("Homogeneous sources (", K[0], ")")), colour = NULL) +
      facet_grid(s0 ~ ., labeller = label_both) + theme_bw()
    if (length(unique(d$h)) > 1) p <- p + geom_line()
    a <- p + aes(y = MRSE) + geom_point() +
      geom_errorbar(aes(ymin = MRSE - mrse_se, ymax = MRSE + mrse_se), width = .15) +
      labs(title = "(a) Coefficient estimation")
    brier <- p + aes(y = Brier) + geom_point() +
      geom_errorbar(aes(ymin = Brier - brier_se, ymax = Brier + brier_se), width = .15) +
      labs(title = "(b) Variable selection")
    if (all(d$MRSE > 0) && all(d$MRSE > d$mrse_se, na.rm = TRUE)) a <- a + scale_y_log10()
    if (all(d$Brier > 0) && all(d$Brier > d$brier_se, na.rm = TRUE)) brier <- brier + scale_y_log10()
    width <- ggplot(b, aes(factor(matching), width)) + geom_col(width = .42, fill = "#1E69B1") +
      facet_grid(s0 ~ ., labeller = label_both) + theme_bw() +
      labs(title = "(c) Interval length", x = "Informative sources", y = "Average interval length")
    fig <- (a | brier | width) + plot_layout(guides = "collect") & theme(legend.position = "top")
    ggsave(if (length(sizes) == 1) "Figure_2.pdf" else "Figure_S3.pdf", fig,
           width = 12, height = if (length(sizes) == 1) 4.6 else 7)
  }
}
