library(TCGAretriever)
library(data.table)
library(survival)

options(timeout = 1200)

output_dir <- "Prepared_Data"
n_screened_genes <- 500L
unsupervised_m_grid <- seq(1, 0, by = -0.05)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

study_info <- data.frame(
  cohort = c("BLCA", "HNSC", "KIRC", "LAML", "LUAD", "SARC", "STAD", "THCA", "UCEC"),
  study_id = c(
    "blca_tcga_pub", "hnsc_tcga_pub", "kirc_tcga_pub",
    "laml_tcga_pub", "luad_tcga_pub", "sarc_tcga_pub",
    "stad_tcga_pub", "thca_tcga_pub", "ucec_tcga_pub"
  ),
  stringsAsFactors = FALSE
)
study_info$profile_id <- paste0(study_info$study_id, "_rna_seq_v2_mrna")
study_info$expression_url <- paste0(
  "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/",
  study_info$study_id,
  "/data_mrna_seq_v2_rsem.txt"
)

excluded_studies <- data.frame(
  study_id = c("kich_tcga_pub", "prad_tcga_pub", "pcpg_tcga_pub", "lgggbm_tcga_pub", "stes_tcga_pub"),
  reason = c(
    "RNA-seq V2 RSEM and OS are available, but usable OS n is too small for this benchmark.",
    "RNA-seq V2 RSEM is available, but OS_MONTHS/OS_STATUS are not exposed in this published cBioPortal cohort.",
    "RNA-seq V2 RSEM is available, but OS_MONTHS/OS_STATUS are not exposed in this published cBioPortal cohort.",
    "OS_MONTHS/OS_STATUS are available, but no mRNA expression profile is exposed in this published cBioPortal cohort.",
    "OS_MONTHS/OS_STATUS are available, but no mRNA expression profile is exposed in this published cBioPortal cohort."
  ),
  stringsAsFactors = FALSE
)

tcga_gene_level_data <- list()
summary_table <- data.frame()

for (i in seq_len(nrow(study_info))) {
  cohort <- study_info$cohort[i]
  study_id <- study_info$study_id[i]
  message("Loading ", cohort, " from ", study_info$expression_url[i])

  expr_file <- data.table::fread(
    study_info$expression_url[i],
    data.table = FALSE,
    check.names = FALSE
  )

  gene_id <- trimws(as.character(expr_file$Hugo_Symbol))
  keep_gene <- !is.na(gene_id) & gene_id != "" & gene_id != "NA"
  sample_cols <- setdiff(colnames(expr_file), c("Hugo_Symbol", "Entrez_Gene_Id"))

  expr_gene <- as.matrix(expr_file[keep_gene, sample_cols, drop = FALSE])
  storage.mode(expr_gene) <- "double"
  gene_id <- gene_id[keep_gene]

  if (anyDuplicated(gene_id)) {
    gene_index <- split(seq_along(gene_id), gene_id)
    expr_gene <- t(vapply(
      gene_index,
      function(ii) {
        if (length(ii) == 1L) {
          expr_gene[ii, ]
        } else {
          apply(expr_gene[ii, , drop = FALSE], 2, max, na.rm = TRUE)
        }
      },
      numeric(ncol(expr_gene))
    ))
    rownames(expr_gene) <- names(gene_index)
  } else {
    rownames(expr_gene) <- gene_id
  }

  x <- t(expr_gene)
  storage.mode(x) <- "double"

  clinical <- TCGAretriever::get_clinical_data(study_id)
  clinical_row <- match(rownames(x), clinical$sampleId)

  os_time_months <- suppressWarnings(as.numeric(as.character(clinical$OS_MONTHS[clinical_row])))
  os_status <- toupper(trimws(as.character(clinical$OS_STATUS[clinical_row])))
  os_event <- rep(NA_integer_, length(os_status))
  os_event[grepl("^1|DECEASED|DEAD", os_status)] <- 1L
  os_event[grepl("^0|LIVING|ALIVE", os_status)] <- 0L

  survival <- data.frame(
    sample_id = rownames(x),
    os_time = os_time_months / 12,
    os_event = os_event,
    stringsAsFactors = FALSE
  )

  keep_os <- is.finite(survival$os_time) & survival$os_time > 0 &
    !is.na(survival$os_event) & survival$os_event %in% c(0L, 1L)

  x <- x[keep_os, , drop = FALSE]
  survival <- survival[keep_os, , drop = FALSE]

  tcga_gene_level_data[[cohort]] <- list(
    cohort = cohort,
    study_id = study_id,
    profile_id = study_info$profile_id[i],
    platform = "TCGA RNA-seq V2 RSEM",
    X = x,
    survival = survival,
    genes = colnames(x)
  )

  summary_table <- rbind(
    summary_table,
    data.frame(
      cohort = cohort,
      study_id = study_id,
      n_samples = nrow(x),
      n_genes = ncol(x),
      os_events = sum(survival$os_event == 1L),
      os_censored = sum(survival$os_event == 0L),
      censoring_fraction = mean(survival$os_event == 0L),
      stringsAsFactors = FALSE
    )
  )

  rm(expr_file, expr_gene, x)
  gc()
}

common_genes <- Reduce(intersect, lapply(tcga_gene_level_data, function(z) colnames(z$X)))
common_genes <- sort(common_genes)

tcga_os_common_gene_data <- list()
for (cohort in names(tcga_gene_level_data)) {
  tcga_os_common_gene_data[[cohort]] <- list(
    cohort = cohort,
    study_id = tcga_gene_level_data[[cohort]]$study_id,
    profile_id = tcga_gene_level_data[[cohort]]$profile_id,
    platform = tcga_gene_level_data[[cohort]]$platform,
    X = tcga_gene_level_data[[cohort]]$X[, common_genes, drop = FALSE],
    survival = tcga_gene_level_data[[cohort]]$survival[, c("sample_id", "os_time", "os_event"), drop = FALSE],
    genes = common_genes
  )
}

target_prepared_list <- list()
screening_summary <- data.frame()

for (target_name in c("BLCA", "HNSC", "KIRC", "LUAD", "THCA")) {
  target_block <- tcga_os_common_gene_data[[target_name]]
  x_target_raw <- as.matrix(target_block$X)
  storage.mode(x_target_raw) <- "double"

  survival_target <- target_block$survival
  time_target <- as.numeric(survival_target$os_time)
  event_target <- as.integer(survival_target$os_event)

  keep_target <- is.finite(time_target) & time_target > 0 &
    !is.na(event_target) & event_target %in% c(0L, 1L) &
    stats::complete.cases(x_target_raw)

  x_target_raw <- x_target_raw[keep_target, , drop = FALSE]
  survival_target <- survival_target[keep_target, , drop = FALSE]
  time_target <- time_target[keep_target]
  event_target <- event_target[keep_target]

  if (sum(event_target == 1L) < 3L) {
    stop("Target ", target_name, " has fewer than three uncensored samples.", call. = FALSE)
  }

  gene_q1 <- apply(x_target_raw, 2, stats::quantile, probs = 0.25, na.rm = TRUE)
  gene_iqr <- apply(x_target_raw, 2, stats::IQR, na.rm = TRUE)
  unsupervised_counts <- vapply(
    unsupervised_m_grid,
    function(m) sum(gene_q1 > gene_iqr * m),
    integer(1)
  )

  usable_m_id <- which(unsupervised_counts >= n_screened_genes)
  if (length(usable_m_id) == 0L) {
    stop(
      "Target ", target_name, " has fewer than ", n_screened_genes,
      " genes even after setting m = 0.",
      call. = FALSE
    )
  }

  unsupervised_m <- unsupervised_m_grid[usable_m_id[1]]
  unsupervised_gene_pool <- names(gene_q1)[gene_q1 > gene_iqr * unsupervised_m]

  x_screen <- x_target_raw[, unsupervised_gene_pool, drop = FALSE]
  cox_p_value <- rep(NA, ncol(x_screen))
  for (jj in seq_len(ncol(x_screen))) {
    cox_data <- data.frame(
      y_time = time_target,
      event = event_target,
      gene_expression = x_screen[, jj]
    )
    cox_fit <- survival::coxph(
      survival::Surv(y_time, event) ~ gene_expression,
      data = cox_data
    )
    cox_p_value[jj] <- summary(cox_fit)$coefficients[1, "Pr(>|z|)"]
  }

  ranked_genes_all <- data.frame(
    gene = unsupervised_gene_pool,
    cox_p_value = cox_p_value,
    target_gene_order = match(unsupervised_gene_pool, colnames(x_target_raw)),
    stringsAsFactors = FALSE
  )
  ranked_genes_all <- ranked_genes_all[
    order(ranked_genes_all$cox_p_value, ranked_genes_all$target_gene_order, na.last = TRUE),
    ,
    drop = FALSE
  ]
  ranked_genes_all$rank <- seq_len(nrow(ranked_genes_all))

  selected_genes <- ranked_genes_all$gene[seq_len(n_screened_genes)]
  ranked_genes <- ranked_genes_all[seq_len(n_screened_genes), , drop = FALSE]

  x_target <- x_target_raw[, selected_genes, drop = FALSE]
  x_center <- colMeans(x_target)
  x_scale <- apply(x_target, 2, stats::sd)
  x_scale[is.na(x_scale) | x_scale == 0] <- 1
  x_target <- unclass(scale(x_target, center = x_center, scale = x_scale))

  target_data <- list(
    cohort = target_name,
    study_id = target_block$study_id,
    profile_id = target_block$profile_id,
    platform = target_block$platform,
    x = x_target,
    y_time = time_target,
    y_log_time = log(time_target),
    c = event_target,
    sample_id = survival_target$sample_id,
    x_center = x_center,
    x_scale = x_scale,
    n = nrow(x_target),
    events = sum(event_target == 1L),
    censoring_fraction = mean(event_target == 0L)
  )

  source_names <- setdiff(names(tcga_os_common_gene_data), target_name)
  source_data <- list()
  for (source_name in source_names) {
    source_block <- tcga_os_common_gene_data[[source_name]]
    x_source_raw <- as.matrix(source_block$X[, selected_genes, drop = FALSE])
    storage.mode(x_source_raw) <- "double"

    survival_source <- source_block$survival
    time_source <- as.numeric(survival_source$os_time)
    event_source <- as.integer(survival_source$os_event)

    keep_source <- is.finite(time_source) & time_source > 0 &
      !is.na(event_source) & event_source %in% c(0L, 1L) &
      stats::complete.cases(x_source_raw)

    x_source_raw <- x_source_raw[keep_source, , drop = FALSE]
    survival_source <- survival_source[keep_source, , drop = FALSE]
    time_source <- time_source[keep_source]
    event_source <- event_source[keep_source]

    source_center <- colMeans(x_source_raw)
    source_scale <- apply(x_source_raw, 2, stats::sd)
    source_scale[is.na(source_scale) | source_scale == 0] <- 1
    x_source <- unclass(scale(x_source_raw, center = source_center, scale = source_scale))

    source_data[[source_name]] <- list(
      cohort = source_name,
      study_id = source_block$study_id,
      profile_id = source_block$profile_id,
      platform = source_block$platform,
      x = x_source,
      y_time = time_source,
      y_log_time = log(time_source),
      c = event_source,
      sample_id = survival_source$sample_id,
      x_center = source_center,
      x_scale = source_scale,
      n = nrow(x_source),
      events = sum(event_source == 1L),
      censoring_fraction = mean(event_source == 0L)
    )
  }

  source_summary <- data.frame(
    source_name = names(source_data),
    n = vapply(source_data, `[[`, integer(1), "n"),
    events = vapply(source_data, `[[`, integer(1), "events"),
    censoring_fraction = vapply(source_data, `[[`, numeric(1), "censoring_fraction"),
    row.names = NULL
  )

  target_prepared <- list(
    target_study = target_name,
    source_names = names(source_data),
    genes = selected_genes,
    n_genes = length(selected_genes),
    target_data = target_data,
    source_data = source_data,
    source_summary = source_summary,
    ntl_input = list(
      X_T = target_data$x,
      Y_T = target_data$y_log_time,
      C_T = target_data$c,
      X_s = lapply(source_data, `[[`, "x"),
      Y_s = lapply(source_data, `[[`, "y_log_time"),
      C_s = lapply(source_data, `[[`, "c")
    ),
    gene_screening = list(
      unsupervised_filter = "target gene Q1 > IQR * m",
      unsupervised_m_grid = unsupervised_m_grid,
      unsupervised_m = unsupervised_m,
      unsupervised_gene_count = length(unsupervised_gene_pool),
      supervised_filter = "top 500 by smallest univariate Cox model p-value in the target OS data",
      n_requested = n_screened_genes,
      n_selected = length(selected_genes),
      n_target_samples = length(time_target),
      n_events = sum(event_target == 1L),
      selected_gene_p_values = ranked_genes,
      all_gene_p_values = ranked_genes_all
    ),
    preprocessing = list(
      endpoint = "overall survival",
      time_unit = "years",
      expression_source = "cBioPortal Datahub published TCGA RNA-seq V2 RSEM profiles",
      common_gene_filter = paste0(length(common_genes), " common Hugo-symbol genes across selected cohorts before target screening"),
      target_scaling = "full target data centered/scaled after gene selection",
      source_scaling = "each source centered/scaled separately using the target-selected genes",
      model_scaling = "same independently standardized target/source matrices are intended for target-only, pooled, and transfer-learning model fits",
      cross_validation = "not created in Script-00"
    )
  )

  target_prepared_list[[target_name]] <- target_prepared
  saveRDS(target_prepared, file.path(output_dir, paste0(target_name, "_OS_CoxTop500_NTLInput_alt.rds")))

  screening_summary <- rbind(
    screening_summary,
    data.frame(
      target_study = target_name,
      n_target = target_data$n,
      events_target = target_data$events,
      censoring_fraction_target = target_data$censoring_fraction,
      unsupervised_m = unsupervised_m,
      unsupervised_gene_count = length(unsupervised_gene_pool),
      n_selected = length(selected_genes),
      n_sources = length(source_data),
      min_source_n = min(source_summary$n),
      min_source_events = min(source_summary$events),
      stringsAsFactors = FALSE
    )
  )

  message(
    "Prepared ", target_name,
    ": m = ", unsupervised_m,
    ", unsupervised genes = ", length(unsupervised_gene_pool),
    ", selected genes = ", length(selected_genes),
    ", sources = ", length(source_data)
  )
}

tcga_ntl_screened <- list(
  target_prepared = target_prepared_list,
  screening_summary = screening_summary,
  raw_summary = summary_table,
  common_genes = common_genes,
  n_screened_genes = n_screened_genes,
  unsupervised_m_grid = unsupervised_m_grid,
  study_info = study_info,
  excluded_studies = excluded_studies,
  output_dir = output_dir
)

saveRDS(tcga_ntl_screened, file.path(output_dir, "TCGA_OS_CoxScreened_Top500_NTLInputs_alt.rds"))

print(summary_table)
cat("Common Hugo-symbol genes:", length(common_genes), "\n")
print(screening_summary)
message("Saved prepared TCGA NTL input objects to: ", output_dir)
