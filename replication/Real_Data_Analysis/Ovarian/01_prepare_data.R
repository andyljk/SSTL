library(curatedOvarianData)
library(genefilter)
library(parallel)
library(survival)
library(impute)

source(system.file("extdata", "patientselection.config", package = "curatedOvarianData"))
source(system.file("extdata", "createEsetList.R", package = "curatedOvarianData"))

############ summary for all studies ############
{
nr.studies   = length(esets)
ID           = names(esets)                                                # study-names
nr.genes     = sapply(esets, function(E)   length(featureData(E)[[2]]) )   # nr of genes per study
platform     = sapply(esets, function(E)   annotation(E) )
DF           = data.frame(ID=1:length(ID), Name=ID, platform, nr.genes);
}

############ extract survival times and expression value ############
{
gene.names   = lapply(esets, function(S) featureNames(S) )            # genes in each study
all.genes    = unique(unlist(gene.names))                               # all genes in each study
n.all.genes  = length(all.genes)                                        # nr of genes used

Data.C       = sapply(esets,   function(S)  1-mean(S$y[ S$y[,1]>0, 2]) )
Data.Y       = lapply(esets, function(S)  S$y[ S$y[,1]>0, 1:2] )
Data.X       = lapply(esets, function(S)  t(exprs(S))[S$y[,1]>0, ] )
Data.X       = lapply(Data.X, function(X){ obs.na=!(colSums(is.na(X))==nrow(X)); X[,obs.na] })
DF           = cbind(DF, nr.obs=sapply(Data.X, nrow), p.C=Data.C)

rm(esets)
for (i in which(vapply(Data.X, anyNA, logical(1)))) {
  Data.X[[i]] <- t(impute.knn(t(Data.X[[i]]))$data)
}
}

output_dir <- "Prepared_Data"
combined_output_path <- file.path(output_dir, "Ovarian_Cancer_CoxScreened_Top500_NTLInputs_alt.rds")
summary_output_path <- file.path(output_dir, "Ovarian_Cancer_CoxScreened_Top500_Summary_alt.csv")
manifest_output_path <- file.path(output_dir, "Ovarian_Cancer_CoxScreened_Top500_Manifest_alt.csv")

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

n_screened_genes <- 500L

target_studies <- c(
  "GSE14764_eset",
  "GSE18520_eset",
  "GSE26712_eset",
  "GSE30161_eset",
  "GSE32062.GPL6480_eset",
  "GSE49997_eset",
  "GSE51088_eset",
  "GSE9891_eset",
  "TCGA_eset"
)



missing_targets <- setdiff(target_studies, names(Data.X))
if (length(missing_targets) > 0L) {
  stop("Missing target studies: ", paste(missing_targets, collapse = ", "), call. = FALSE)
}

gene_lists <- lapply(Data.X, colnames)
common_genes_all <- Reduce(intersect, gene_lists)

target_prepared_list <- list()
screening_summary <- data.frame()
manifest <- data.frame()

for (target_study in target_studies) {
  target_id <- match(target_study, names(Data.X))
  target_gene_order <- colnames(Data.X[[target_id]])
  common_genes <- target_gene_order[target_gene_order %in% common_genes_all]

  x_target_raw <- as.matrix(Data.X[[target_id]][, common_genes, drop = FALSE])
  storage.mode(x_target_raw) <- "double"

  y_target <- as.matrix(Data.Y[[target_id]])
  time_target <- as.numeric(y_target[, 1])
  event_target <- as.integer(y_target[, 2])

  keep_target <- is.finite(time_target) & time_target > 0 &
    !is.na(event_target) & event_target %in% c(0L, 1L) &
    stats::complete.cases(x_target_raw)

  x_target_raw <- x_target_raw[keep_target, , drop = FALSE]
  time_target <- time_target[keep_target]
  event_target <- event_target[keep_target]
  sample_id_target <- rownames(x_target_raw)

  if (sum(event_target == 1L) < 3L) {
    stop("Target ", target_study, " has fewer than three uncensored samples.", call. = FALSE)
  }
  if (ncol(x_target_raw) < n_screened_genes) {
    stop("Target ", target_study, " has fewer than ", n_screened_genes, " common genes.", call. = FALSE)
  }

  cox_p_value <- rep(NA, ncol(x_target_raw))
  for (jj in seq_len(ncol(x_target_raw))) {
    cox_data <- data.frame(
      y_time = time_target,
      event = event_target,
      gene_expression = x_target_raw[, jj]
    )
    cox_fit <- survival::coxph(
      survival::Surv(y_time, event) ~ gene_expression,
      data = cox_data
    )
    cox_p_value[jj] <- summary(cox_fit)$coefficients[1, "Pr(>|z|)"]
  }

  ranked_genes_all <- data.frame(
    gene = common_genes,
    cox_p_value = cox_p_value,
    target_gene_order = seq_along(common_genes),
    stringsAsFactors = FALSE
  )
  ranked_genes_all <- ranked_genes_all[
    order(ranked_genes_all$cox_p_value, ranked_genes_all$target_gene_order, na.last = TRUE),
    ,
    drop = FALSE
  ]
  ranked_genes_all$rank <- seq_len(nrow(ranked_genes_all))
  ranked_genes <- ranked_genes_all[seq_len(n_screened_genes), , drop = FALSE]

  selected_genes <- ranked_genes$gene
  x_target <- x_target_raw[, selected_genes, drop = FALSE]

  target_data <- list(
    cohort = target_study,
    source_id = target_id,
    platform = DF$platform[target_id],
    x = x_target,
    y_time = time_target,
    y_log_time = log(time_target),
    c = event_target,
    sample_id = sample_id_target,
    n = nrow(x_target),
    events = sum(event_target == 1L),
    censoring_fraction = mean(event_target == 0L),
    summary = DF[target_id, , drop = FALSE]
  )

  source_names <- setdiff(target_studies, target_study)
  source_ids <- match(source_names, names(Data.X))
  source_data <- vector("list", length(source_ids))
  names(source_data) <- source_names

  for (ii in seq_along(source_ids)) {
    source_id <- source_ids[ii]
    source_name <- names(Data.X)[source_id]

    x_source_raw <- as.matrix(Data.X[[source_id]][, selected_genes, drop = FALSE])
    storage.mode(x_source_raw) <- "double"

    y_source <- as.matrix(Data.Y[[source_id]])
    time_source <- as.numeric(y_source[, 1])
    event_source <- as.integer(y_source[, 2])

    keep_source <- is.finite(time_source) & time_source > 0 &
      !is.na(event_source) & event_source %in% c(0L, 1L) &
      stats::complete.cases(x_source_raw)

    x_source_raw <- x_source_raw[keep_source, , drop = FALSE]
    time_source <- time_source[keep_source]
    event_source <- event_source[keep_source]

    if (nrow(x_source_raw) == 0L) {
      stop("No usable samples remain for source ", source_name, " with target ", target_study, ".", call. = FALSE)
    }

    source_center <- colMeans(x_source_raw)
    source_scale <- apply(x_source_raw, 2, stats::sd)
    source_scale[is.na(source_scale) | source_scale == 0] <- 1
    x_source <- unclass(scale(x_source_raw, center = source_center, scale = source_scale))

    source_data[[ii]] <- list(
      cohort = source_name,
      source_id = source_id,
      source_name = source_name,
      platform = DF$platform[source_id],
      x = x_source,
      y_time = time_source,
      y_log_time = log(time_source),
      c = event_source,
      sample_id = rownames(x_source_raw),
      x_center = source_center,
      x_scale = source_scale,
      n = nrow(x_source),
      events = sum(event_source == 1L),
      censoring_fraction = mean(event_source == 0L),
      summary = DF[source_id, , drop = FALSE]
    )
  }

  source_summary <- data.frame(
    source_id = vapply(source_data, `[[`, integer(1), "source_id"),
    source_name = vapply(source_data, `[[`, character(1), "source_name"),
    n = vapply(source_data, `[[`, integer(1), "n"),
    events = vapply(source_data, `[[`, integer(1), "events"),
    censoring_fraction = vapply(source_data, `[[`, numeric(1), "censoring_fraction"),
    row.names = NULL
  )

  target_prepared <- list(
    target_study = target_study,
    target_id = target_id,
    source_ids = source_ids,
    source_names = source_names,
    requested_source_names = source_names,
    genes = selected_genes,
    n_genes = length(selected_genes),
    n_common_genes_before_screening = length(common_genes_all),
    target_data = target_data,
    source_data = source_data,
    source_summary = source_summary,
    gene_screening = list(
      method = "univariate Cox model p-value",
      target_samples = "all usable target samples",
      outcome = "survival time and event status",
      n_requested = n_screened_genes,
      n_selected = length(selected_genes),
      n_target_samples = length(time_target),
      n_events = sum(event_target == 1L),
      selected_gene_p_values = ranked_genes,
      all_gene_p_values = ranked_genes_all
    ),
    preprocessing = list(
      input_package = "curatedOvarianData",
      target_panel = target_studies,
      common_gene_filter = paste0(length(common_genes_all), " genes common to all studies in curatedOvarianData"),
      gene_set = paste0(
        "top ", n_screened_genes,
        " common genes by smallest univariate Cox model p-value in the target survival data"
      ),
      target_scaling = "target matrix is saved unscaled; the analysis scripts standardize each target training fold and apply that scale to its validation fold",
      source_scaling = "each source is centered/scaled separately using all usable source samples after matching target-selected genes",
      source_candidates = "other studies in the 9-study ovarian panel",
      cross_validation = "created in Script-01 and Script-02 with the legacy balanced seed-714 fold algorithm"
    )
  )

  target_prepared_list[[target_study]] <- target_prepared
  individual_path <- file.path(output_dir, paste0(target_study, "_CoxTop500_NTLInput_alt.rds"))
  saveRDS(target_prepared, individual_path)

  screening_summary <- rbind(
    screening_summary,
    data.frame(
      target_study = target_study,
      target_id = target_id,
      n_target = target_data$n,
      events_target = target_data$events,
      censoring_fraction_target = target_data$censoring_fraction,
      n_common_genes_before_screening = length(common_genes_all),
      n_selected = length(selected_genes),
      n_sources = length(source_data),
      min_source_n = min(source_summary$n),
      min_source_events = min(source_summary$events),
      stringsAsFactors = FALSE
    )
  )

  manifest <- rbind(
    manifest,
    data.frame(
      target_study = target_study,
      target_id = target_id,
      n_samples = target_data$n,
      events = target_data$events,
      censoring_fraction = target_data$censoring_fraction,
      n_genes = target_prepared$n_genes,
      n_sources = length(source_data),
      individual_path = individual_path,
      stringsAsFactors = FALSE
    )
  )

  message(
    "Prepared ", target_study,
    ": selected genes = ", length(selected_genes),
    ", sources = ", length(source_data)
  )
  print(source_summary)
}

ovarian_ntl_screened <- list(
  target_prepared = target_prepared_list,
  screening_summary = screening_summary,
  manifest = manifest,
  target_studies = target_studies,
  n_screened_genes = n_screened_genes,
  common_genes = common_genes_all,
  input_package = "curatedOvarianData",
  output_dir = output_dir
)

saveRDS(ovarian_ntl_screened, combined_output_path)
utils::write.csv(screening_summary, summary_output_path, row.names = FALSE)
utils::write.csv(manifest, manifest_output_path, row.names = FALSE)

message("Saved combined ovarian NTL input object to: ", combined_output_path)
print(screening_summary)
