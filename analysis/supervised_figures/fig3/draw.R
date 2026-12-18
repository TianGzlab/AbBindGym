#!/usr/bin/env Rscript
# Draw supervised panels from the aggregate score tables.
# Keep the fallback device name stable when grid asks for font metrics in a headless session.
options(device = "pdf")
suppressPackageStartupMessages({
  library(tidyverse)
  library(cowplot)
  library(patchwork)
  library(scales)
  library(ggrepel)
})

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 3L)
selected <- args[-seq_len(3)]
wanted <- function(panel) !length(selected) || panel %in% selected
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed=TRUE)
SCRIPT_DIR <- file.path(dirname(normalizePath(script)), "..", "styles")
source(file.path(SCRIPT_DIR, "00_unified_style_config.R"))
panel_dir <- dirname(normalizePath(script))

# Match the reference font if Arimo is unavailable.
if (!"Arimo" %in% systemfonts::system_fonts()$family) FONT_FAMILY <- "Arial"
if (Sys.info()[["sysname"]] == "Darwin") {
  cowplot::set_null_device(function(width, height) {
    grDevices::quartz(type = "pdf", file = tempfile(fileext = ".pdf"), width = width, height = height,
                      family = FONT_FAMILY)
    grDevices::dev.control("enable")
  })
} else {
  cowplot::set_null_device(function(width, height) {
    grDevices::cairo_pdf(tempfile(fileext = ".pdf"), width = width, height = height, family = FONT_FAMILY)
    grDevices::dev.control("enable")
  })
}
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
open_pdf <- function(name, width_mm, height_mm) {
  file <- file.path(output_dir, name)
  if (Sys.info()[["sysname"]] == "Darwin") {
    grDevices::quartz(type = "pdf", file = file, width = width_mm / 25.4, height = height_mm / 25.4,
                      family = FONT_FAMILY)
  } else {
    grDevices::cairo_pdf(file, width = width_mm / 25.4, height = height_mm / 25.4, family = FONT_FAMILY)
  }
}
if (wanted("3a") || wanted("S4a")) {
  SETTING_ORDER_TOP_TO_BOTTOM <- c(
    "AbCoV (KD)",
    "AbCoV (IC50)",
    "AbDesign cluster",
    "AlphaSeq full",
    "AlphaSeq (1k)",
    "HER2",
    "SAbDab",
    "PPB",
    "AbELA-Q",
    "SKEMPI",
    "ABBind",
    "BindingGYM",
    "AbDesign cross-antigen"
  )
  get_model_category <- function(model_name) {
    key <- tolower(trimws(as.character(model_name)))
    if (key %in% c("one-hot", "onehot", "aaindex")) return("Baseline")
    if (grepl("saprot|prosst", key)) return("Structure-Aware")
    if (grepl("prott5", key)) return("T5-Based")
    if (key %in% c("ablang2", "antiberty", "igbert", "igt5", "igt5 unpaired", "mage")) return("Antibody-Specific")
    if (grepl("progen2|progen3|protgpt|proteinglm.*clm", key)) return("Autoregressive")
    if (grepl("esm|bert|ankh|venus|proteinglm.*mlm|aido|roberta", key)) return("Masked LM")
    return("Other")
  }
  key <- c("AbDesign_cluster" = "AbDesign cluster", "AlphaSeq_full" = "AlphaSeq full",
           "AlphaSeq_1k" = "AlphaSeq (1k)", "HER2" = "HER2", "SAbDab" = "SAbDab",
           "PPB" = "PPB", "AbELA-Q" = "AbELA-Q", "SKEMPI" = "SKEMPI", "ABBind" = "AB-Bind",
           "BindingGYM" = "BindingGYM", "AbDesign_antigen" = "AbDesign cross-antigen")
  SETTING_ORDER_TOP_TO_BOTTOM <- SETTING_ORDER_TOP_TO_BOTTOM[!startsWith(SETTING_ORDER_TOP_TO_BOTTOM, "AbCoV (")]
  SETTING_ORDER_TOP_TO_BOTTOM[SETTING_ORDER_TOP_TO_BOTTOM == "ABBind"] <- "AB-Bind"
  stopifnot(identical(SETTING_ORDER_TOP_TO_BOTTOM, unname(key)))
  DATASET_FILES <- setNames(as.list(names(key)), unname(key))
  scores <- read_tsv(args[1], show_col_types = FALSE)
  all_data_raw <- scores %>% transmute(Dataset = unname(key[setting]), Model = model, Score = rho)
  stopifnot(nrow(all_data_raw) == 11L * 42L, !anyNA(all_data_raw),
            all(count(all_data_raw, Dataset, Model)$n == 1),
            all(count(all_data_raw, Model)$n == 11L), all(count(all_data_raw, Dataset)$n == 42L))
}
if (wanted("3a")) {
  open_pdf("3a_content.pdf", 210, 82)
  set.seed(1)
  B <- 1000
  source(file.path(panel_dir, "leaderboard.R"), local = TRUE)
  stopifnot(nrow(heatmap_data_transposed_full) == 12L * 42L)
  print(p_transposed_final)
  invisible(dev.off())

  # Retain unclipped Z and ranking values. Colour saturation is confined to the display.
  display <- heatmap_data_transposed %>%
    transmute(setting = as.character(Dataset_Y), model = as.character(Model_X), rho = Score,
              z = Z_Score, label = Raw_Label) %>%
    left_join(plot_order_df %>% transmute(model = as.character(Model), mean_z = Mean_Z, column = Rank),
              by = "model") %>%
    arrange(match(setting, SETTING_ORDER_TOP_TO_BOTTOM), column)
  write_tsv(display, args[3])
}

if (wanted("S4a")) {
  # The two heatmaps use the full-precision fold means.
  source(file.path(panel_dir, "setting_heatmaps.R"), local = TRUE)
  # Retain the inventory display name on both heatmaps.
  default_short_label <- short_model_label
  short_model_label <- function(x) if_else(x == "AIDO Protein 16B", x, default_short_label(x))
  DATA_DIR <- tempfile("s4-fold-means-")
  dir.create(DATA_DIR)
  groups <- list(structural = c("PPB", "SAbDab"), mutation = c("AB-Bind", "SKEMPI"))
  names_needed <- unname(unlist(groups))
  DATASET_FILES_MASTER <- setNames(paste0(names_needed, ".csv"), names_needed)
  for (setting_name in names_needed) {
    fold_means <- all_data_raw %>% filter(Dataset == setting_name) %>%
      transmute(DisplayName = Model, Spearman = Score)
    write_csv(fold_means, file.path(DATA_DIR, DATASET_FILES_MASTER[[setting_name]]))
  }
  for (name in names(groups)) {
    open_pdf(paste0("S4a_", name, ".pdf"), 208, 46)
    panel <- build_group_plot(list(datasets = groups[[name]]))
    stopifnot(panel$width_mm == 208, panel$height_mm == 46)
    print(panel$plot)
    invisible(dev.off())
  }
}

scores_dir <- dirname(args[1])
if (wanted("3e")) {
  LABEL_MODELS <- c(
    "SaProt-1.3B (AF2)", "SaProt-650M (AF2)",
    "VenusPLM 300M", "ProGen2 Large",
    "ESM2-3B",
    "AbLang2"
  )
  LEADING_TIER_N <- 3
  merged <- read_tsv(file.path(scores_dir, "3e_cross_regime.tsv"), show_col_types = FALSE) %>%
    transmute(DisplayName = model, ZS_Score, SUP_Score = supervised_score, Family = Type,
              IsLabel = model %in% LABEL_MODELS, ShortLabel = model)
  open_pdf("3e_content.pdf", 125, 94)
  source(file.path(panel_dir, "cross_regime.R"), local = TRUE)
  # The panel label assumes an empty intersection of the two top sets.
  stopifnot(joint_leader_count == 0, nrow(merged) == 23)
  y_score_scale <- p$scales$get_scales("y")
  y_score_scale$name <- "Supervised composite score\n(normalized mean rank; 8 settings)"
  print(p)
  invisible(dev.off())
}

if (wanted("S4c")) {
  TYPE_ORDER <- c("Masked LM", "Structure-Aware", "Autoregressive",
                  "T5-Based", "Antibody-Specific", "Baseline", "Other")
  cat_colors <- PALETTE_MODEL_TYPE
  complete_model_ranks <- read_tsv(file.path(scores_dir, "S4c_rank_variation.tsv"), show_col_types = FALSE) %>%
    transmute(DisplayName = model, Type = factor(Type, levels = TYPE_ORDER), mean_rank, sd_rank = rank_sd)
  stopifnot(nrow(complete_model_ranks) == 42, !anyNA(complete_model_ranks))
  open_pdf("S4c_content.pdf", 112, 94)
  source(file.path(panel_dir, "rank_variation.R"), local = TRUE)
  print(rank_plot + labs(x = "Mean rank across 8 settings", y = "Rank SD across 8 settings"))
  invisible(dev.off())
}
