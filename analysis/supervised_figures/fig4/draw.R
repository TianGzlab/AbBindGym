#!/usr/bin/env Rscript
# Draw panels 4a, 4c and 4d. The separate analysis in fig4b_s9 supplies panel 4b.
suppressPackageStartupMessages({
  library(tidyverse)
  library(ggrepel)
  library(cowplot)
  library(scales)
})
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
if (!file.exists(script)) script <- gsub("~+~", " ", script, fixed=TRUE)
here <- dirname(normalizePath(script))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 2L)
selected <- args[-c(1, 2)]
wanted <- function(panel) !length(selected) || panel %in% selected
SCRIPT_DIR <- file.path(here, "..", "styles")
data_dir <- normalizePath(args[1])
dir.create(if (length(selected)) args[2] else dirname(args[2]), recursive = TRUE, showWarnings = FALSE)
source(file.path(SCRIPT_DIR, "00_unified_style_config.R"))
if (!"Arimo" %in% systemfonts::system_fonts()$family) FONT_FAMILY <- "Arial"
read_data <- function(name) read_tsv(file.path(data_dir, name), show_col_types = FALSE)

panel_theme <- theme_unified(base_size = FONT_BASE, base_family = FONT_FAMILY) +
  theme(axis.text = element_text(size = 7.2, colour = "grey15"),
        axis.title = element_text(size = 8), axis.line = element_line(linewidth = .35),
        axis.ticks = element_line(linewidth = .28), legend.position = "bottom",
        legend.title = element_text(size = 7), legend.text = element_text(size = 6.9),
        legend.key.height = unit(3, "mm"), legend.box.margin = margin(0,0,0,0),
        legend.margin = margin(1,0,1,0), plot.margin = margin(3,4,3,2))

if (wanted("4a")) {
  # The input order controls the ordering of equivalent hclust branches.
  setting_labels <- c(AbDesign_cluster = "AbDesign²", AlphaSeq_full = "AlphaSeq full³",
                      AlphaSeq_1k = "AlphaSeq (1k)³", HER2 = "HER2", SAbDab = "SAbDab",
                      PPB = "PPB", `AbELA-Q` = "AbELA-Q", SKEMPI = "SKEMPI¹")
  scores <- read_data("4a_scores_by_setting.tsv") %>%
    select(display_name, setting, mean_rho) %>% pivot_wider(names_from = setting, values_from = mean_rho) %>%
    column_to_rownames("display_name")
  cor_mat <- cor(scores[, names(setting_labels)], method = "spearman")
  reference <- read_data("4a_concordance.tsv") %>% column_to_rownames("setting") %>% as.matrix()
  stopifnot(nrow(scores) == 42, max(abs(cor_mat[rownames(reference),colnames(reference)] - reference)) < 1e-12)
  dimnames(cor_mat) <- list(unname(setting_labels), unname(setting_labels))
  dataset_names <- colnames(cor_mat)
  TEXT_SCALE <- 1.28

  source(file.path(here, "rank_correlation.R"), local = TRUE)
  stopifnot(identical(ds_order, unname(setting_labels[rownames(reference)])))
  stopifnot(all(vapply(fig$layers[c(3,6,7)], function(layer) inherits(layer$geom, "GeomText"), logical(1))))
  fig$layers[[3]]$aes_params$size <- 2.43
  fig$layers[[6]]$aes_params$size <- 2.25
  fig$layers[[7]]$aes_params$label <- "Mean rank ρ"
  fig$layers[[7]]$aes_params$size <- 2.35
  target_row <- match("AbELA-Q", rev(ds_order))
  panel_a <- fig +
    annotate("rect", xmin = .50, xmax = length(ds_order) + .49,
             ymin = target_row - .49, ymax = target_row + .49,
             fill = NA, colour = PALETTE_NEUTRAL["line_dark"], linewidth = .3) +
    guides(fill = guide_colorbar(direction = "horizontal", title.position = "left",
                                 barwidth = unit(26, "mm"), barheight = unit(2.1, "mm"))) +
    theme(axis.text = element_text(family = FONT_FAMILY), axis.text.x = element_text(size = 6.7),
          axis.text.y = element_text(size = 6.9), legend.title = element_text(size = 7, margin = margin(r = 8, unit = "pt")),
          legend.text = element_text(size = 6.5), legend.margin = margin(1,0,0,0),
          plot.margin = margin(1,3,0,0))
}

if (wanted("4c")) {
  # c and d retain the existing measured-readout and matched-split comparisons.
  bands <- read_data("4c_readout_quartiles.tsv") %>%
    mutate(kd = factor(paste0("Q", KD_quartile), levels = paste0("Q", 1:4)),
           ic = factor(paste0("Q", IC50_quartile), levels = paste0("Q", 4:1)))
  pair <- read_data("4c_paired_readouts.tsv")
  stopifnot(sum(bands$record_count) == pair$paired, pair$paired == 306)
  panel_c <- ggplot(bands, aes(x = ic, y = record_count, fill = kd, group = kd)) +
    geom_col(position = position_stack(reverse = TRUE), width = .67, col = "white", linewidth = .3) +
    geom_text(aes(label = record_count, colour = kd),
              position = position_stack(vjust = .5, reverse = TRUE), family = FONT_FAMILY, size = 2.7) +
    scale_colour_manual(values = c(Q1 = "grey15", Q2 = "grey15", Q3 = "black", Q4 = "white"), guide = "none") +
    scale_fill_manual(values = PALETTE_HEAT_SEQ_BLUE[c(2,4,6,7)], name = expression(K[D]~quartile)) +
    scale_x_discrete(labels = c(Q1 = "Q1 (low)", Q2 = "Q2", Q3 = "Q3", Q4 = "Q4 (high)")) +
    scale_y_continuous(breaks = seq(0,80,20), expand = expansion(mult = c(0,.01))) +
    coord_flip() + labs(y = "Number of paired AbCoV measurements", x = expression(IC[50]~quartile)) +
    panel_theme + theme(axis.line.y = element_blank(), axis.ticks.y = element_blank())
}

if (wanted("4d")) {
  ids <- c("esm2_650m_sequence", "saprot650_native", "saprot650_masked3di",
           "prosst2048_native", "prosst2048_attention_control")
  labs_d <- c("ESM2-650M", "SaProt · native", "SaProt · 3Di masked", "ProSST · native", "ProSST · attention off")
  split_scores <- read_data("4d_split_scores.tsv") %>%
    mutate(model = factor(configuration, levels = rev(ids), labels = rev(labs_d)))
  split_points <- pivot_longer(split_scores, cols = c(cluster, antigen), names_to = "split", values_to = "rho") %>%
    mutate(split = factor(split, c("cluster", "antigen"), c("Joint cluster (3 folds)", "Antigen group (5 folds)")))
  stopifnot(nrow(split_scores) == 5L, !anyNA(split_scores$model))
  panel_d <- ggplot(split_scores, aes(y = model)) +
    geom_vline(xintercept = 0, colour = "grey70", linetype = "dashed", linewidth = .3) +
    geom_segment(aes(x = cluster, xend = antigen, yend = model), colour = "grey60", linewidth = .45) +
    geom_point(data = split_points, aes(x = rho, shape = split, fill = split), size = 2.25,
               colour = PALETTE_NEUTRAL["text_dark"], stroke = .5) +
    scale_shape_manual(values = c(22, 21), name = NULL) +
    scale_fill_manual(values = c("white", unname(PALETTE_DATASET["AbDesign"])), name = NULL) +
    scale_x_continuous(breaks = seq(-.1,.3,.1), limits = c(-.18,.31)) +
    labs(x = "Mean fold Spearman ρ on AbDesign", y = NULL) + panel_theme +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank(), legend.key.width = unit(3.5, "mm"))
}

# A native single-panel page uses the original viewport, including its typography and margins.
# The PDF exporter trims its blank margins. Each page contains only the requested panel's layers.
quartz_device <- Sys.info()[["sysname"]] == "Darwin"
open_device <- function(path, width, height) {
  if (quartz_device) {
    grDevices::quartz(type = "pdf", file = path, width = width, height = height, family = FONT_FAMILY)
  } else {
    grDevices::cairo_pdf(path, width = width, height = height, family = FONT_FAMILY)
  }
}
cowplot::set_null_device(function(width, height) {
  open_device(tempfile(fileext = ".pdf"), width, height)
  grDevices::dev.control("enable")
})
write_figure <- function(path, ids) {
  open_device(path, 7.35, 5.65)
  on.exit(invisible(dev.off()))
  canvas <- ggdraw()
  if ("4a" %in% ids) canvas <- canvas + draw_plot(panel_a, .015,.460,.503,.502)
  if ("4c" %in% ids) canvas <- canvas + draw_plot(panel_c, .020,.011,.460,.402)
  if ("4d" %in% ids) canvas <- canvas + draw_plot(panel_d, .514,.011,.480,.402)
  if ("4c" %in% ids) canvas <- canvas +
    draw_label(sprintf("n = %d pairs, Spearman ρ = %.3f", pair$paired, pair$rho_original_pairs),
               x = .102, y = .406, hjust = 0, size = 7.1, fontfamily = FONT_FAMILY)
  labels <- data.frame(id=c("4a","4b","4c","4d"), letter=letters[1:4],
                       x=c(.005,.515,.005,.515), y=c(.994,.994,.447,.447))
  labels <- labels[match(ids, labels$id),]
  print(canvas + draw_plot_label(labels$letter, x=labels$x, y=labels$y,
                                 hjust=0, vjust=1, size=11, family=FONT_FAMILY))
}
stopifnot(length(selected) > 0, all(selected %in% c("4a","4c","4d")))
for (id in selected) write_figure(file.path(args[2], paste0(id, ".pdf")), id)
