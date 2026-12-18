#!/usr/bin/env Rscript
# Redraw Supplementary Figure S6 from the released ng/mL-scale source data.
suppressPackageStartupMessages(library(tidyverse))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript Figure_S6.R OUTPUT_DIR TABLE_S7.xlsx")
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
code_dir <- dirname(normalizePath(script))
figure_dir <- dirname(code_dir)
data_dir <- file.path(figure_dir, "data")
OUTPUT_DIR <- args[1]
dir.create(OUTPUT_DIR, recursive=TRUE, showWarnings=FALSE)
source(file.path(code_dir, "figure_style.R"))
read_data <- function(name) read_csv(file.path(data_dir, name), show_col_types=FALSE)
same <- function(x,y) stopifnot(length(x)==length(y), all(is.finite(x)), all(is.finite(y)),
                               max(abs(x-y)) < 1e-12)
metrics_top8 <- read_data("S6a_metrics.csv") %>% arrange(available_top8_rank)
# Match S7 columns by header in either published workbook format.
columns <- read_tsv(file.path(code_dir, "S7_columns.tsv"), show_col_types = FALSE)
s7 <- as.data.frame(readxl::read_excel(args[2], skip = 1, .name_repair = "minimal"))
aliases <- c(setNames(columns$metric, columns$published), setNames(columns$metric, columns$legacy))
fields <- unname(aliases[names(s7)])
if (anyNA(fields) || anyDuplicated(fields) || !setequal(fields, columns$metric)) {
  stop("Unexpected, missing or duplicate Table S7 column: ", paste(names(s7), collapse = ", "))
}
names(s7) <- fields
stopifnot(nrow(s7) == 8, identical(s7$display_name, metrics_top8$display_name),
          identical(s7$model_type, metrics_top8$model_type),
          all(metrics_top8$positive_rows == 222), all(metrics_top8$no_signal_rows == 588))
for (field in setdiff(fields, c("display_name", "model_type"))) {
  same(as.numeric(s7[[field]]), metrics_top8[[field]])
}
metrics_top8$display_name <- factor(metrics_top8$display_name, levels=rev(metrics_top8$display_name))
metrics_top8$model_type <- factor(metrics_top8$model_type, levels=names(PALETTE_MODEL_TYPE))
# The original S6a vector uses Nimbus Sans; the revised S6b uses Arial.
FONT_FAMILY <- "Nimbus Sans"
summary_metric_levels <- c("Mean Spearman", "AUROC", "AP", "Median shift")
ap_reference <- unique(metrics_top8$ap_baseline)[1]

metric_specs <- tibble(
  metric = factor(summary_metric_levels, levels = summary_metric_levels),
  reference_value = c(0.00, 0.50, ap_reference, 0.00),
  xmin = c(0.00, 0.00, 0.10, -3.05),
  xmax = c(0.24, 0.86, 0.74, 0.90)
) %>%
  mutate(metric_span = xmax - xmin)

ranked_model_labels <- metrics_top8 %>%
  arrange(available_top8_rank) %>%
  transmute(
    display_name = as.character(display_name),
    model_type = as.character(model_type),
    model_rank = available_top8_rank,
    model_label = sprintf("%d  %s", available_top8_rank, display_name)
  )

metric_plot_data <- metrics_top8 %>%
  mutate(display_name_chr = as.character(display_name)) %>%
  left_join(ranked_model_labels,
            by = c("display_name_chr" = "display_name")) %>%
  transmute(
    model_rank,
    model_label,
    model_type = model_type.x,
    `Mean Spearman` = abela_q_mean_spearman,
    AUROC = auroc,
    AP = average_precision,
    `Median shift` = median_delta_positive_minus_no_signal
  ) %>%
  pivot_longer(
    cols = all_of(summary_metric_levels),
    names_to = "metric",
    values_to = "value"
  ) %>%
  left_join(metric_specs, by = "metric") %>%
  mutate(
    metric = factor(metric, levels = summary_metric_levels),
    model_type = factor(model_type, levels = names(PALETTE_MODEL_TYPE)),
    label_side = case_when(
      value > xmax - 0.18 * metric_span ~ "left",
      value < xmin + 0.18 * metric_span ~ "right",
      value >= reference_value ~ "right",
      TRUE ~ "left"
    ),
    label_x = if_else(
      label_side == "right",
      value + 0.050 * metric_span,
      value - 0.050 * metric_span
    ),
    label_hjust = if_else(label_side == "right", 0, 1),
    value_label = if_else(
      metric == "Median shift",
      sprintf("%+.2f", value),
      sprintf("%.2f", value)
    )
  )

metric_limits <- metric_specs %>%
  tidyr::crossing(x = c(0, 1)) %>%
  mutate(
    x = if_else(x == 0, xmin, xmax),
    model_rank = ranked_model_labels$model_rank[1]
  )

present_model_types <- ranked_model_labels %>%
  pull(model_type) %>%
  unique()
present_model_types <- names(PALETTE_MODEL_TYPE)[names(PALETTE_MODEL_TYPE) %in% present_model_types]

metric_reference_data <- metric_specs %>%
  filter(metric %in% c("AUROC", "AP", "Median shift"))

outcome_line_colors <- c(
  "Quantifiable ELISA signal" = "#3F6F92",
  "No signal" = "#6D7788"
)
outcome_fill_colors <- c(
  "Quantifiable ELISA signal" = "#8FB7CF",
  "No signal" = "#C9CFD9"
)

make_axis_theme <- function(FONT_FAMILY) {
theme_unified(base_size = 6.6, base_family = FONT_FAMILY) +
  theme(
    axis.title = element_text(size = 6.6, family = FONT_FAMILY),
    axis.text = element_text(size = 5.9, family = FONT_FAMILY),
    axis.line = element_line(linewidth = 0.34, color = "black"),
    axis.ticks = element_line(linewidth = 0.32, color = "black"),
    strip.background = element_blank(),
    strip.text = element_text(size = 6.5, family = FONT_FAMILY,
                              color = PALETTE_NEUTRAL[["text_dark"]]),
    legend.position = "bottom",
    legend.title = element_blank(),
    legend.text = element_text(size = 5.9, family = FONT_FAMILY),
    legend.key.width = grid::unit(0.34, "cm"),
    legend.key.height = grid::unit(0.15, "cm"),
    plot.margin = margin(1.5, 2, 1.5, 2)
  )

}
base_axis_theme <- make_axis_theme(FONT_FAMILY)

p_metrics <- ggplot(metric_plot_data, aes(y = model_rank)) +
  geom_blank(
    data = metric_limits,
    aes(x = x, y = model_rank),
    inherit.aes = FALSE
  ) +
  geom_vline(
    data = metric_reference_data,
    aes(xintercept = reference_value),
    linewidth = 0.26,
    color = "grey62",
    linetype = "dashed"
  ) +
  geom_segment(
    aes(x = reference_value, xend = value, yend = model_rank),
    linewidth = 0.42,
    color = "grey78",
    lineend = "round"
  ) +
  geom_point(
    aes(x = value, fill = model_type),
    shape = 21,
    size = 2.05,
    stroke = 0.34,
    color = "white"
  ) +
  geom_text(
    aes(x = label_x, label = value_label, hjust = label_hjust),
    size = 1.85,
    family = FONT_FAMILY,
    color = PALETTE_NEUTRAL[["text_dark"]]
  ) +
  facet_grid(. ~ metric, scales = "free_x") +
  scale_fill_manual(
    values = PALETTE_MODEL_TYPE,
    breaks = present_model_types,
    name = "Model category",
    drop = TRUE
  ) +
  scale_x_continuous(expand = expansion(mult = c(0.05, 0.10))) +
  scale_y_reverse(
    breaks = ranked_model_labels$model_rank,
    labels = ranked_model_labels$model_label,
    limits = c(8.55, 0.45),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(x = NULL, y = NULL) +
  base_axis_theme +
  guides(
    fill = guide_legend(
      nrow = 1,
      byrow = TRUE,
      override.aes = list(size = 2.4, shape = 21, color = "white", stroke = 0.35)
    )
  ) +
  theme(
    axis.line.y = element_blank(),
    axis.ticks.y = element_blank(),
    axis.line.x = element_line(linewidth = 0.34, color = "grey25"),
    axis.ticks.x = element_line(linewidth = 0.30, color = "grey25"),
    axis.text.x = element_text(size = 5.4, color = "grey30"),
    axis.text.y = element_text(
      size = 5.8,
      color = "black",
      margin = margin(r = 4)
    ),
    strip.text = element_text(
      size = 6.1,
      family = FONT_FAMILY,
      color = PALETTE_NEUTRAL[["text_dark"]],
      margin = margin(b = 3)
    ),
    panel.spacing.x = grid::unit(0.38, "cm"),
    panel.grid.major.x = element_line(color = "grey93", linewidth = 0.25),
    panel.grid.major.y = element_blank(),
    legend.position = "top",
    legend.justification = c(0, 1),
    legend.box.just = "left",
    legend.title = element_text(size = 5.9, face = "bold", color = "grey20"),
    legend.text = element_text(size = 5.8, color = "grey20"),
    legend.key.size = grid::unit(0.28, "cm"),
    legend.spacing.x = grid::unit(0.12, "cm"),
    legend.margin = margin(t = 0, r = 0, b = 1, l = 0),
    plot.margin = margin(2, 3, 2, 2)
  )

representative_models <- c(
  "esm2_t36_3b",
  "saprot_650m_pdb",
  "ankh_large"
)

representative_model_labels <- metrics_top8 %>%
  filter(model_id %in% representative_models) %>%
  arrange(match(model_id, representative_models)) %>%
  transmute(
    model_id,
    model_label = as.character(display_name)
  )

distribution_data <- read_data("S6b_scores.csv") %>%
  mutate(model_label=factor(model_label, levels=representative_model_labels$model_label),
         outcome=factor(outcome, levels=c("Quantifiable ELISA signal","No signal")))
stopifnot(nrow(distribution_data)==2430, !anyNA(distribution_data),
          all(between(distribution_data$score, 7.0, 13.1)),
          all(distribution_data$model_id %in% representative_models),
          all(distribution_data$display_name==as.character(distribution_data$model_label)))
distribution_summary <- distribution_data %>%
  group_by(model_label, outcome) %>%
  summarise(
    n = n(),
    q05 = quantile(score, 0.05, names = FALSE),
    q25 = quantile(score, 0.25, names = FALSE),
    median = median(score),
    q75 = quantile(score, 0.75, names = FALSE),
    q95 = quantile(score, 0.95, names = FALSE),
    .groups = "drop"
  ) %>%
  mutate(
    model_label_chr = as.character(model_label),
    model_label = factor(
      as.character(model_label),
      levels = rev(representative_model_labels$model_label)
    ),
    model_y = length(representative_model_labels$model_label) -
      match(model_label_chr, representative_model_labels$model_label) + 1,
    outcome_offset = if_else(outcome == "Quantifiable ELISA signal", 0.13, -0.13),
    y_pos = model_y + outcome_offset
  )

expected <- read_data("S6b_quantiles.csv")
keys <- c("model_label","outcome")
stopifnot(nrow(distribution_summary)==6, !anyDuplicated(expected[keys]), nrow(expected)==6)
compare <- inner_join(distribution_summary, expected, by=keys, suffix=c("",".expected"))
stopifnot(nrow(compare)==6)
for (column in c("n","q05","q25","median","q75","q95"))
  same(compare[[column]], compare[[paste0(column,".expected")]])
for (outcome in c("Quantifiable ELISA signal","No signal")) {
  z <- filter(compare, .data$outcome==.env$outcome)
  pos <- match(as.character(z$model_label), as.character(metrics_top8$display_name))
  column <- if (outcome=="No signal") "no_signal_median_predicted_abela_q_score" else "positive_median_predicted_abela_q_score"
  same(z$median,metrics_top8[[column]][pos])
  stopifnot(all(z$n==if(outcome=="No signal") 588 else 222))
}
FONT_FAMILY <- "Arial"
base_axis_theme <- make_axis_theme(FONT_FAMILY)
distribution_points <- distribution_data %>%
  mutate(
    model_label_chr = as.character(model_label),
    model_y = length(representative_model_labels$model_label) -
      match(model_label_chr, representative_model_labels$model_label) + 1,
    outcome_offset = if_else(outcome == "Quantifiable ELISA signal", 0.13, -0.13),
    y_pos = model_y + outcome_offset
  )

p_distribution <- ggplot(
  distribution_summary,
  aes(color = outcome, fill = outcome, group = outcome)
) +
  geom_point(
    data = distribution_points,
    aes(x = score, y = y_pos, color = outcome),
    inherit.aes = FALSE,
    position = position_jitter(width = 0, height = 0.035, seed = 20260507),
    shape = 16,
    size = 0.32,
    alpha = 0.11,
    show.legend = FALSE
  ) +
  geom_segment(
    aes(x = q05, xend = q95, y = y_pos, yend = y_pos),
    linewidth = 0.34,
    lineend = "round",
    alpha = 0.80
  ) +
  geom_segment(
    aes(x = q25, xend = q75, y = y_pos, yend = y_pos),
    linewidth = 1.65,
    lineend = "round",
    alpha = 0.88
  ) +
  geom_point(
    aes(x = median, y = y_pos),
    shape = 21,
    size = 1.48,
    stroke = 0.28,
    fill = "white",
    color = PALETTE_NEUTRAL[["text_dark"]]
  ) +
  scale_color_manual(values = outcome_line_colors) +
  scale_fill_manual(values = outcome_fill_colors) +
  scale_x_continuous(
    limits = c(7.0, 13.1),
    breaks = c(7, 9, 11, 13),
    expand = expansion(mult = c(0.01, 0.02))
  ) +
  scale_y_continuous(
    limits = c(0.55, 3.45),
    breaks = rev(seq_along(representative_model_labels$model_label)),
    labels = representative_model_labels$model_label,
    expand = expansion(mult = c(0.02, 0.03))
  ) +
  labs(x = "Predicted AbELA-Q score", y = NULL, color = NULL) +
  base_axis_theme +
  guides(
    color = guide_legend(
      nrow = 1,
      byrow = TRUE,
      override.aes = list(linewidth = 0.85, alpha = 1)
    ),
    fill = "none"
  ) +
  theme(
    axis.text.x = element_text(size = 5.8),
    axis.text.y = element_text(size = 5.8, color = "black"),
    axis.ticks.y = element_blank(),
    axis.line.y = element_blank(),
    panel.grid.major.x = element_line(color = "grey93", linewidth = 0.25),
    panel.grid.major.y = element_blank(),
    legend.position = "bottom",
    legend.text = element_text(size = 5.8, family = FONT_FAMILY),
    legend.margin = margin(0, 0, 0, 0),
    legend.box.margin = margin(0, 0, 0, 0),
    plot.margin = margin(1, 2, 1, 2)
  )

save_figure_unified(
  p_metrics,
  "S6a",
  OUTPUT_DIR,
  width = 6.4,
  height = 3.35,
  dpi = FIG_DPI
)

save_figure_unified(
  p_distribution,
  "S6b",
  OUTPUT_DIR,
  width = 6.4,
  height = 2.20,
  dpi = FIG_DPI
)

