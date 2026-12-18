#!/usr/bin/env Rscript
# -*- coding: utf-8 -*-
#
# AbELA screening overview figures
#
# Draw S1e-g from the release's per-antigen counts and numeric screening bins.

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
  library(patchwork)
})

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(dirname(normalizePath(script_file)), "release_paths.R"))
SCRIPT_PATH <- normalizePath(script_file)
screening_font <- if ("Nimbus Sans" %in% systemfonts::system_fonts()$family) "Nimbus Sans" else FONT_FAMILY
status_levels <- c(
  "AbELA-NS",
  "Numeric EC50, not retained",
  "AbELA-Q"
)
status_levels_all <- c(status_levels, "Numeric EC50 excluded before QC", "Unresolved")

antigen_status_counts <- read_csv(file.path(DATA_DIR, "04f_abela_screening_antigen_status_counts.csv"),
                                 show_col_types = FALSE) %>%
  mutate(Screening_status = factor(Screening_status, levels = status_levels_all)) %>%
  group_by(Antigen_label) %>%
  mutate(total = sum(n), fraction = n / total,
         no_signal_fraction = sum(n[Screening_status == "AbELA-NS"]) / total) %>%
  ungroup()
stopifnot(!anyNA(antigen_status_counts$Screening_status),
          !anyDuplicated(antigen_status_counts[c("Antigen_label", "Screening_status")]))
status_summary <- antigen_status_counts %>% group_by(Screening_status) %>% summarise(n = sum(n), .groups = "drop")
by_status <- setNames(status_summary$n, status_summary$Screening_status)
no_signal_n <- unname(by_status["AbELA-NS"])
retained_n <- unname(by_status["AbELA-Q"])
qc_removed_n <- unname(by_status["Numeric EC50, not retained"])
pre_qc_excluded_n <- unname(by_status["Numeric EC50 excluded before QC"])
total_n <- sum(status_summary$n)
qc_input_n <- retained_n + qc_removed_n
numeric_screened_n <- qc_input_n + pre_qc_excluded_n

message(sprintf(
  "AbELA totals: screened=%d, no_signal=%d, numeric_screened=%d, retained=%d, numeric_not_retained=%d",
  total_n, no_signal_n, numeric_screened_n, retained_n, numeric_screened_n - retained_n
))
stopifnot(total_n == no_signal_n + numeric_screened_n,
          numeric_screened_n == qc_input_n + pre_qc_excluded_n,
          qc_input_n == retained_n + qc_removed_n)

BASE_FAMILY <- if (exists("FONT_FAMILY", inherits = TRUE)) FONT_FAMILY else screening_font

ABELA_ACCENT <- "#C86FA8"
ABELA_BLUE <- "#7DAFD0"
ABELA_SLATE <- "#64748B"

status_colors <- c(
  "AbELA-NS" = "#D7DADF",
  "Numeric EC50, not retained" = "#CC8169",
  "Numeric EC50 excluded before QC" = "#B9C3D0",
  "AbELA-Q" = ABELA_ACCENT,
  "Unresolved" = unname(PALETTE_NEUTRAL[["text_mid"]])
)

stage_colors <- c(
  "AbELA-Full" = ABELA_SLATE,
  "AbELA-NS" = status_colors[["AbELA-NS"]],
  "Numeric EC50" = ABELA_BLUE,
  "AbELA-Q" = status_colors[["AbELA-Q"]]
)

status_legend_breaks <- rev(status_levels)

SFIG1_55MM_HEIGHT <- (55 / 25.4) / FIG_EXPORT_PHYSICAL_SCALE
SFIG1_WIDE_55MM_WIDTH <- SFIG1_55MM_HEIGHT * 5.3 / 4.1
format_compact_number <- function(x) {
  case_when(
    x >= 1000000 ~ paste0(formatC(x / 1000000, format = "fg", digits = 2), "M"),
    x >= 1000 ~ paste0(formatC(x / 1000, format = "fg", digits = 2), "k"),
    TRUE ~ formatC(x, format = "fg", digits = 3)
  )
}

theme_screening <- function(base_size = 7.0, family = BASE_FAMILY) {
  theme_unified(base_size = base_size, base_family = family) +
    theme(
      axis.title = element_text(size = base_size - 0.2, family = family),
      axis.text = element_text(size = base_size - 0.8, family = family),
      axis.text.y = element_text(color = "#111827", family = family),
      axis.line = element_line(linewidth = 0.34, color = "#111827"),
      axis.ticks = element_line(linewidth = 0.30, color = "#111827"),
      axis.ticks.length = grid::unit(2.0, "pt"),
      legend.position = "bottom",
      legend.direction = "horizontal",
      legend.title = element_text(size = base_size - 1.1, family = family),
      legend.text = element_text(size = base_size - 1.2, family = family),
      legend.key.width = grid::unit(0.38, "cm"),
      legend.key.height = grid::unit(0.14, "cm"),
      legend.margin = margin(0, 0, 0, 0),
      legend.box.margin = margin(0, 0, 0, 0),
      plot.margin = margin(3, 4, 3, 3),
      plot.tag = element_text(
        size = base_size + 0.7,
        face = "bold",
        family = family,
        color = "#111827"
      )
    )
}

status_summary <- status_summary %>%
  mutate(
    fraction_of_screened = n / total_n,
    fraction_of_numeric_screened = if_else(
      Screening_status != "AbELA-NS", n / numeric_screened_n, NA_real_
    ),
    # Existing column uses numeric records that entered QC as its denominator.
    fraction_of_numeric = if_else(
      Screening_status %in% c("AbELA-Q", "Numeric EC50, not retained"),
      n / qc_input_n,
      NA_real_
    )
  )

write_csv(status_summary,
          file.path(OUTPUT_DIR, "04e_abela_screening_status_summary.csv"))

write_csv(antigen_status_counts,
          file.path(OUTPUT_DIR, "04f_abela_screening_antigen_status_counts.csv"))

antigen_totals <- antigen_status_counts %>%
  distinct(Antigen_label, total, no_signal_fraction) %>%
  arrange(total, no_signal_fraction, Antigen_label) %>%
  mutate(Antigen_label = factor(Antigen_label, levels = Antigen_label))

antigen_levels_by_total <- levels(antigen_totals$Antigen_label)

antigen_status_counts <- antigen_status_counts %>%
  mutate(
    Antigen_label = factor(Antigen_label, levels = antigen_levels_by_total),
    Screening_status = factor(as.character(Screening_status),
                              levels = status_levels)
  )

antigen_totals <- antigen_totals %>%
  mutate(Antigen_label = factor(as.character(Antigen_label),
                                levels = antigen_levels_by_total))

# Show numeric screening records and the final subset retained after QC.
stage_labels <- c("AbELA-Full", "AbELA-NS", "Numeric EC50", "AbELA-Q")
stage_summary <- tibble(
  Stage = factor(stage_labels, levels = rev(stage_labels)),
  n = c(total_n, no_signal_n, numeric_screened_n, retained_n)
) %>%
  mutate(
    fraction_of_screened = n / total_n,
    label = sprintf("%s (%s)", comma(n), percent(fraction_of_screened, accuracy = 0.1))
  )

p_funnel <- ggplot(stage_summary, aes(x = n, y = Stage, fill = as.character(Stage))) +
  geom_col(width = 0.56, color = "white", linewidth = 0.22) +
  geom_text(
    aes(label = label),
    hjust = -0.08,
    size = 2.05,
    family = BASE_FAMILY,
    color = PALETTE_NEUTRAL[["text_dark"]]
  ) +
  scale_fill_manual(values = stage_colors, guide = "none") +
  scale_x_continuous(
    labels = comma,
    expand = expansion(mult = c(0, 0.20))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "Screening records", y = NULL) +
  theme_screening(base_size = 6.9) +
  theme(
    axis.ticks.y = element_blank(),
    axis.text.y = element_text(size = 7.0),
    plot.margin = margin(3, 8, 3, 3)
  )

p_funnel_sfig1 <- ggplot(stage_summary, aes(x = n, y = Stage, fill = as.character(Stage))) +
  geom_col(width = 0.56, color = "white", linewidth = 0.22) +
  geom_text(
    aes(label = label),
    hjust = 1.06,
    size = 2.05,
    family = BASE_FAMILY,
    color = PALETTE_NEUTRAL[["text_dark"]]
  ) +
  scale_fill_manual(values = stage_colors, guide = "none") +
  scale_x_continuous(
    labels = comma,
    expand = expansion(mult = c(0, 0.04))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "Screening records", y = NULL) +
  theme_screening(base_size = 6.2) +
  theme(
    axis.ticks.y = element_blank(),
    axis.text.x = element_text(size = 5.8),
    axis.text.y = element_text(size = 6.0),
    axis.title.x = element_text(size = 6.0),
    plot.margin = margin(4, 7, 4, 4)
  )

# The released S1f panel embeds NimbusSans-Regular.
no_signal_by_antigen <- antigen_status_counts %>%
  distinct(Antigen_label, total, no_signal_fraction) %>%
  arrange(no_signal_fraction, total) %>%
  mutate(Antigen_label = factor(as.character(Antigen_label), levels = Antigen_label))

overall_no_signal_fraction <- no_signal_n / total_n

p_no_signal_fraction <- ggplot(no_signal_by_antigen, aes(
  x = no_signal_fraction,
  y = Antigen_label
)) +
  geom_segment(
    aes(x = 0, xend = no_signal_fraction, yend = Antigen_label),
    color = "#D5D8DE",
    linewidth = 0.42,
    lineend = "round"
  ) +
  geom_vline(
    xintercept = overall_no_signal_fraction,
    linetype = "dashed",
    color = ABELA_SLATE,
    linewidth = 0.32
  ) +
  geom_point(
    shape = 21,
    fill = "#EAC8E1",
    color = PALETTE_NEUTRAL[["text_dark"]],
    stroke = 0.30,
    size = 1.74
  ) +
  annotate(
    "text",
    x = min(overall_no_signal_fraction + 0.015, 0.98),
    y = length(levels(no_signal_by_antigen$Antigen_label)) + 0.45,
    label = sprintf("Overall %s", percent(overall_no_signal_fraction, accuracy = 0.1)),
    hjust = 0,
    vjust = 0,
    size = 2.05,
    family = screening_font,
    color = PALETTE_NEUTRAL[["text_mid"]]
  ) +
  scale_x_continuous(
    labels = percent_format(accuracy = 1),
    limits = c(0, 1.02),
    breaks = c(0, 0.25, 0.50, 0.75, 1.00),
    expand = expansion(mult = c(0, 0.03))
  ) +
  coord_cartesian(clip = "off") +
  labs(x = "No-signal fraction", y = NULL) +
  theme_screening(base_size = 6.5, family = screening_font) +
  theme(
    legend.position = "none",
    plot.margin = margin(5, 5, 3, 3)
  )

p_no_signal_fraction_sfig1 <- p_no_signal_fraction +
  theme_screening(base_size = 6.2, family = screening_font) +
  theme(
    legend.position = "none",
    axis.text.y = element_text(size = 5.8),
    axis.text.x = element_text(size = 5.8),
    axis.title.x = element_text(size = 6.0),
    plot.margin = margin(4, 5, 4, 4)
  )

ec50_labels <- c("<1", "1-10", "10-100", "100-1k", "1k-10k",
                 "10k-100k", ">=100k")
ec50_labels_plot <- c("<1", "1-10", "10-100", "100-1k", "1k-10k",
                      "10k-100k", ">=100k")

ec50_bin_summary <- read_csv(file.path(DATA_DIR, "04g_abela_numeric_ec50_retention_bins.csv"),
                            show_col_types = FALSE) %>%
  mutate(EC50_bin = factor(EC50_bin, levels = ec50_labels),
         Screening_status = factor(Screening_status,
                                   levels = c("Numeric EC50, not retained", "AbELA-Q")))

# Check the plotted totals against the screening and retention counts in panel e.
stopifnot(total_n == 822, no_signal_n == 588, numeric_screened_n == 234, retained_n == 222,
          !anyNA(ec50_bin_summary),
          nrow(ec50_bin_summary) == 2L * length(ec50_labels),
          !anyDuplicated(ec50_bin_summary[c("EC50_bin", "Screening_status")]),
          all(ec50_bin_summary$n >= 0 & ec50_bin_summary$n == floor(ec50_bin_summary$n)),
          all(ec50_bin_summary$total == ave(ec50_bin_summary$n, ec50_bin_summary$EC50_bin, FUN = sum)),
          sum(ec50_bin_summary$n) == numeric_screened_n,
          sum(ec50_bin_summary$n[ec50_bin_summary$Screening_status == "AbELA-Q"]) == retained_n)

write_csv(ec50_bin_summary,
          file.path(OUTPUT_DIR, "04g_abela_numeric_ec50_retention_bins.csv"))

ec50_bin_totals <- ec50_bin_summary %>%
  distinct(EC50_bin, total) %>%
  filter(total > 0)

# A white stroke can obscure a one-record segment at manuscript size.
thin_bins <- ec50_bin_summary$EC50_bin[ec50_bin_summary$n == 1L]
p_ec50_bins <- ggplot(
  ec50_bin_summary,
  aes(x = EC50_bin, y = n, fill = Screening_status)
) +
  geom_col(aes(group = Screening_status,
               colour = ifelse(EC50_bin %in% thin_bins, NA_character_, "white")),
           width = 0.66, linewidth = 0.18) +
  scale_colour_identity(guide = "none") +
  geom_text(
    data = ec50_bin_totals,
    aes(x = EC50_bin, y = total, label = total),
    inherit.aes = FALSE,
    vjust = -0.35,
    size = 2.05,
    family = BASE_FAMILY,
    color = PALETTE_NEUTRAL[["text_dark"]]
  ) +
  scale_fill_manual(
    values = status_colors[c("Numeric EC50, not retained", "AbELA-Q")],
    name = NULL,
    guide = "none"
  ) +
  scale_y_continuous(
    labels = comma,
    expand = expansion(mult = c(0, 0.12))
  ) +
  scale_x_discrete(
    labels = ec50_labels_plot,
    drop = FALSE
  ) +
  labs(x = "EC50 range (ng/mL)", y = "Records with numeric EC50") +
  theme_screening(base_size = 6.5) +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1, vjust = 1,
                               size = 5.6),
    axis.title.y = element_text(size = 5.9, margin = margin(r = 3)),
    legend.position = "none",
    plot.margin = margin(4, 4, 5, 4)
  )

p_ec50_bins_sfig1 <- p_ec50_bins +
  theme_screening(base_size = 6.2) +
  theme(
    axis.text.x = element_text(angle = 24, hjust = 1, vjust = 1,
                               size = 5.8),
    axis.text.y = element_text(size = 5.8),
    axis.title.x = element_text(size = 6.0),
    axis.title.y = element_text(size = 6.0, margin = margin(r = 4)),
    legend.position = "none",
    plot.margin = margin(4, 4, 5, 4)
  )

save_figure_unified(
  p_funnel_sfig1,
  "sfig1e_abela_full_screening_funnel",
  OUTPUT_DIR,
  width = SFIG1_WIDE_55MM_WIDTH,
  height = SFIG1_55MM_HEIGHT,
  dpi = FIG_DPI
)

save_figure_unified(
  p_no_signal_fraction_sfig1,
  "sfig1f_abela_full_no_signal_fraction_by_antigen",
  OUTPUT_DIR,
  width = SFIG1_WIDE_55MM_WIDTH,
  height = SFIG1_55MM_HEIGHT,
  dpi = FIG_DPI
)

save_figure_unified(
  p_ec50_bins_sfig1,
  "sfig1g_abela_q_ec50_retention_bins",
  OUTPUT_DIR,
  width = SFIG1_WIDE_55MM_WIDTH,
  height = SFIG1_55MM_HEIGHT,
  dpi = FIG_DPI
)

message("Saved AbELA screening overview figures.")
if (!is.na(SCRIPT_PATH)) {
  message(sprintf("Script: %s", SCRIPT_PATH))
}
