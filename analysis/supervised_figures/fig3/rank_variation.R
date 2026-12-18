# Show variation in model ranks across eight settings.
median_mean_rank <- median(complete_model_ranks$mean_rank, na.rm = TRUE)
median_sd_rank   <- median(complete_model_ranks$sd_rank,   na.rm = TRUE)
key_models_for_plot <- c(
  "ESM2-150M",
  "VenusPLM 300M",
  "ProGen2 Large",
  "ProGen2 BFD90",
  "ProSST-1024",
  "MAGE"
)
rank_labels <- complete_model_ranks %>%
  filter(DisplayName %in% key_models_for_plot)
rank_plot <- ggplot(
  complete_model_ranks,
  aes(x = mean_rank, y = sd_rank)
) +
  annotate(
    "rect",
    xmin = 0, xmax = median_mean_rank,
    ymin = 0, ymax = median_sd_rank,
    fill = "#E5F1E8", alpha = 0.38
  ) +
  geom_vline(
    xintercept = median_mean_rank,
    linetype = "dashed",
    color = "grey65",
    linewidth = 0.35
  ) +
  geom_hline(
    yintercept = median_sd_rank,
    linetype = "dashed",
    color = "grey65",
    linewidth = 0.35
  ) +
  geom_point(
    data = filter(complete_model_ranks, !DisplayName %in% key_models_for_plot),
    aes(fill = Type),
    shape = 21,
    color = "grey60",
    stroke = 0.09,
    size = 2.2,
    alpha = 0.55
  ) +
  geom_point(
    data = filter(complete_model_ranks, DisplayName %in% key_models_for_plot),
    aes(fill = Type),
    shape = 21,
    color = "grey55",
    stroke = 0.16,
    size = 3.4,
    alpha = 0.98,
    show.legend = FALSE
  ) +
  geom_text_repel(
    data = rank_labels,
    aes(label = DisplayName),
    nudge_x = c(-1.3, -4, -2.0, -4.4, 9, -0.8)[match(rank_labels$DisplayName, key_models_for_plot)],
    nudge_y = c(-0.9, -0.75, -0.7, 0.9, 0.6, 1.1)[match(rank_labels$DisplayName, key_models_for_plot)],
    size          = 2.35,
    family        = FONT_FAMILY,
    fontface      = "plain",
    box.padding   = 0.42,
    point.padding = 0.34,
    segment.size  = 0.22,
    segment.color = "grey55",
    color         = "black",
    min.segment.length = 0,
    max.overlaps  = 30,
    force         = 4.0,
    seed          = 456,
    show.legend   = FALSE
  ) +
  scale_fill_manual(values = cat_colors, name = NULL) +
  scale_x_continuous(
    breaks = seq(0, 40, 5),
    expand = expansion(mult = c(0.02, 0.06))
  ) +
  scale_y_continuous(
    breaks = seq(0, 20, 5),
    expand = expansion(mult = c(0.02, 0.08))
  ) +
  labs(
    x = "Average rank across 10 datasets ↓",
    y = "Rank variability across 10 datasets ↓"
  ) +
  coord_cartesian(clip = "off") +
  cowplot::theme_cowplot(font_size = 9, line_size = 0.25) +
  theme(
    text = element_text(family = FONT_FAMILY),
    axis.text = element_text(size = FONT_AXIS_TEXT, color = "black"),
    axis.title = element_text(size = FONT_AXIS_TITLE, color = "black"),
    axis.line = element_line(color = "black", linewidth = 0.25),
    axis.ticks = element_line(color = "black", linewidth = 0.25),
    axis.ticks.length = unit(1.5, "mm"),
    legend.position = "top",
    legend.justification = c(0, 1),
    legend.direction = "horizontal",
    legend.title = element_blank(),
    legend.text = element_text(size = FONT_LEGEND_TEXT - 0.4, color = "black"),
    legend.key.size = unit(0.20, "cm"),
    legend.spacing.x = unit(-0.04, "cm"),
    legend.margin = margin(t = 0, r = 0, b = 0, l = -12),
    plot.margin = margin(t = 5, r = 10, b = 7, l = 8)
  ) +
  guides(fill = guide_legend(
    nrow = 2,
    byrow = TRUE,
    override.aes = list(shape = 21, size = 2.8, color = "grey55", stroke = 0.12, alpha = 0.95)
  ))
