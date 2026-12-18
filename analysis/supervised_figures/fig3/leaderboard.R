# Standardise scores by setting and order models by their mean Z-score.

data_with_z <- all_data_raw %>%
  group_by(Dataset) %>%
  mutate(
    mu = mean(Score),
    sig = sd(Score),
    Z_Score = ifelse(sig > 0, (Score - mu) / sig, 0)
  ) %>%
  ungroup() %>%
  select(-mu, -sig)
D_total <- length(DATASET_FILES)
model_coverage <- data_with_z %>% count(Model) %>% pull(n)
if (!all(model_coverage == D_total)) {
  warning("Some models lack scores for one or more datasets.")
  print(data_with_z %>% count(Model) %>% filter(n != D_total))
}
overall_scores <- data_with_z %>%
  group_by(Model) %>%
  summarise(
    Mean_Z = mean(Z_Score, na.rm = TRUE),
    # Bootstrap across settings.
    CI_L = quantile(replicate(B, mean(sample(Z_Score, replace=TRUE))), 0.025),
    CI_U = quantile(replicate(B, mean(sample(Z_Score, replace=TRUE))), 0.975)
  ) %>%
  mutate(Category = sapply(Model, get_model_category))
plot_order_df <- overall_scores %>%
  arrange(desc(Mean_Z)) %>%
  mutate(Rank = row_number())
model_levels <- rev(plot_order_df$Model)
dataset_labels <- tibble(
  Dataset = rev(SETTING_ORDER_TOP_TO_BOTTOM),
  Dataset_Label = rev(SETTING_ORDER_TOP_TO_BOTTOM)
)
heatmap_data <- data_with_z %>%
  filter(Model %in% plot_order_df$Model) %>%
  left_join(dataset_labels, by = "Dataset") %>%
  mutate(
    Model = factor(Model, levels = model_levels),
    Dataset_Label = factor(Dataset_Label,
                          levels = dataset_labels$Dataset_Label),
    Raw_Label = sprintf("%.2f", Score)
  )
stopifnot(identical(levels(heatmap_data$Dataset_Label), dataset_labels$Dataset_Label))
BASE_FAMILY <- FONT_FAMILY
BASE_SIZE <- FONT_BASE
AXIS_TEXT_SIZE <- FONT_AXIS_TEXT
AXIS_TEXT_X_SIZE <- FONT_AXIS_TEXT
AXIS_TITLE_SIZE <- FONT_AXIS_TITLE
LEGEND_TITLE_SIZE <- FONT_LEGEND_TITLE
LEGEND_TEXT_SIZE <- FONT_LEGEND_TEXT
HEATMAP_TILE_HEIGHT <- 0.94
FIGURE_HEIGHT <- 8.45
LEGEND_TEXT_MARGIN_RIGHT_PT <- 4
LEGEND_ITEM_SPACING_PT <- 6
LEGEND_KEY_SPACING_PT <- 1.5
LEGEND_KEY_WIDTH_CM <- 0.34
LEGEND_KEY_HEIGHT_CM <- 0.30
HEATMAP_SIDE_MARGIN_PT <- 0
FOREST_LEFT_MARGIN_PT <- 0
FOREST_RIGHT_MARGIN_PT <- 5
FOREST_X_EXPAND_LEFT <- 0.015
FOREST_X_EXPAND_RIGHT <- 0.16
HEATMAP_LABEL_SIZE <- 2.7
TRANSPOSED_LABEL_SIZE <- 2.35
TRANSPOSED_CATEGORY_STRIP_REL_HEIGHT <- 0.045
TRANSPOSED_OUTPUT_HEIGHT <- 5.15
MEAN_Z_ROW_LABEL <- "Mean Z-score"
TRANSPOSED_LEFT_MARGIN_PT <- -1
TRANSPOSED_LEGEND_BARHEIGHT_CM <- 3.2
TRANSPOSED_LEGEND_BARWIDTH_CM <- 0.24
TRANSPOSED_RIGHT_MARGIN_PT <- 8
MM_PER_INCH <- 25.4
TRANSPOSED_TARGET_WIDTH_MM <- 210
TRANSPOSED_TARGET_HEIGHT_MM <- 82
TRANSPOSED_EXPORT_WIDTH <- (TRANSPOSED_TARGET_WIDTH_MM / MM_PER_INCH) / FIG_EXPORT_PHYSICAL_SCALE
TRANSPOSED_EXPORT_HEIGHT <- (TRANSPOSED_TARGET_HEIGHT_MM / MM_PER_INCH) / FIG_EXPORT_PHYSICAL_SCALE
TRANSPOSED_BASE_SIZE_PT <- 5.5
TRANSPOSED_AXIS_TEXT_PT <- 5.5
TRANSPOSED_AXIS_TEXT_X_PT <- 5.3
TRANSPOSED_LEGEND_TITLE_PT <- 5.8
TRANSPOSED_LEGEND_TEXT_PT <- 5.5
TRANSPOSED_CELL_TEXT_MM <- 1.88

# Quartz places the first glyph of the longest row label outside the media box
# with a negative margin. Allow two points of padding for export.
if (Sys.info()[["sysname"]] == "Darwin") TRANSPOSED_LEFT_MARGIN_PT <- 2

p_legend <- ggplot(plot_order_df, aes(x = Mean_Z, y = Model, color = Category)) +
  geom_point(size = 3) +
  scale_color_manual(
    values = CATEGORY_COLORS,
    name = "Model Category"
  ) +
  theme_void(base_family = BASE_FAMILY, base_size = BASE_SIZE) +
  theme(
    legend.position = "top",
    legend.direction = "horizontal",
    legend.justification = "center",
    legend.title = element_text(size = TRANSPOSED_AXIS_TEXT_PT, family = BASE_FAMILY),
    legend.text = element_text(
      size = TRANSPOSED_AXIS_TEXT_PT,
      family = BASE_FAMILY,
      margin = margin(l = 0, r = LEGEND_TEXT_MARGIN_RIGHT_PT)
    ),
    legend.box.spacing = unit(0, "pt"),
    legend.margin = margin(-2, 0, -1, 0),
    legend.box.just = "center",
    legend.spacing.x = unit(LEGEND_ITEM_SPACING_PT, "pt"),
    legend.key.spacing.x = unit(LEGEND_KEY_SPACING_PT, "pt"),
    legend.key.width = unit(LEGEND_KEY_WIDTH_CM, "cm"),
    legend.key.height = unit(LEGEND_KEY_HEIGHT_CM, "cm")
  ) +
  guides(color = guide_legend(nrow = 1, override.aes = list(size = 2)))
library(cowplot)
legend <- get_legend(p_legend)
model_levels_x <- plot_order_df %>%
  arrange(desc(Mean_Z)) %>%
  pull(Model) %>%
  as.character()
dataset_levels_y <- dataset_labels$Dataset_Label
dataset_levels_y_transposed <- c(dataset_levels_y, MEAN_Z_ROW_LABEL)
heatmap_data_transposed <- heatmap_data %>%
  mutate(
    Model_X = factor(as.character(Model), levels = model_levels_x),
    Dataset_Y = factor(as.character(Dataset_Label), levels = dataset_levels_y_transposed)
  )
mean_z_row_data <- plot_order_df %>%
  transmute(
    Model_X = factor(as.character(Model), levels = model_levels_x),
    Dataset_Y = factor(MEAN_Z_ROW_LABEL, levels = dataset_levels_y_transposed),
    Z_Score = pmax(pmin(Mean_Z, HEATMAP_LIMITS[2]), HEATMAP_LIMITS[1]),
    Raw_Label = sprintf("%.2f", Mean_Z)
  )
heatmap_data_transposed_full <- bind_rows(
  heatmap_data_transposed %>%
    select(Model_X, Dataset_Y, Z_Score, Raw_Label),
  mean_z_row_data
)
category_strip_data <- plot_order_df %>%
  mutate(
    Model_X = factor(as.character(Model), levels = model_levels_x),
    Strip_Row = factor("Model Category", levels = "Model Category")
  )
p_category_strip <- ggplot(category_strip_data, aes(x = Model_X, y = Strip_Row, fill = Category)) +
  geom_tile(color = "white", linewidth = 0.2, width = 1, height = 0.28) +
  scale_x_discrete(limits = model_levels_x, expand = c(0, 0), drop = FALSE) +
  scale_y_discrete(expand = c(0, 0)) +
  scale_fill_manual(values = CATEGORY_COLORS, drop = FALSE) +
  labs(x = NULL, y = NULL) +
  theme_minimal(base_family = BASE_FAMILY, base_size = TRANSPOSED_BASE_SIZE_PT) +
  theme(
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    axis.text.y = element_blank(),
    axis.ticks.y = element_blank(),
    panel.grid = element_blank(),
    legend.position = "none",
    plot.margin = margin(0, 2, -6, TRANSPOSED_LEFT_MARGIN_PT)
  )
p_heatmap_transposed_base <- ggplot(
  heatmap_data_transposed_full,
  aes(x = Model_X, y = Dataset_Y, fill = Z_Score)
) +
  geom_tile(color = "white", linewidth = 0.2, width = 1, height = 0.94) +
  geom_text(
    aes(label = Raw_Label),
    size = TRANSPOSED_CELL_TEXT_MM,
    family = BASE_FAMILY,
    color = "black",
    show.legend = FALSE
  ) +
  scale_fill_gradientn(
    colors = HEATMAP_COLORS,
    values = scales::rescale(HEATMAP_VALUES, from = HEATMAP_LIMITS),
    breaks = HEATMAP_GUIDE_BREAKS,
    limits = HEATMAP_LIMITS,
    oob = scales::squish,
    na.value = "grey90",
    name = "Z-score",
    guide = guide_colorbar(
      title.position = "top",
      title.hjust = 0.5,
      barwidth = unit(TRANSPOSED_LEGEND_BARWIDTH_CM, "cm"),
      barheight = unit(TRANSPOSED_LEGEND_BARHEIGHT_CM, "cm"),
      direction = "vertical"
    )
  ) +
  scale_x_discrete(limits = model_levels_x, expand = c(0, 0), drop = FALSE) +
  scale_y_discrete(limits = dataset_levels_y_transposed, expand = c(0, 0), drop = FALSE) +
  labs(x = NULL, y = NULL) +
  theme_minimal(base_family = BASE_FAMILY, base_size = TRANSPOSED_BASE_SIZE_PT) +
  theme(
    axis.text.x = element_text(
      angle = 60, hjust = 1, vjust = 1,
      color = "black", size = TRANSPOSED_AXIS_TEXT_X_PT, lineheight = 0.95
    ),
    axis.text.y = element_text(color = "black", size = TRANSPOSED_AXIS_TEXT_PT),
    panel.grid = element_blank(),
    legend.position = "right",
    legend.title = element_text(size = TRANSPOSED_LEGEND_TITLE_PT),
    legend.text = element_text(size = TRANSPOSED_LEGEND_TEXT_PT),
    legend.margin = margin(0, 0, 0, 8),
    legend.box.spacing = unit(6, "pt"),
    plot.margin = margin(0, 2, 4, TRANSPOSED_LEFT_MARGIN_PT)
  )
heatmap_transposed_legend <- cowplot::get_legend(p_heatmap_transposed_base)
p_heatmap_transposed <- p_heatmap_transposed_base +
  theme(
    legend.position = "none",
    plot.margin = margin(-1, 2, 4, TRANSPOSED_LEFT_MARGIN_PT)
  )
p_transposed_heatmap_block <- plot_grid(
  p_category_strip,
  p_heatmap_transposed,
  ncol = 1,
  align = "v",
  axis = "lr",
  rel_heights = c(TRANSPOSED_CATEGORY_STRIP_REL_HEIGHT, 1)
)
p_transposed_legend_column <- plot_grid(
  NULL,
  heatmap_transposed_legend,
  NULL,
  ncol = 1,
  rel_heights = c(0.08, 0.58, 0.34)
)
p_transposed_main <- plot_grid(
  p_transposed_heatmap_block,
  p_transposed_legend_column,
  ncol = 2,
  rel_widths = c(1, 0.032),
  align = "h",
  axis = "tb"
)
p_transposed_final <- plot_grid(
  legend,
  p_transposed_main,
  ncol = 1,
  rel_heights = c(0.11, 1)
) +
  theme(plot.margin = margin(0, TRANSPOSED_RIGHT_MARGIN_PT, 0, 0))
