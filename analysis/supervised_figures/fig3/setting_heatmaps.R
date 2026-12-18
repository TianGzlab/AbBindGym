# Draw the paired-setting heatmaps for Supplementary Fig. S4a.
BASE_FAMILY <- FONT_FAMILY
CATEGORY_COLORS <- get_type_colors_unified()
CATEGORY_ORDER <- c("Antibody-Specific", "Structure-Aware", "Masked LM", "Autoregressive", "T5-Based", "Baseline", "Other")
get_model_category <- function(model_name) {
  key <- tolower(str_squish(as.character(model_name)))
  case_when(
    str_detect(key, "one-hot|onehot|aaindex") ~ "Baseline",
    str_detect(key, "saprot|prosst") ~ "Structure-Aware",
    str_detect(key, "prott5|prot_t5") ~ "T5-Based",
    key %in% c("ablang2", "antiberty", "igbert", "igt5", "igt5 unpaired", "mage") ~ "Antibody-Specific",
    str_detect(key, "proteinglm") & str_detect(key, "clm") ~ "Autoregressive",
    str_detect(key, "proteinglm") & str_detect(key, "mlm") ~ "Masked LM",
    str_detect(key, "progen2|progen3|protgpt") ~ "Autoregressive",
    str_detect(key, "esm|bert|ankh|venusplm|aido|roberta") ~ "Masked LM",
    TRUE ~ "Other"
  )
}
short_model_label <- function(x) {
  x %>%
    str_replace(" \\(AF2\\)", "") %>%
    str_replace("^IgBERT Unpaired$", "IgBERT-U") %>%
    str_replace("^IgT5 Unpaired$", "IgT5-U") %>%
    str_replace("^VenusPLM 300M$", "VenusPLM") %>%
    str_replace("^AIDO Protein 16B$", "AIDO 16B") %>%
    str_replace("^ProteinGLM (\\d+B) \\(MLM\\)$", "ProtGLM \\1 M") %>%
    str_replace("^ProteinGLM (\\d+B) \\(CLM\\)$", "ProtGLM \\1 C") %>%
    str_replace("^ProteinGLM", "ProtGLM") %>%
    str_replace("^SaProt-1\\.3B$", "SaProt-1.3B") %>%
    str_replace("^SaProt-650M$", "SaProt-650M")
}
theme_heat <- function() {
  theme_minimal(base_size = 8, base_family = BASE_FAMILY) +
    theme(
      plot.background = element_rect(fill = "white", color = NA),
      panel.background = element_rect(fill = "white", color = NA),
      panel.grid = element_blank(),
      axis.title = element_blank(),
      axis.line = element_blank(),
      axis.ticks = element_blank(),
      legend.background = element_rect(fill = "white", color = NA),
      legend.key = element_rect(fill = "white", color = NA)
    )
}
build_group_plot <- function(group_cfg) {
  dataset_files <- setNames(file.path(DATA_DIR, unlist(DATASET_FILES_MASTER[group_cfg$datasets])), group_cfg$datasets)

  all_data <- map_dfr(names(dataset_files), function(dataset_name) {
    df <- read_csv(dataset_files[[dataset_name]], show_col_types = FALSE)
    if (!"DisplayName" %in% names(df)) stop(sprintf("DisplayName missing in %s", dataset_files[[dataset_name]]))
    df %>%
      mutate(
        Dataset = dataset_name,
        Spearman = suppressWarnings(as.numeric(Spearman)),
        DisplayName = as.character(DisplayName)
      ) %>%
      select(DisplayName, Dataset, Spearman)
  }) %>%
    filter(!is.na(Spearman))

  summary_df <- all_data %>%
    group_by(DisplayName, Dataset) %>%
    summarise(Spearman = mean(Spearman, na.rm = TRUE), .groups = "drop") %>%
    group_by(DisplayName) %>%
    mutate(
      Mean = mean(Spearman, na.rm = TRUE),
      Category = get_model_category(DisplayName)
    ) %>%
    ungroup()

  model_order <- summary_df %>%
    distinct(DisplayName, Mean) %>%
    arrange(desc(Mean), DisplayName) %>%
    pull(DisplayName)

  model_labels <- short_model_label(model_order)
  rows <- c("Mean", group_cfg$datasets)

  wide_df <- summary_df %>%
    select(DisplayName, Dataset, Spearman) %>%
    pivot_wider(names_from = Dataset, values_from = Spearman) %>%
    mutate(Mean = rowMeans(select(., all_of(group_cfg$datasets)), na.rm = TRUE)) %>%
    select(DisplayName, all_of(rows))

  plot_long <- wide_df %>%
    mutate(DisplayName = factor(DisplayName, levels = model_order)) %>%
    pivot_longer(cols = all_of(rows), names_to = "Row", values_to = "Value") %>%
    mutate(
      Row = factor(Row, levels = rows),
      Raw = Value
    )

  model_meta <- summary_df %>%
    distinct(DisplayName, Category) %>%
    filter(DisplayName %in% model_order) %>%
    mutate(
      DisplayName = factor(DisplayName, levels = model_order),
      Category = factor(Category, levels = CATEGORY_ORDER)
    )

  # Geometry borrowed from the compact standalone heatmap template.
  out_w_mm <- 208
  out_h_mm <- if (length(rows) == 4) 52 else 46
  top_legend_h_mm <- 7.6
  strip_h_mm <- 4.2
  main_body_h_mm <- out_h_mm - top_legend_h_mm
  heat_h_mm <- main_body_h_mm - strip_h_mm
  xlabel_bottom_pad <- 0.34

  tile_width <- 1.20
  tile_height <- 0.070
  cell_gap <- 0.006
  strip_tile_height <- 0.52
  strip_tile_width <- tile_width
  left_pad <- strip_tile_width / 2 + 0.22
  right_pad <- strip_tile_width / 2 + 0.22
  edge_pad_y <- 0.02

  col_step <- tile_width + cell_gap
  x_positions <- seq(1, by = col_step, length.out = length(model_order))
  x_pos_map <- setNames(x_positions, model_order)
  x_limits <- c(min(x_positions) - left_pad, max(x_positions) + right_pad)

  x_range <- diff(x_limits)
  rendered_gap_factor <- (cell_gap * out_w_mm) / (x_range * heat_h_mm)
  row_gap <- 0.004
  row_step <- tile_height + row_gap
  row_y <- ((length(rows) - 1) * row_step + 1) - row_step * c(0:(length(rows) - 1))
  names(row_y) <- rows
  xlabel_y <- min(row_y) - tile_height / 2 - row_gap * 1.4
  y_limits <- c(xlabel_y - xlabel_bottom_pad, max(row_y) + tile_height / 2 + edge_pad_y)

  plot_df <- plot_long %>%
    mutate(
      x_pos = unname(x_pos_map[as.character(DisplayName)]),
      y_pos = unname(row_y[as.character(Row)])
    )

  strip_plot_df <- model_meta %>%
    mutate(
      x_pos = unname(x_pos_map[as.character(DisplayName)]),
      y = 1.0
    )

  xlabel_plot_df <- tibble(
    x_pos = x_positions,
    y = xlabel_y,
    label = model_labels
  )

  p_strip <- ggplot(strip_plot_df, aes(x = x_pos, y = y, fill = Category)) +
    geom_tile(width = strip_tile_width, height = strip_tile_height) +
    scale_fill_manual(values = CATEGORY_COLORS, guide = "none") +
    scale_x_continuous(limits = x_limits, expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.55, 1.45), expand = c(0, 0)) +
    coord_cartesian(clip = "off") +
    theme_void(base_family = BASE_FAMILY) +
    theme(plot.margin = margin(t = 4, r = 0.5, b = 0, l = 4))

  p_heat <- ggplot(plot_df, aes(x = x_pos, y = y_pos, fill = Value)) +
    geom_tile(width = tile_width, height = tile_height, color = "white", linewidth = 0.15) +
    scale_fill_gradientn(
      colours = PALETTE_HEAT_DIVERGING_MAIN,
      values = scales::rescale(PALETTE_HEAT_SEQ_BLUE_FOCUS_BREAKS, from = c(-0.2, 0.65)),
      limits = c(-0.2, 0.65),
      breaks = c(-0.2, 0.0, 0.2, 0.4, 0.6),
      oob = scales::squish,
      na.value = "grey90",
      name = "Spearman"
    ) +
    scale_x_continuous(breaks = x_positions, labels = model_labels, limits = x_limits, expand = c(0, 0)) +
    scale_y_continuous(breaks = unname(row_y), labels = rows, limits = y_limits, expand = c(0, 0)) +
    coord_cartesian(clip = "off") +
    theme_heat() +
    theme(
      axis.text.y = element_text(size = 7.6, margin = margin(r = 3), color = "black"),
      axis.text.x = element_blank(),
      legend.position = "right",
      legend.justification = c(0.5, 0.94),
      legend.box.just = "top",
      legend.key.height = unit(16, "mm"),
      legend.key.width = unit(4, "pt"),
      legend.spacing.x = unit(2, "pt"),
      legend.margin = margin(l = -6, r = 0, t = 0, b = 0),
      legend.title = element_text(angle = 90, hjust = 0.5, vjust = 0.5, size = 7.8, margin = margin(t = 2)),
      plot.margin = margin(t = 0, r = 5, b = 0, l = 4)
    ) +
    geom_text(aes(label = sprintf("%.2f", Raw)), size = 1.95, color = "black", family = BASE_FAMILY, show.legend = FALSE) +
    geom_text(
      data = xlabel_plot_df,
      aes(x = x_pos, y = y, label = label),
      inherit.aes = FALSE,
      angle = 60,
      hjust = 1,
      vjust = 1,
      size = 6.0 / .pt,
      family = BASE_FAMILY,
      color = "black"
    ) +
    guides(fill = guide_colorbar(
      barheight = unit(16, "mm"),
      barwidth = unit(4, "pt"),
      title.position = "right"
    ))

  present_categories <- CATEGORY_ORDER[CATEGORY_ORDER %in% unique(as.character(model_meta$Category))]
  legend_df <- tibble(Category = factor(present_categories, levels = present_categories))

  p_legend_source <- ggplot(legend_df, aes(x = 1, y = 1, color = Category)) +
    geom_point(size = 1.9) +
    scale_color_manual(values = CATEGORY_COLORS, name = "Model Category", breaks = present_categories) +
    theme_void(base_family = BASE_FAMILY, base_size = 9) +
    theme(
      legend.position = "top",
      legend.direction = "horizontal",
      legend.justification = "center",
      legend.title = element_text(size = 8.2),
      legend.text = element_text(size = 6.8, margin = margin(l = 2, r = 3)),
      legend.box.spacing = unit(0, "pt"),
      legend.margin = margin(0, 0, -4, 0),
      legend.box.just = "center",
      legend.spacing.x = unit(4.0, "pt"),
      legend.key.spacing.x = unit(1.6, "pt"),
      legend.key.width = unit(0.34, "cm"),
      legend.key.height = unit(0.24, "cm")
    ) +
    guides(color = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(size = 1.9)))

  category_legend <- cowplot::get_legend(p_legend_source)

  p_stack <- plot_grid(
    p_strip,
    p_heat,
    ncol = 1,
    rel_heights = c(strip_h_mm, heat_h_mm),
    align = "v",
    axis = "lr"
  )

  p_final <- plot_grid(
    category_legend,
    p_stack,
    ncol = 1,
    rel_heights = c(top_legend_h_mm, out_h_mm - top_legend_h_mm),
    align = "v",
    axis = "lr"
  )

  list(plot = p_final, width_mm = out_w_mm, height_mm = out_h_mm)
}
