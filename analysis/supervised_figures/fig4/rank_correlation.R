# Cluster settings and draw the correlation matrix and marginal means.
dist_mat  <- as.dist(1 - cor_mat)
hc        <- hclust(dist_mat, method = "average")
ds_order  <- hc$labels[hc$order]
cor_long <- as.data.frame(cor_mat) %>%
  rownames_to_column("Dataset_x") %>%
  pivot_longer(-Dataset_x, names_to = "Dataset_y", values_to = "rho") %>%
  mutate(
    Dataset_x = factor(Dataset_x, levels = ds_order),
    Dataset_y = factor(Dataset_y, levels = rev(ds_order)),
    x_id = match(as.character(Dataset_x), ds_order),
    y_id = match(as.character(Dataset_y), rev(ds_order))
  )
CORR_COLORS <- PALETTE_HEAT_DIVERGING_MAIN
mean_rho <- tibble(
  Dataset  = dataset_names,
  mean_rho = map_dbl(dataset_names, function(d) {
    others <- setdiff(dataset_names, d)
    mean(cor_mat[d, others], na.rm = TRUE)
  })
) %>%
  mutate(
    Dataset = factor(Dataset, levels = rev(ds_order)),
    y_id = match(as.character(Dataset), rev(ds_order))
  )
bar_zero_x <- length(ds_order) + 1.20
bar_zero_x <- bar_zero_x + .75
bar_scale  <- 1.85
bar_tick_values <- c(-0.2, 0, 0.2, 0.4)
bar_tick_df <- tibble(
  tick_value = bar_tick_values,
  x = bar_zero_x + bar_tick_values * bar_scale
)
mean_rho_rect <- mean_rho %>%
  transmute(
    Dataset,
    y_id,
    xmin = pmin(bar_zero_x, bar_zero_x + mean_rho * bar_scale),
    xmax = pmax(bar_zero_x, bar_zero_x + mean_rho * bar_scale),
    ymin = y_id - 0.325,
    ymax = y_id + 0.325,
    mean_rho
  )
fig <- ggplot() +
  geom_segment(
    data = bar_tick_df,
    aes(x = x, xend = x, y = 0.5, yend = length(ds_order) + 0.5),
    inherit.aes = FALSE,
    linewidth = 0.25,
    color = "grey93"
  ) +
  geom_tile(
    data = cor_long,
    aes(x = x_id, y = y_id, fill = rho),
    width = 0.98,
    height = 0.98,
    color = "white",
    linewidth = 0.4
  ) +
  geom_text(
    data = cor_long,
    aes(
      x = x_id,
      y = y_id,
      label = sprintf("%.2f", rho),
      color = abs(rho) > 0.55
    ),
    size = 3.85,
    family = FONT_FAMILY
  ) +
  geom_segment(
    aes(
      x = bar_zero_x,
      xend = bar_zero_x,
      y = 0.5,
      yend = length(ds_order) + 0.5
    ),
    inherit.aes = FALSE,
    linewidth = 0.3,
    color = "grey60",
    linetype = "dashed"
  ) +
  geom_rect(
    data = mean_rho_rect,
    aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax, fill = mean_rho),
    inherit.aes = FALSE
  ) +
  geom_text(
    data = mean_rho,
    aes(
      x = bar_zero_x + mean_rho * bar_scale + ifelse(mean_rho >= 0, 0.05, -0.05),
      y = y_id,
      label = sprintf("%.2f", mean_rho),
      hjust = ifelse(mean_rho >= 0, 0, 1)
    ),
    inherit.aes = FALSE,
    size = 3.45,
    family = FONT_FAMILY,
    color = "grey20"
  ) +
  annotate(
    "text",
    x = mean(bar_tick_df$x),
    y = length(ds_order) + 0.72,
    label = "Mean Spearman \u03c1",
    family = FONT_FAMILY,
    size = 3.15,
    color = "grey15",
    hjust = 0.5,
    vjust = 0.5
  ) +
  scale_fill_gradientn(
    colors = CORR_COLORS,
    limits = c(-1, 1),
    name   = "Rank correlation (\u03c1)",
    breaks = c(-1, -0.5, 0, 0.5, 1),
    labels = c("-1.0", "-0.5", "0", "0.5", "1.0")
  ) +
  scale_color_manual(
    values = c("FALSE" = "grey20", "TRUE" = "white"),
    guide = "none"
  ) +
  scale_x_continuous(
    breaks = seq_along(ds_order),
    labels = ds_order,
    limits = c(0.5, bar_zero_x + 0.55 * bar_scale + 0.95),
    expand = c(0, 0)
  ) +
  scale_y_continuous(
    breaks = seq_along(rev(ds_order)),
    labels = rev(ds_order),
    limits = c(0.5, length(ds_order) + 0.95),
    expand = c(0, 0)
  ) +
  labs(x = NULL, y = NULL) +
  coord_cartesian(clip = "off") +
  theme_classic(base_size = FONT_BASE, base_family = FONT_FAMILY) +
  theme(
    plot.background  = element_rect(fill = "white", color = NA),
    panel.background = element_rect(fill = "white", color = NA),
    axis.line        = element_blank(),
    axis.ticks       = element_blank(),
    axis.text.x      = element_text(
      angle = 40, hjust = 1, vjust = 1,
      size = FONT_AXIS_TEXT * TEXT_SCALE, color = "grey15"
    ),
    axis.text.y      = element_text(size = FONT_AXIS_TEXT * TEXT_SCALE, color = "grey15"),
    legend.position  = "bottom",
    legend.title     = element_text(size = FONT_LEGEND_TITLE * TEXT_SCALE, color = "grey15"),
    legend.text      = element_text(size = FONT_LEGEND_TEXT * TEXT_SCALE, color = "grey15"),
    legend.key.width = unit(1.25, "cm"),
    legend.key.height = unit(0.22, "cm"),
    legend.direction = "horizontal",
    legend.box.spacing = unit(1.0, "pt"),
    plot.margin      = margin(0, 8, 0, 0)
  ) +
  guides(fill = guide_colorbar(
    direction = "horizontal",
    title.position = "left",
    title.hjust = 0.5,
    barwidth  = 5.0,
    barheight = 0.45,
    ticks.linewidth = 0.4,
    frame.linewidth = 0.3,
    frame.colour    = "grey60"
  ))
