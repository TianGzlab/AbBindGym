# Compare zero-shot and supervised model summaries.
x_pad <- diff(range(merged$ZS_Score,  na.rm = TRUE)) * 0.08
y_pad <- diff(range(merged$SUP_Score, na.rm = TRUE)) * 0.08
x_lim <- range(merged$ZS_Score,  na.rm = TRUE) + c(-x_pad, x_pad)
y_lim <- range(merged$SUP_Score, na.rm = TRUE) + c(-y_pad, y_pad)
zs_leading_cut <- sort(merged$ZS_Score, decreasing = TRUE)[LEADING_TIER_N]
sup_leading_cut <- sort(merged$SUP_Score, decreasing = TRUE)[LEADING_TIER_N]
joint_leader_count <- sum(
  merged$ZS_Score >= zs_leading_cut & merged$SUP_Score >= sup_leading_cut,
  na.rm = TRUE
)
spearman_rho <- suppressWarnings(cor(merged$ZS_Score, merged$SUP_Score,
                                     method = "spearman", use = "complete.obs"))
pearson_r <- suppressWarnings(cor(merged$ZS_Score, merged$SUP_Score,
                                  method = "pearson", use = "complete.obs"))
cat(sprintf("  Top-%d guide — zero-shot x: %.3f | supervised y: %.3f | joint leaders: %d\n",
            LEADING_TIER_N, zs_leading_cut, sup_leading_cut, joint_leader_count))
cat(sprintf("  Cross-regime correlation — Spearman rho: %.3f | Pearson r: %.3f\n",
            spearman_rho, pearson_r))
cat("Building plot...\n")
family_order <- c("Structure-Aware", "Masked LM", "T5-Based",
                  "Autoregressive", "Antibody-Specific", "Baseline", "Other")
family_colors <- PALETTE_MODEL_TYPE
NUDGE_Y <- c(
  "SaProt-1.3B (AF2)"   =  0.08,
  "SaProt-650M (AF2)"   =  0.085,
  "SaProt-35M (AF2)"    =  0.00,
  "ProSST-4096"         =  0.00,
  "VenusPLM 300M"       =  0.03,
  "ProGen2 Large"       =  0.01,
  "ESM2-3B"             = -0.042,
  "ESMC 600M"           =  0.00,
  "ProteinGLM 3B (MLM)" =  0.00,
  "AbLang2"             =  0.00
)
NUDGE_X <- c(
  "SaProt-1.3B (AF2)"   = -0.050,
  "SaProt-650M (AF2)"   = -0.028,
  "SaProt-35M (AF2)"    =  0.00,
  "ProSST-4096"         =  0.00,
  "VenusPLM 300M"       = -0.032,
  "ProGen2 Large"       = -0.01,
  "ESM2-3B"             = -0.030,
  "ESMC 600M"           = -0.005,
  "ProteinGLM 3B (MLM)" =  0.005,
  "AbLang2"             =  0.00
)
label_df <- merged %>%
  filter(IsLabel) %>%
  mutate(
    nudge_y = coalesce(NUDGE_Y[DisplayName], 0),
    nudge_x = coalesce(NUDGE_X[DisplayName], 0)
  )
p <- ggplot(merged, aes(x = ZS_Score, y = SUP_Score)) +

  # Highlight the joint top-tier region. It is empty in the current benchmark,
  # which is the visual signature of the cross-paradigm dissociation.
  annotate("rect",
    xmin = zs_leading_cut, xmax = x_lim[2],
    ymin = sup_leading_cut, ymax = y_lim[2],
    fill = PALETTE_NEUTRAL[["bg_light"]],
    color = PALETTE_NEUTRAL[["line_light"]],
    linewidth = 0.18,
    alpha = 0.85
  ) +

  # Top-tier reference lines.
  geom_vline(xintercept = zs_leading_cut,  linetype = "dashed",
             linewidth = 0.28, color = PALETTE_NEUTRAL[["line_mid"]]) +
  geom_hline(yintercept = sup_leading_cut, linetype = "dashed",
             linewidth = 0.28, color = PALETTE_NEUTRAL[["line_mid"]]) +

  # All points (background layer)
  geom_point(
    aes(fill = Family),
    shape = 21,
    size  = 2.2,
    stroke = 0.22,
    color  = "white",
    alpha  = 0.75
  ) +

  # Highlighted / labelled points (foreground layer)
  geom_point(
    data = label_df,
    aes(fill = Family),
    shape  = 21,
    size   = 3.2,
    stroke = 0.45,
    color  = "grey15",
    alpha  = 1
  ) +

  # Labels with repel — per-model nudge to lift right-side labels off points
  geom_text_repel(
    data          = label_df,
    aes(label = ShortLabel),
    nudge_y       = label_df$nudge_y,
    nudge_x       = label_df$nudge_x,
    size          = 2.05,
    family        = FONT_FAMILY,
    fontface      = "plain",
    color         = "grey20",
    box.padding   = 0.40,
    point.padding = 0.25,
    segment.color = "grey72",
    segment.size  = 0.18,
    max.overlaps  = Inf,
    force         = 1.2,
    min.segment.length = 0,
    seed          = 42,
    show.legend   = FALSE
  ) +

  # In-panel interpretation labels.
  annotate("label",
    x = x_lim[1] + 0.02 * diff(x_lim),
    y = y_lim[2] - 0.04 * diff(y_lim),
    label = sprintf("n = %d eligible models\nSpearman rho = %.3f\nPearson r = %.3f",
                    nrow(merged), spearman_rho, pearson_r),
    hjust = 0, vjust = 1,
    size = 1.7, family = FONT_FAMILY,
    color = PALETTE_NEUTRAL[["text_mid"]],
    fill = "white", linewidth = 0
  ) +
  annotate("label",
    x = zs_leading_cut + 0.50 * (x_lim[2] - zs_leading_cut),
    y = sup_leading_cut + 0.56 * (y_lim[2] - sup_leading_cut),
    label = sprintf("No shared\ntop-%d model", LEADING_TIER_N),
    hjust = 0.5, vjust = 0.5,
    size = 1.75, family = FONT_FAMILY,
    color = PALETTE_NEUTRAL[["text_mid"]],
    fill = "white", linewidth = 0.12
  ) +
  scale_fill_manual(
    values = family_colors,
    breaks = intersect(family_order, unique(merged$Family)),
    name   = NULL,
    guide  = guide_legend(
      nrow = 1,
      byrow = TRUE,
      override.aes = list(
        shape  = 21,
        size   = 2.1,
        stroke = 0.35,
        color  = "white",
        alpha  = 1
      )
    )
  ) +

  scale_x_continuous(
    name   = "Zero-shot composite score\n(mean Spearman; 4 datasets)",
    breaks = scales::breaks_extended(n = 5),
    expand = expansion(mult = 0)
  ) +
  scale_y_continuous(
    name   = "Supervised composite score\n(normalized mean rank; 8 settings)",
    breaks = scales::breaks_extended(n = 5),
    expand = expansion(mult = 0)
  ) +

  coord_cartesian(xlim = x_lim, ylim = y_lim, clip = "off") +

  theme_unified(base_size = FONT_BASE, base_family = FONT_FAMILY) +
  theme(
    legend.position        = "top",
    legend.direction       = "horizontal",
    legend.justification   = "center",
    legend.box             = "horizontal",
    legend.text            = element_text(size = FONT_LEGEND_TEXT - 1.6,
                                          color = "grey20", family = FONT_FAMILY),
    legend.background      = element_blank(),
    legend.key             = element_blank(),
    legend.key.width       = unit(0.18, "cm"),
    legend.key.height      = unit(0.15, "cm"),
    legend.spacing.x       = unit(1, "pt"),
    legend.spacing.y       = unit(0, "pt"),
    legend.margin          = margin(0, 0, 2, 0),
    axis.title.x           = element_text(size = FONT_AXIS_TITLE),
    axis.title.y           = element_text(size = FONT_AXIS_TITLE),
    axis.text              = element_text(size = FONT_AXIS_TEXT),
    plot.margin            = margin(2, 10, 2, 2)
  )
