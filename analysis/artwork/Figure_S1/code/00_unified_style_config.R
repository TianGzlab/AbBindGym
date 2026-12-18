#!/usr/bin/env Rscript
# -*- coding: utf-8 -*-
################################################################################
# Unified Style Configuration for Active MLP Figure Scripts
#
# Purpose:
#   Provide a single source of truth for publication-facing figure style:
#   - typography
#   - line widths
#   - export dimensions
#   - shared color palettes
#   - reusable plotting/export helpers
#
# Design policy:
#   - keep all palette definitions here
#   - keep backward-compatible aliases for legacy scripts
#   - allow wrapper helpers in shared/ to read from this file
#
# Usage:
#   source("00_unified_style_config.R")
################################################################################

source(file.path(SCRIPT_DIR, "font_setup.R"))

# ==============================================================================
# Typography
# ==============================================================================

FONT_BASE       <- 9    # Base text size
FONT_AXIS_TITLE <- 9    # Axis titles
FONT_AXIS_TEXT  <- 8    # Axis tick labels
FONT_LEGEND_TITLE <- 8  # Legend title
FONT_LEGEND_TEXT  <- 8  # Legend text
FONT_ANNOTATION <- 7    # Annotations

# Font family
FONT_FAMILY <- "Arimo"
if (!FONT_FAMILY %in% systemfonts::system_fonts()$family) FONT_FAMILY <- "Arial"
# Base pdf() may be unable to measure system TrueType fonts in a headless session.
mac_quartz <- identical(Sys.info()[["sysname"]], "Darwin") && capabilities("aqua")
panel_pdf <- if (mac_quartz) {
  function(filename, width, height, bg, ...) {
    # Match the integral PDF point boxes of the original Cairo panel forms.
    grDevices::quartz(type = "pdf", file = filename, width = floor(width*72)/72, height = floor(height*72)/72,
                      family = FONT_FAMILY, bg = bg)
  }
} else grDevices::cairo_pdf
options(device=function(...) {
  panel_pdf(tempfile(fileext = ".pdf"), 7, 7, "white")
})

# ==============================================================================
# Line Widths
# ==============================================================================

LINE_AXIS       <- 0.5  # Axis lines
LINE_TICK       <- 0.5  # Tick marks
LINE_GRID       <- 0.3  # Grid lines (if used)
LINE_BORDER     <- 0.5  # Plot borders
LINE_GEOM       <- 0.5  # Geometric elements (bars, boxes, etc.)
LINE_HEATMAP    <- 0.2  # Heatmap tile borders

# ==============================================================================
# Figure Dimensions
# ==============================================================================

FIG_WIDTH_STANDARD  <- 7.2  # Nature double-column width (183mm)
FIG_HEIGHT_STANDARD <- 6.0  # Standard height
FIG_HEIGHT_TALL     <- 8.0  # For complex figures (like Fig2a)
FIG_SQUARE_COMPACT  <- 4.4  # Compact square panel for A4 composition

FIG_DPI <- 450  # High resolution for publication
FIG_EXPORT_PHYSICAL_SCALE <- 0.85  # Shrink saved physical size to preserve readable text after page layout scaling

# ==============================================================================
# Shared Color Palettes
# ==============================================================================

# Canonical dataset palette.
# Use this for dataset-centric panels, dataset strips, and lightweight
# annotations. Do not use it as a heatmap cell fill.
PALETTE_DATASET <- c(
  "AlphaSeq"   = "#DAE8FC",
  "BindingGYM" = "#AFDDE9",
  "AbCoV"      = "#B0E9AF",
  "ABBind"     = "#C0B4E2",
  "SKEMPI"     = "#C6D48E",
  "HER2"       = "#B8CBE0",
  "AbDesign"   = "#E2B4AB",
  "PPB"        = "#A8CEC7",
  "SabDab"     = "#FBCBAD",
  "SAbDab"     = "#FBCBAD",
  "AB-Bind"    = "#C0B4E2",
  "AbELA"      = "#F3D7EE",
  "AbELA-Full" = "#F3D7EE",
  "AbELA-Q"    = "#F3D7EE",
  "AbELA-NS"   = "#D7DADF",
  "Lab2025"    = "#F3D7EE"
)

DATASET_DISPLAY_LABELS <- c(
  "Lab2025" = "AbELA-Q",
  "ABBind"  = "AB-Bind",
  "SabDab"  = "SAbDab"
)

# Canonical model-family palette.
# This is the single semantic palette for model categories across the MLP
# figure set.
#
# Category definitions (architecture-first):
#   Baseline          — non-neural feature encodings (AAindex, One-hot, BindingSite-Pred)
#   Antibody-Specific — antibody-domain pretraining
#                       (AbLang2, AntiBERTy, IgBERT, IgBERT Unpaired, IgT5, IgT5 Unpaired, MAGE)
#   Structure-Aware   — explicit structural token encoding (SaProt, ProSST)
#   Masked LM         — bidirectional masked language models (ESM, ProtBERT, Ankh, etc.)
#   T5-Based          — encoder-decoder T5 backbone (ProtT5-XL)
#   Autoregressive    — causal / generative language models (ProGen2, ProGen3, ProtGPT2, ProteinGLM CLM)
#   Other             — task-specific methods not fitting above
PALETTE_MODEL_TYPE <- c(
  "Baseline"          = "#A6A6A6",
  "Antibody-Specific" = "#5FAE95",
  "Structure-Aware"   = "#D58A72",
  "Masked LM"         = "#8E87C6",
  "T5-Based"          = "#D97CB0",
  "Autoregressive"    = "#9DBA63",
  "Other"             = "#7A7A7A"
)

# Neutral support colors for annotation text, guide lines, and low-emphasis
# decorative elements.
PALETTE_NEUTRAL <- c(
  text_dark   = "#3F4650",
  text_mid    = "#6B7280",
  line_dark   = "#5F6F89",
  line_mid    = "#B5B5B5",
  line_light  = "#C8C8C8",
  grid_light  = "#E5EAF1",
  bg_light    = "#F6F8FB",
  white       = "#FFFFFF"
)

# Diverging heatmap palette for signed quantities such as Z-score and
# correlation-like values centred on zero.
PALETTE_HEAT_DIVERGING_MAIN <- c(
  "#5F84B8", "#AFC4DE", "#DDE7EE", "#F4F5F3", "#EED9CD", "#E0AA90", "#CC7B61"
)
PALETTE_HEAT_DIVERGING_VALUES <- c(-1.5, -0.75, -0.25, 0, 0.25, 0.75, 1.5)
PALETTE_HEAT_DIVERGING_BREAKS <- c(-1.5, -0.75, 0, 0.75, 1.5)
PALETTE_HEAT_DIVERGING_LIMITS <- c(-1.5, 1.5)

# Sequential blue palette for positive-only magnitude panels.
# The midpoint colour intentionally includes #9FC7E2, which is the requested
# anchor for the light-blue to deep-blue progression.
PALETTE_HEAT_SEQ_BLUE <- c(
  "#F7FBFF", "#DCEAF6", "#BFD8EC", "#9FC7E2", "#78AFD0", "#4F8EBA", "#2F6F9E"
)

# Focused sequential blue palette for compact positive-only performance heatmaps
# that emphasise differences in the 0.2–0.65 range.
PALETTE_HEAT_SEQ_BLUE_FOCUS <- c(
  low      = "#F7FBFF",
  low_mid  = "#EEF5FE",
  mid_low  = "#E4EEFD",
  mid      = "#DAE8FC",
  mid_high = "#C6D8EF",
  high     = "#A9C1DD",
  top      = "#7C98BB"
)
PALETTE_HEAT_SEQ_BLUE_FOCUS_BREAKS <- c(-0.2, -0.1, 0.0, 0.2, 0.4, 0.55, 0.65)
PALETTE_HEAT_SEQ_BLUE_FOCUS_GUIDE <- c(-0.2, 0.0, 0.2, 0.4, 0.6)
PALETTE_HEAT_SEQ_BLUE_FOCUS_LABELS <- c("-0.20", "0.00", "0.20", "0.40", "0.60")

# Correlation heatmap palette for signed rank-correlation matrices.
PALETTE_CORR_DIVERGING <- c(
  "#4575B4", "#91BFDB", "#E0F3F8", "#FFFFFF", "#FEE090", "#FC8D59", "#D73027"
)

# Short diverging palette for compact summary bars derived from signed
# correlation-type statistics.
PALETTE_CORR_SUMMARY <- c(
  "#4575B4", "#91BFDB", "#FEE090", "#FC8D59"
)

# Sequential blue palette for positive-only family-level robustness summaries.
PALETTE_SHIFT_MAGNITUDE <- PALETTE_HEAT_SEQ_BLUE

# Sequential blue palette for P2_within style absolute-value agreement panels.
PALETTE_P2WITHIN <- PALETTE_HEAT_SEQ_BLUE

# Training-mode comparison palette.
PALETTE_MODE_COMPARISON <- c(
  "Full Sequence"  = "#496A89",
  "Local Mutation" = "#C46A45"
)

# Scoring-strategy comparison palette.
PALETTE_STRATEGY_COMPARISON <- c(
  "WT-Marginals"     = "#C97B2C",
  "Masked-Marginals" = "#6D6AA8"
)

# Alert / threshold colours for rare emphasis elements.
PALETTE_ALERT <- c(
  threshold_red = "#E41A1C",
  pareto_line   = "#8B0000"
)

# Backward-compatible aliases used by existing scripts.
DATASET_COLORS <- PALETTE_DATASET
CATEGORY_COLORS_SOFT_A <- PALETTE_MODEL_TYPE
CATEGORY_COLORS <- PALETTE_MODEL_TYPE
HEATMAP_COLORS_MAIN_A <- PALETTE_HEAT_DIVERGING_MAIN
HEATMAP_COLORS_MAIN_B <- c("#6C8FBF", "#C8D7E8", "#F6F5F2", "#E4C4B4", "#C9866A")
HEATMAP_COLORS <- PALETTE_HEAT_DIVERGING_MAIN
HEATMAP_VALUES <- PALETTE_HEAT_DIVERGING_VALUES
HEATMAP_GUIDE_BREAKS <- PALETTE_HEAT_DIVERGING_BREAKS
HEATMAP_LIMITS <- PALETTE_HEAT_DIVERGING_LIMITS
HEATMAP_LABEL_WHITE_THRESHOLD <- 0.75

# Convenience accessors for wrapper scripts.
get_dataset_colors_unified <- function(datasets = NULL, include_alias = FALSE) {
  colors <- PALETTE_DATASET

  if (isTRUE(include_alias)) {
    colors <- c(colors,
                "AB-Bind" = unname(colors["ABBind"]),
                "SAbDab" = unname(colors["SabDab"]))
  }

  if (is.null(datasets)) {
    return(colors)
  }

  missing <- setdiff(datasets, names(colors))
  if (length(missing) > 0) {
    warning(sprintf(
      "Missing unified dataset colors for: %s",
      paste(missing, collapse = ", ")
    ))
  }

  colors[datasets]
}

display_dataset_name_unified <- function(x) {
  x_chr <- as.character(x)
  out <- dplyr::recode(x_chr, !!!as.list(DATASET_DISPLAY_LABELS), .default = x_chr)

  if (is.factor(x)) {
    return(factor(out, levels = unique(out)))
  }

  out
}

display_setting_name_unified <- function(x) {
  display_dataset_name_unified(x)
}

get_type_colors_unified <- function() {
  PALETTE_MODEL_TYPE
}

# ==============================================================================
# Margins
# ==============================================================================

MARGIN_STANDARD <- ggplot2::margin(2, 2, 2, 2)  # Compact margins (top, right, bottom, left)

# ==============================================================================
# Theme Function (Unified for all figures)
# ==============================================================================

theme_unified <- function(base_size = FONT_BASE, base_family = FONT_FAMILY) {
  theme_classic(base_size = base_size, base_family = base_family) +
    theme(
      # Remove titles (add in figure legends instead)
      plot.title = element_blank(),
      plot.subtitle = element_blank(),

      # Axes
      axis.title = element_text(size = FONT_AXIS_TITLE, face = "plain", color = "black", family = base_family),
      axis.text = element_text(size = FONT_AXIS_TEXT, color = "black", family = base_family),
      axis.line = element_line(linewidth = LINE_AXIS, color = "black"),
      axis.ticks = element_line(linewidth = LINE_TICK, color = "black"),

      # Remove grid
      panel.grid.major = element_blank(),
      panel.grid.minor = element_blank(),
      panel.background = element_blank(),

      # Legend
      legend.position = "right",
      legend.title = element_text(size = FONT_LEGEND_TITLE, face = "plain", family = base_family),
      legend.text = element_text(size = FONT_LEGEND_TEXT, family = base_family),
      legend.key.height = grid::unit(0.7, "lines"),
      legend.background = element_blank(),
      legend.key = element_blank(),

      # Margins
      plot.margin = MARGIN_STANDARD
    )
}

# ==============================================================================
# Heatmap Theme (Specialized for heatmaps)
# ==============================================================================

theme_heatmap <- function() {
  theme_unified() +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1),
      axis.text.y = element_text(size = FONT_AXIS_TEXT),
      panel.border = element_blank()
    )
}

# ==============================================================================
# Utility Functions
# ==============================================================================

format_p_value_unified <- function(p, plotmath = FALSE, digits = 2) {
  if (is.na(p)) {
    return(if (plotmath) "'NA'" else "NA")
  }

  if (p <= 0) {
    return(if (plotmath) "'< 1e-300'" else "< 1e-300")
  }

  if (p < 1e-3) {
    exponent <- floor(log10(p))
    mantissa <- p / (10 ^ exponent)
    mantissa_str <- formatC(mantissa, format = "fg", digits = digits)

    if (plotmath) {
      return(sprintf("%s %%*%% 10^%d", mantissa_str, exponent))
    }

    return(sprintf("%s x 10^%d", mantissa_str, exponent))
  }

  sprintf("%.3f", p)
}

make_paired_stat_label_unified <- function(rho, p, rho_digits = 2) {
  rho_fmt <- sprintf(paste0("%.", rho_digits, "f"), rho)
  p_fmt <- format_p_value_unified(p, plotmath = FALSE)
  paste0("Spearman \u03c1 = ", rho_fmt, "\nPaired Wilcoxon P = ", p_fmt)
}

build_paired_scatter_unified <- function(data,
                                         x_col,
                                         y_col,
                                         x_label,
                                         y_label,
                                         label_data = NULL,
                                         stat_label = NULL,
                                         stat_x = NULL,
                                         stat_y = NULL,
                                         stat_x_frac = 0.03,
                                         stat_y_frac = 0.04,
                                         stat_hjust = 0,
                                         stat_vjust = 1,
                                         fill_col = "Type",
                                         highlight_flag_col = "IsHighlight",
                                         label_col = "ShortLabel",
                                         show_type_legend = FALSE,
                                         type_legend_position = c(0.04, 0.96),
                                         type_legend_justification = c(0, 1),
                                         type_legend_ncol = 1,
                                         type_legend_text_size = FONT_LEGEND_TEXT - 0.5,
                                         type_colors = CATEGORY_COLORS,
                                         base_family = FONT_FAMILY,
                                         base_size = FONT_BASE,
                                         axis_text_size = FONT_AXIS_TEXT,
                                         axis_title_size = FONT_AXIS_TITLE,
                                         axis_breaks_n = 5,
                                         axis_pad_frac = 0.04,
                                         color_all_points = TRUE,
                                         background_point_color = "grey55",
                                         background_point_size = 1.7,
                                         background_point_alpha = 0.55,
                                         background_point_stroke = 0.16,
                                         background_point_outline_color = "white",
                                         diag_line_color = "grey70",
                                         diag_line_width = 0.3,
                                         highlight_size = 3.8,
                                         highlight_stroke = 0.42,
                                         highlight_outline_color = "grey15",
                                         highlight_alpha = 1,
                                         label_size = 2.15,
                                         label_color = "grey20",
                                         label_segment_color = "grey72",
                                         label_segment_size = 0.18,
                                         manual_label_x_col = "label_x",
                                         manual_label_y_col = "label_y",
                                         manual_label_hjust_col = "label_hjust",
                                         manual_label_vjust_col = "label_vjust",
                                         manual_label_segment_col = "draw_segment",
                                         plot_margin = ggplot2::margin(2, 2, 1, 1)) {
  if (is.null(label_data)) {
    label_data <- data[data[[highlight_flag_col]] %in% TRUE, , drop = FALSE]
  }

  x_vals <- data[[x_col]]
  y_vals <- data[[y_col]]

  axis_min <- min(c(x_vals, y_vals), na.rm = TRUE)
  axis_max <- max(c(x_vals, y_vals), na.rm = TRUE)
  axis_span <- max(axis_max - axis_min, 1e-6)
  axis_pad <- axis_pad_frac * axis_span
  axis_limits <- c(axis_min - axis_pad, axis_max + axis_pad)

  if (is.null(stat_x)) {
    stat_x <- axis_limits[1] + stat_x_frac * diff(axis_limits)
  }
  if (is.null(stat_y)) {
    stat_y <- axis_limits[2] - stat_y_frac * diff(axis_limits)
  }

  if (!manual_label_x_col %in% names(label_data)) label_data[[manual_label_x_col]] <- NA_real_
  if (!manual_label_y_col %in% names(label_data)) label_data[[manual_label_y_col]] <- NA_real_
  if (!manual_label_hjust_col %in% names(label_data)) label_data[[manual_label_hjust_col]] <- NA_real_
  if (!manual_label_vjust_col %in% names(label_data)) label_data[[manual_label_vjust_col]] <- NA_real_
  if (!manual_label_segment_col %in% names(label_data)) label_data[[manual_label_segment_col]] <- NA

  label_data$x_value <- label_data[[x_col]]
  label_data$y_value <- label_data[[y_col]]
  label_data$has_manual_label <- !is.na(label_data[[manual_label_x_col]]) & !is.na(label_data[[manual_label_y_col]])
  label_data$label_x_plot <- ifelse(label_data$has_manual_label, label_data[[manual_label_x_col]], label_data$x_value)
  label_data$label_y_plot <- ifelse(label_data$has_manual_label, label_data[[manual_label_y_col]], label_data$y_value)
  label_data$nudge_x_plot <- label_data$label_x_plot - label_data$x_value
  label_data$nudge_y_plot <- label_data$label_y_plot - label_data$y_value
  highlight_data <- data[data[[highlight_flag_col]] %in% TRUE, , drop = FALSE]
  if (isTRUE(show_type_legend) && nrow(highlight_data) > 0) {
    present_types <- unique(as.character(data[[fill_col]]))
    present_types <- present_types[!is.na(present_types) & present_types %in% names(type_colors)]
    present_types <- names(type_colors)[names(type_colors) %in% present_types]
  } else {
    present_types <- character(0)
  }

  p <- ggplot(data, aes(x = .data[[x_col]], y = .data[[y_col]])) +
    geom_abline(
      slope = 1,
      intercept = 0,
      linetype = "dashed",
      linewidth = diag_line_width,
      color = diag_line_color
    ) +
    {
      if (isTRUE(color_all_points)) {
        geom_point(
          aes(fill = .data[[fill_col]]),
          shape = 21,
          size = background_point_size,
          stroke = background_point_stroke,
          color = background_point_outline_color,
          alpha = background_point_alpha
        )
      } else {
        geom_point(
          color = background_point_color,
          size = background_point_size,
          alpha = background_point_alpha
        )
      }
    }

  p <- p +
    geom_point(
      data = highlight_data,
      aes(fill = .data[[fill_col]]),
      shape = 21,
      size = highlight_size,
      stroke = highlight_stroke,
      color = highlight_outline_color,
      alpha = highlight_alpha
    ) +
    scale_fill_manual(
      values = type_colors,
      breaks = present_types,
      guide = if (length(present_types) > 0) {
        guide_legend(
          title = NULL,
          ncol = type_legend_ncol,
          byrow = TRUE,
          override.aes = list(
            shape = rep(21, length(present_types)),
            color = rep("white", length(present_types)),
            alpha = rep(1, length(present_types)),
            size = rep(highlight_size * 0.85, length(present_types)),
            stroke = rep(highlight_stroke, length(present_types))
          )
        )
      } else {
        "none"
      }
    )

  if (nrow(label_data) > 0) {
    p <- p +
      ggrepel::geom_text_repel(
        data = label_data,
        aes(label = .data[[label_col]]),
        nudge_x = label_data$nudge_x_plot,
        nudge_y = label_data$nudge_y_plot,
        size = label_size,
        family = base_family,
        fontface = "plain",
        color = label_color,
        box.padding = 0.42,
        point.padding = 0.28,
        segment.color = label_segment_color,
        segment.size = label_segment_size,
        max.overlaps = Inf,
        force = 1.2,
        min.segment.length = 0,
        seed = 314,
        show.legend = FALSE
      )
  }

  if (!is.null(stat_label) && nzchar(stat_label)) {
    p <- p +
      geom_label(
        data = tibble(
          x = stat_x,
          y = stat_y,
          label = stat_label
        ),
        aes(x = x, y = y, label = label),
        inherit.aes = FALSE,
        hjust = stat_hjust,
        vjust = stat_vjust,
        size = 2.25,
        family = base_family,
        color = "grey20",
        fill = scales::alpha("white", 0.88),
        linewidth = 0,
        label.padding = grid::unit(0.12, "lines"),
        label.r = grid::unit(0.08, "lines")
      )
  }

  p +
    labs(x = x_label, y = y_label) +
    scale_x_continuous(
      breaks = scales::breaks_extended(n = axis_breaks_n),
      expand = expansion(mult = 0)
    ) +
    scale_y_continuous(
      breaks = scales::breaks_extended(n = axis_breaks_n),
      expand = expansion(mult = 0)
    ) +
    coord_equal(
      xlim = axis_limits,
      ylim = axis_limits,
      clip = "off"
    ) +
    theme_unified(base_size = base_size, base_family = base_family) +
    theme(
      axis.text.x = element_text(size = axis_text_size, color = "black", family = base_family),
      axis.text.y = element_text(size = axis_text_size, color = "black", family = base_family),
      axis.title.x = element_text(size = axis_title_size, color = "black", family = base_family),
      axis.title.y = element_text(size = axis_title_size, color = "black", family = base_family),
      legend.position = if (isTRUE(show_type_legend) && length(present_types) > 0) type_legend_position else "none",
      legend.justification = if (isTRUE(show_type_legend) && length(present_types) > 0) type_legend_justification else c(0.5, 0.5),
      legend.direction = "vertical",
      legend.text = element_text(size = type_legend_text_size, color = "grey20", family = base_family),
      legend.background = if (isTRUE(show_type_legend) && length(present_types) > 0) {
        element_rect(fill = scales::alpha("white", 0.88), color = NA)
      } else {
        element_blank()
      },
      legend.key = element_blank(),
      legend.key.width = grid::unit(0.22, "cm"),
      legend.key.height = grid::unit(0.18, "cm"),
      legend.spacing.y = grid::unit(0.7, "pt"),
      legend.margin = ggplot2::margin(2, 2, 2, 2),
      legend.box.margin = ggplot2::margin(0, 0, 0, 0),
      plot.margin = plot_margin
    )
}

# Save both PNG and PDF with consistent settings
fix_pdf_fonts <- function(pdf_path) {
  if (!nzchar(Sys.which("gs"))) return(invisible(FALSE))
  tmp <- paste0(pdf_path, "._tmp_.pdf")
  ret <- system2("gs", args = c(
    "-dBATCH", "-dNOPAUSE", "-q", "-sDEVICE=pdfwrite",
    "-dEmbedAllFonts=true", "-dSubsetFonts=false",
    shQuote(paste0("-sOutputFile=", tmp)), shQuote(pdf_path)
  ), stdout = FALSE, stderr = FALSE)
  if (ret == 0 && file.exists(tmp)) {
    file.rename(tmp, pdf_path)
  } else {
    if (file.exists(tmp)) file.remove(tmp)
    warning(sprintf("gs font-fix failed for: %s", basename(pdf_path)))
  }
}

save_figure_unified <- function(plot_obj, filename_stub, output_dir,
                               width = FIG_WIDTH_STANDARD,
                               height = FIG_HEIGHT_STANDARD,
                               dpi = FIG_DPI) {
  export_dims <- c(width = width, height = height) * FIG_EXPORT_PHYSICAL_SCALE
  png_file <- file.path(output_dir, paste0(filename_stub, ".png"))
  pdf_file <- file.path(output_dir, paste0(filename_stub, ".pdf"))

  suppressMessages({
    png_device <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png"
    ggsave(
      png_file,
      plot_obj,
      width = export_dims[["width"]],
      height = export_dims[["height"]],
      dpi = dpi,
      bg = "white",
      device = png_device
    )
    ggsave(
      pdf_file,
      plot_obj,
      width = export_dims[["width"]],
      height = export_dims[["height"]],
      device = panel_pdf,
      bg = "white"
    )
  })
  fix_pdf_fonts(pdf_file)

  cat(sprintf(
    "  Saved: %s (%.2f × %.2f in; layout %.2f × %.2f in, scale %.2f, %d DPI)\n",
    basename(png_file),
    export_dims[["width"]],
    export_dims[["height"]],
    width,
    height,
    FIG_EXPORT_PHYSICAL_SCALE,
    dpi
  ))
  cat(sprintf("  Saved: %s\n", basename(pdf_file)))

  invisible(list(png = png_file, pdf = pdf_file))
}

# ==============================================================================
# Validation
# ==============================================================================

cat("Unified style configuration loaded\n")
cat(sprintf("  - Font family: %s\n", FONT_FAMILY))
cat(sprintf("  - Base font size: %d pt\n", FONT_BASE))
cat(sprintf("  - Axis line width: %.1f pt\n", LINE_AXIS))
cat(sprintf("  - Figure dimensions: %.1f × %.1f in\n", FIG_WIDTH_STANDARD, FIG_HEIGHT_STANDARD))
cat(sprintf("  - Compact square size: %.1f × %.1f in\n", FIG_SQUARE_COMPACT, FIG_SQUARE_COMPACT))
cat(sprintf("  - Export physical scale: %.2f\n", FIG_EXPORT_PHYSICAL_SCALE))
cat(sprintf("  - DPI: %d\n", FIG_DPI))
cat(sprintf("  - Datasets configured: %d\n", length(DATASET_COLORS)))
