# Style declarations used by the two archived panels.
FONT_BASE       <- 9    # Base text size
FONT_AXIS_TITLE <- 9    # Axis titles
FONT_AXIS_TEXT  <- 8    # Axis tick labels
FONT_LEGEND_TITLE <- 8  # Legend title
FONT_LEGEND_TEXT  <- 8  # Legend text
FONT_ANNOTATION <- 7    # Annotations

# Font family
FONT_FAMILY <- "Arimo"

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

PALETTE_MODEL_TYPE <- c(
  "Baseline"          = "#A6A6A6",
  "Antibody-Specific" = "#5FAE95",
  "Structure-Aware"   = "#D58A72",
  "Masked LM"         = "#8E87C6",
  "T5-Based"          = "#D97CB0",
  "Autoregressive"    = "#9DBA63",
  "Other"             = "#7A7A7A"
)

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

MARGIN_STANDARD <- ggplot2::margin(2, 2, 2, 2)  # Compact margins (top, right, bottom, left)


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

fix_pdf_fonts <- function(pdf_path) {
  tmp <- paste0(pdf_path, "._tmp_.pdf")
  ret <- system2("gs", args = c(
    "-dBATCH", "-dNOPAUSE", "-q", "-sDEVICE=pdfwrite",
    "-dEmbedAllFonts=true", "-dSubsetFonts=false",
    paste0("-sOutputFile=", tmp), pdf_path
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
      device = cairo_pdf,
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
