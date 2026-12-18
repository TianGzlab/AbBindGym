#!/usr/bin/env Rscript
# -*- coding: utf-8 -*-
################################################################################
# Shared font registration helper
#
# Purpose:
#   Make Arimo the canonical sans-serif family for all figure scripts, while
#   still keeping the legacy "Arial" alias available for older code paths.
################################################################################

register_arimo_font <- function(alias = "Arimo") {
  arimo_files <- c(
    plain = "/usr/share/fonts/truetype/croscore/Arimo-Regular.ttf",
    bold = "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
    italic = "/usr/share/fonts/truetype/croscore/Arimo-Italic.ttf",
    bolditalic = "/usr/share/fonts/truetype/croscore/Arimo-BoldItalic.ttf"
  )

  if (!requireNamespace("systemfonts", quietly = TRUE) || !all(file.exists(arimo_files))) {
    return(invisible(FALSE))
  }

  tryCatch(
    systemfonts::register_font(
      name = alias,
      plain = arimo_files[["plain"]],
      bold = arimo_files[["bold"]],
      italic = arimo_files[["italic"]],
      bolditalic = arimo_files[["bolditalic"]]
    ),
    error = function(e) NULL
  )

  invisible(TRUE)
}

register_arimo_compat_fonts <- function() {
  register_arimo_font("Arimo")
  register_arimo_font("Arial")
  invisible(TRUE)
}

register_arimo_compat_fonts()
