# Shared configuration for all four Figure S1 rendering scripts.
file_opt <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(file_opt) != 1L) stop("Use Rscript to run a Figure S1 entry point.")
SCRIPT_DIR <- dirname(normalizePath(sub("^--file=", "", file_opt), mustWork = TRUE))
FIGURE_DIR <- dirname(SCRIPT_DIR)
DATA_DIR <- file.path(FIGURE_DIR, "data")
args <- commandArgs(TRUE)
if (length(args) > 1L) stop("Usage: Rscript code/SCRIPT.R [OUTPUT_DIRECTORY]")
OUTPUT_DIR <- if (length(args)) args[[1L]] else file.path(FIGURE_DIR, "rebuilt")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
OUTPUT_DIR <- normalizePath(OUTPUT_DIR, mustWork = TRUE)
if (OUTPUT_DIR %in% normalizePath(c(DATA_DIR, SCRIPT_DIR, FIGURE_DIR), mustWork = TRUE)) {
  stop("Choose a separate output directory.")
}
source(file.path(SCRIPT_DIR, "00_unified_style_config.R"))
