# Let the plotting device use its installed fonts. Where Arimo is installed,
# retain the submitted plot scripts' Arimo registration under both family names.
register_arimo_compat_fonts <- function() {
  registry <- systemfonts::system_fonts()
  available <- subset(registry, family == "Arimo" & index == 0)
  faces <- match(c("regular", "bold", "italic", "bold italic"), tolower(available$style))
  if (anyNA(faces)) return(invisible(FALSE))
  files <- available$path[faces]
  for (name in c("Arimo", "Arial")) {
    systemfonts::register_font(name = name, plain = files[1], bold = files[2],
                               italic = files[3], bolditalic = files[4])
  }
  invisible(TRUE)
}
register_arimo_compat_fonts()
