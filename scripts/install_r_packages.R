# Installs BiocManager and limma into the project-local library r_library/.
self <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
lib <- file.path(dirname(dirname(normalizePath(self))), "r_library")
dir.create(lib, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager", lib = lib)
BiocManager::install("limma", lib = lib, ask = FALSE, update = FALSE)
cat("limma", as.character(packageVersion("limma")), "\n")
