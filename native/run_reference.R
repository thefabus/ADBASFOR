# Runs the original R setup of one example site on Linux and writes its output as CSV.
# Usage, from the repo root: Rscript native/run_reference.R <site> <output.csv>
# <site> is one of CONIFEROUS-1, CONIFEROUS-2, DECIDUOUS-1, DECIDUOUS-2.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
site <- args[[1]]
output_file <- normalizePath(args[[2]], mustWork = FALSE)

root <- getwd()
setwd(file.path(root, "basfor"))
source(file.path(root, "native/dll_redirect.R"))

source(sprintf("initialisation/initialise_BASFOR_%s.R", site))
output <- run_model()

write.table(output, output_file, sep = ",", row.names = FALSE, col.names = FALSE, quote = FALSE)
