# Runs the original R example on Linux and writes its output to output_R.csv in the repo root.
# Usage, from the repo root: Rscript native/run_reference.R
root <- getwd()
setwd(file.path(root, "basfor"))

# The original scripts load 'BASFOR_conif.DLL'. Redirect to the .so so they stay unmodified.
as_so      <- function(dll) sub("\\.DLL$", ".so", dll)
dyn.load   <- function(x, ...) base::dyn.load(file.path(getwd(), as_so(x)), ...)
dyn.unload <- function(x) base::dyn.unload(file.path(getwd(), as_so(x)))

source("run_BASFOR_CONIFEROUS-1.R")

write.table(output, file.path(root, "output_R.csv"), sep = ",",
            row.names = FALSE, col.names = FALSE, quote = FALSE)
