# The original scripts load 'BASFOR_conif.DLL' or 'BASFOR_decid.DLL'. Redirect them to the
# libraries from native/build_reference.sh, so that the scripts stay unmodified.
# Source this from the basfor directory, before the original scripts.
LIBRARIES  <- c(BASFOR_conif.DLL = "BASFOR_coniferous.so", BASFOR_decid.DLL = "BASFOR_deciduous.so")
dyn.load   <- function(x, ...) base::dyn.load(file.path(getwd(), LIBRARIES[[x]]), ...)
dyn.unload <- function(x) base::dyn.unload(file.path(getwd(), LIBRARIES[[x]]))
