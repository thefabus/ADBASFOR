# The original MCMC calibration of BASFOR (basfor/BC), for benchmarking against examples/benchmark_optimise.py.
# Runs the unmodified BC scripts for 10,000 iterations, only the chain length is replaced.
# calc_sum_logL is wrapped to timestamp every model run; afterwards the best log posterior of the accepted
# states is rebuilt per iteration and written to results/mcmc_seed<SEED>.csv (columns: seconds, best).
# Usage, from the repo root: SEED=1 Rscript examples/benchmark_mcmc.R
root <- getwd()
setwd(file.path(root, "basfor"))

source(file.path(root, "native/dll_redirect.R"))

pdf(NULL)  # the scripts open plots
seed <- Sys.getenv("SEED", "1")
set.seed(as.integer(seed))

init <- readLines("BC/BC_BASFOR_MCMC_init_CONIFEROUS-1.R")
eval(parse(text = sub("as.integer\\(100\\)", "as.integer(10000)", init)))
first <- logPrior0 + logL0
cat(sprintf("start (prior mode): log posterior %.3f\n", first))

# Record the time and value of every likelihood evaluation (one per iteration, from iteration 2 on).
inner_calc_sum_logL <- calc_sum_logL
stamps <- numeric(nChain - 1)
logLs <- numeric(nChain - 1)
calls <- 0
calc_sum_logL <- function(list_output) {
  value <- inner_calc_sum_logL(list_output)
  calls <<- calls + 1
  stamps[calls] <<- proc.time()[["elapsed"]]
  logLs[calls] <<- value
  value
}

start <- proc.time()[["elapsed"]]
eval(parse(text = readLines("BC/BC_BASFOR_MCMC.R")))
total <- proc.time()[["elapsed"]] - start
cat(sprintf("seed %s: MCMC %d runs, best log posterior %.3f, %.0f s\n", seed, nChain, logMAP, total))

# The chain moves only when a candidate is accepted; then its row of pChain is the candidate whose
# likelihood was recorded in that iteration.
log_prior <- function(row) {
  scaled <- (row - scparmin_BC[1:np_BC]) / (scparmax_BC[1:np_BC] - scparmin_BC[1:np_BC])
  sum(dbeta(scaled, aa, bb, log = TRUE))
}
best <- numeric(nChain - 1)
top <- first
for (k in 1:(nChain - 1)) {
  accepted <- any(pChain[k + 1, ] != pChain[k, ])
  if (accepted) top <- max(top, log_prior(pChain[k + 1, ]) + logLs[k])
  best[k] <- top
}
dir.create(file.path(root, "results"), showWarnings = FALSE)
write.csv(data.frame(seconds = c(0, stamps - start), best = c(first, best)),
          file.path(root, "results", sprintf("mcmc_seed%s.csv", seed)), row.names = FALSE)
stopifnot(abs(top - logMAP) < 1e-6)  # the rebuilt trace ends at the script's own best
