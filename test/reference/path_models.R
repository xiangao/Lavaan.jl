# Reference fits for observed-variable path models (Lavaan.jl test/path_models.jl).
suppressPackageStartupMessages(library(lavaan))
set.seed(1234)
n <- 2000
x1 <- rnorm(n); x2 <- 0.4 * x1 + rnorm(n)
y1 <- 0.5 * x1 + 0.3 * x2 + rnorm(n)
y2 <- 0.6 * y1 + 0.2 * x1 + 0.1 * x2 + rnorm(n) + 1
d <- data.frame(x1, x2, y1, y2)
write.csv(d, "path_data.csv", row.names = FALSE)
hs <- HolzingerSwineford1939
models <- list(
  mediation = list(m = "y2 ~ a*x1 + b*y1\n y1 ~ c*x1\n bc := b*c\n total := a + b*c", data = d, ms = FALSE),
  overid    = list(m = "y1 ~ x1 + x2\n y2 ~ y1 + x1", data = d, ms = FALSE),
  overid_ms = list(m = "y1 ~ x1 + x2\n y2 ~ y1 + x1", data = d, ms = TRUE),
  latent_ov = list(m = "visual =~ x1 + x2 + x3\n textual =~ x4 + x5 + x6\n x7 ~ visual + textual\n x9 ~ x7", data = hs, ms = FALSE)
)
out <- list(); fits <- list()
for (nm in names(models)) {
  mm <- models[[nm]]
  f <- sem(mm$m, data = mm$data, meanstructure = mm$ms)
  pe <- parameterEstimates(f)
  pe$model <- nm
  out[[nm]] <- pe[, c("model", "lhs", "op", "rhs", "est", "se")]
  fm <- fitMeasures(f, c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))
  cat(sprintf("%-10s chisq %.4f df %d cfi %.4f tli %.4f rmsea %.4f srmr %.4f\n", nm,
              fm["chisq"], as.integer(fm["df"]), fm["cfi"], fm["tli"], fm["rmsea"], fm["srmr"]))
  fits[[nm]] <- data.frame(model = nm, chisq = fm[["chisq"]], df = fm[["df"]], cfi = fm[["cfi"]], tli = fm[["tli"]], rmsea = fm[["rmsea"]], srmr = fm[["srmr"]])
}
write.csv(do.call(rbind, out), "path_estimates.csv", row.names = FALSE)
write.csv(do.call(rbind, fits), "path_fits.csv", row.names = FALSE)
