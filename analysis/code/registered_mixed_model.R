# The registered primary analysis of H2: a mixed-effects logistic regression on whether each verdict
# matched the reference standard, with a fixed effect for commercial models, crossed random intercepts
# for claim and model, and inverse-probability weights.
#
#   Rscript analysis/code/registered_mixed_model.R
#
# Run registered_analyses.py first. The model is fitted with the exact weights, as registered, and
# with weights scaled to a mean of 1, because lme4 reads a weight as a number of observations and the
# exact weights would overstate the sample size.
library(lme4)

d <- read.csv("analysis/build/registered_h2.csv")
scaled <- d$weight / mean(d$weight)

report <- function(label, weights) {
  d$w <- weights
  # Weights that are not whole numbers give a warning that does not affect the fit.
  fit <- suppressWarnings(glmer(correct ~ commercial + (1 | claim) + (1 | model), data = d,
                                family = binomial, weights = w,
                                control = glmerControl(optimizer = "bobyqa")))
  estimate <- summary(fit)$coefficients["commercial", ]
  interval <- function(level) estimate[1] + c(-1, 1) * qnorm(1 - (1 - level) / 2) * estimate[2]
  # Marginal difference in accuracy, averaging over both random effects.
  variance <- sum(unlist(VarCorr(fit)))
  accuracy <- function(eta) integrate(function(u) plogis(eta + u) * dnorm(u, 0, sqrt(variance)),
                                      -Inf, Inf)$value
  b <- fixef(fit)
  cat(sprintf(paste0("%s: log-odds %.3f (SE %.3f), 95%% CI %.3f to %.3f, 98.3%% CI %.3f to %.3f, ",
                     "P %.4f, odds ratio %.2f, marginal accuracy difference %.3f, ",
                     "convergence messages: %d, singular: %s\n"),
              label, estimate[1], estimate[2], interval(0.95)[1], interval(0.95)[2],
              interval(1 - 0.05 / 3)[1], interval(1 - 0.05 / 3)[2], estimate[4], exp(estimate[1]),
              accuracy(b[1] + b[2]) - accuracy(b[1]),
              length(fit@optinfo$conv$lme4$messages), isSingular(fit)))
}

cat(nrow(d), "verdicts,", length(unique(d$model)), "models,", length(unique(d$claim)), "claims\n")
report("exact weights", d$weight)
report("weights scaled to mean 1", scaled)
