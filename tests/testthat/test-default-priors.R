# mixture2p's parameters are distributional parameters of a custom family, so
# their priors are addressed by dpar rather than by nlpar, and an intercept
# prior carries the Intercept class instead of being stored as class "b" with
# coef "Intercept". Look priors up by parameter rather than by row order.
prior_for <- function(pr, dpar, class, coef = "") {
  pr$prior[pr$dpar == dpar & pr$class == class & pr$coef == coef]
}

test_that("default priors are set correctly with fixed effects only", {
  data <- oberauer_lin_2017
  model <- mixture2p("dev_rad")

  # Intercept only
  formula <- bmf(kappa ~ 1, thetat ~ 1)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  # an intercept-only formula has no population-level coefficients to put an
  # effects prior on, so there is no b row at all
  expect_equal(prior_for(pr, "kappa", "b"), character(0))
  expect_equal(prior_for(pr, "thetat", "b"), character(0))
  # the location parameter is fixed, and brms writes the response parameter's
  # own priors with an empty dpar
  expect_equal(prior_for(pr, "", "Intercept"), "constant(0)")

  # 1 fixed effect + intercept
  formula <- bmf(kappa ~ set_size, thetat ~ set_size)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "")
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "", "Intercept"), "constant(0)")

  # 1 fixed effect intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size, thetat ~ 0 + set_size)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "", "Intercept"), "constant(0)")

  # 2 fixed effects + intercept
  formula <- bmf(kappa ~ set_size + session, thetat ~ set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "")

  # 2 fixed effects + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size + session, thetat ~ 0 + set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "")
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "set_size1"), "logistic(0, 1)")
  # 305 gives every level of a main-effect predictor an explicit prior when
  # the intercept is suppressed; the second predictor carries the effects prior
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "normal(0, 1)")

  # 2 fixed effects + interaction + intercept
  formula <- bmf(kappa ~ set_size * session, thetat ~ set_size * session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")

  # 2 fixed effects + interaction + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size * session, thetat ~ 0 + set_size * session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "set_size1"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "normal(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "set_size2:session2"), "")

  # interaction only between 2 fixed effects
  formula <- bmf(kappa ~ 0 + set_size:session, thetat ~ 0 + set_size:session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
})


test_that("default priors are set correctly with random effects", {
  data <- oberauer_lin_2017
  model <- mixture2p("dev_rad")

  # Intercept only
  formula <- bmf(kappa ~ 1 + (1 | ID), thetat ~ 1 + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), character(0))
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 1 fixed effect + intercept
  formula <- bmf(kappa ~ set_size + (1 | ID), thetat ~ set_size + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "")
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "", "Intercept"), "constant(0)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 1 fixed effect intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size + (1 | ID), thetat ~ 0 + set_size + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "", "Intercept"), "constant(0)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 2 fixed effects + intercept
  formula <- bmf(kappa ~ set_size + session + (1 | ID), thetat ~ set_size + session + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 2 fixed effects + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size + session + (1 | ID), thetat ~ 0 + set_size + session + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "set_size1"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "normal(0, 1)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 2 fixed effects + interaction + intercept
  formula <- bmf(kappa ~ set_size * session + (1 | ID), thetat ~ set_size * session + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # 2 fixed effects + interaction + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size * session + (1 | ID), thetat ~ 0 + set_size * session + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "set_size1"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "normal(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "set_size2:session2"), "")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))

  # interaction only between 2 fixed effects
  formula <- bmf(kappa ~ 0 + set_size:session + (1 | ID), thetat ~ 0 + set_size:session + (1 | ID))
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), character(0))
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
  expect_equal(unique(pr[pr$class == "sd", ]$prior), c("student_t(3, 0, 2.5)", ""))
})


test_that("default priors are set correctly with fixed effects only and sdm model", {
  data <- oberauer_lin_2017
  model <- sdm("dev_rad")

  # Intercept only
  formula <- bmf(kappa ~ 1, c ~ 1)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)", "constant(0)"))
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, character(0))

  # 1 fixed effect + intercept
  formula <- bmf(kappa ~ set_size, c ~ set_size)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)", "constant(0)"))

  # 1 fixed effect intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size, c ~ 0 + set_size)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)"))
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("constant(0)"))

  # 2 fixed effects + intercept
  formula <- bmf(kappa ~ set_size + session, c ~ set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)", "constant(0)"))
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))

  # 2 fixed effects + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size + session, c ~ 0 + set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, "constant(0)")
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))
  expect_equal(pr[pr$coef == "set_size1" & pr$class == "b", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)"))
  expect_equal(pr[pr$coef == "session2" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))

  # 2 fixed effects + interaction + intercept
  formula <- bmf(kappa ~ set_size * session, c ~ set_size * session)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)", "constant(0)"))
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))

  # 2 fixed effects + interaction + intercept suppressed
  formula <- bmf(kappa ~ 0 + set_size * session, c ~ 0 + set_size * session)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, c("constant(0)"))
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))
  expect_equal(pr[pr$coef == "set_size1" & pr$class == "b", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)"))
  expect_equal(pr[pr$coef == "session2" & pr$class == "b", ]$prior, c("normal(0, 1)", "normal(0, 1)"))
  expect_equal(pr[pr$coef == "set_size2:session2" & pr$class == "b", ]$prior, c("", ""))

  # interaction only between 2 fixed effects
  formula <- bmf(kappa ~ 0 + set_size:session, c ~ 0 + set_size:session)
  pr <- default_prior(formula, data, model)
  expect_equal(pr[pr$class == "Intercept", ]$prior, "constant(0)")
  expect_equal(pr[pr$coef == "" & pr$class == "b", ]$prior, c("student_t(5, 2, 0.75)", "student_t(5, 1.75, 0.75)"))
})


test_that("default priors work when there are no fixed parameters", {
  formula <- bmf(
    mu ~ 1,
    c ~ 1,
    kappa ~ 1
  )

  pr <- default_prior(formula, oberauer_lin_2017, sdm("dev_rad"))
  expect_s3_class(pr, "brmsprior")
})

test_that("default priors work when there are non-linear transformations of default parameters", {
  withr::local_options(bmm.silent = 2)
  expect_warning(
    dp <- default_prior(
      object = bmmformula(c ~ exp(nlc), nlc ~ 1),
      data = oberauer_lin_2017,
      model = sdm(resp_error = "dev_rad")
    ),
    "Non-linear transformations"
  )
  expect_true(!("c" %in% dp$dpar))
  expect_true("nlc" %in% dp$nlpar)
})

# ---------------------------------------------------------------------------
# Cases added by #305 for construct_default_priors_list(). They were written
# against mixture2p's old non-linear parameterisation; the assertions are
# re-expressed with prior_for() for the custom family, and thetat no longer
# declares an effects prior of its own.
# ---------------------------------------------------------------------------

test_that("default priors handle all predictor levels when intercept suppressed", {
  model <- mixture2p("dev_rad")
  data <- oberauer_lin_2017

  # intercept suppressed with a single predictor: the class-level prior is the
  # main prior, and the individual levels inherit it
  formula <- bmf(kappa ~ 0 + set_size, thetat ~ 0 + set_size)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "")

  # with two predictors the first predictor's levels get the main prior
  # explicitly, and the class-level prior becomes the effects prior
  formula <- bmf(kappa ~ 0 + set_size + session, thetat ~ 0 + set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "set_size1"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")

  # the second predictor's levels get the effects prior explicitly; thetat has
  # no effects prior, so its levels get none
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "normal(0, 1)")
  expect_equal(prior_for(pr, "thetat", "b", "session2"), "")
})

test_that("default priors distinguish main vs effects priors correctly", {
  model <- mixture2p("dev_rad")
  data <- oberauer_lin_2017

  # intercept suppressed, single predictor -> class-level MAIN prior
  formula <- bmf(kappa ~ 0 + session, thetat ~ 0 + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "session1"), "")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "")

  # intercept included, single predictor -> class-level EFFECTS prior
  formula <- bmf(kappa ~ 1 + session, thetat ~ 1 + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "")

  # two predictors with intercept -> class-level EFFECTS prior
  formula <- bmf(kappa ~ 1 + set_size + session, thetat ~ 1 + set_size + session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "Intercept"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "Intercept"), "logistic(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b"), "normal(0, 1)")
  expect_equal(prior_for(pr, "kappa", "b", "set_size2"), "")
  expect_equal(prior_for(pr, "kappa", "b", "session2"), "")
})

test_that("default priors handle interaction-only formulas correctly", {
  model <- mixture2p("dev_rad")
  data <- oberauer_lin_2017

  # no intercept and only an interaction: the class-level prior is the main one
  formula <- bmf(kappa ~ 0 + set_size:session, thetat ~ 0 + set_size:session)
  pr <- default_prior(formula, data, model)
  expect_equal(prior_for(pr, "kappa", "b"), "normal(2, 1)")
  expect_equal(prior_for(pr, "thetat", "b"), "logistic(0, 1)")
})

test_that("default priors are consistent across different contrast codings", {
  model <- mixture2p("dev_rad")
  data_orig <- oberauer_lin_2017

  data_treatment <- data_orig
  contrasts(data_treatment$set_size) <- contr.treatment(nlevels(data_treatment$set_size))
  contrasts(data_treatment$session) <- contr.treatment(nlevels(data_treatment$session))

  data_sum <- data_orig
  contrasts(data_sum$set_size) <- contr.sum(nlevels(data_sum$set_size))
  contrasts(data_sum$session) <- contr.sum(nlevels(data_sum$session))

  data_helmert <- data_orig
  contrasts(data_helmert$set_size) <- contr.helmert(nlevels(data_helmert$set_size))
  contrasts(data_helmert$session) <- contr.helmert(nlevels(data_helmert$session))

  # the default priors describe the parameter, not the contrast coding, so every
  # coding must produce the same class-level and coefficient-level priors
  expect_same_across_codings <- function(formula, dpar, class, coef = "") {
    vals <- lapply(
      list(data_treatment, data_sum, data_helmert),
      function(d) prior_for(default_prior(formula, d, model), dpar, class, coef)
    )
    expect_equal(vals[[1]], vals[[2]])
    expect_equal(vals[[1]], vals[[3]])
    vals[[1]]
  }

  # single predictor with intercept
  formula <- bmf(kappa ~ 1 + set_size, thetat ~ 1 + set_size)
  expect_equal(expect_same_across_codings(formula, "kappa", "b"), "normal(0, 1)")
  expect_equal(expect_same_across_codings(formula, "kappa", "Intercept"), "normal(2, 1)")

  # two predictors with intercept
  formula <- bmf(kappa ~ 1 + set_size + session, thetat ~ 1 + set_size + session)
  expect_equal(expect_same_across_codings(formula, "kappa", "b"), "normal(0, 1)")
  expect_equal(expect_same_across_codings(formula, "kappa", "Intercept"), "normal(2, 1)")

  # single predictor, no intercept: class-level main prior
  formula <- bmf(kappa ~ 0 + set_size, thetat ~ 0 + set_size)
  expect_equal(expect_same_across_codings(formula, "kappa", "b"), "normal(2, 1)")
  expect_equal(expect_same_across_codings(formula, "thetat", "b"), "logistic(0, 1)")

  # two predictors, no intercept: class-level effects prior, and the first
  # predictor's levels carry the main prior whatever the coding
  formula <- bmf(kappa ~ 0 + set_size + session, thetat ~ 0 + set_size + session)
  expect_equal(expect_same_across_codings(formula, "kappa", "b"), "normal(0, 1)")
  expect_equal(expect_same_across_codings(formula, "kappa", "b", "set_size1"), "normal(2, 1)")
  expect_equal(expect_same_across_codings(formula, "thetat", "b", "set_size1"), "logistic(0, 1)")
})
