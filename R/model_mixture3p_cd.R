############################################################################# !
# THREE-PARAMETER MIXTURE FOR CHANGE DETECTION                           ####
############################################################################# !
# Split out of R/model_mixture3p.R so that the change detection
# variant can be maintained independently of the continuous reproduction
# model. Behaviour-preserving move; see NEWS.md.

.model_mixture3p_cd <- function(response = NULL, probe = NULL, target = NULL,
                                nt_features = NULL, set_size = NULL,
                                regex = FALSE, links = NULL, call = NULL, ...) {
  out <- structure(
    list(
      resp_vars = nlist(response, probe, target),
      other_vars = nlist(nt_features, set_size),
      domain = "Visual working memory",
      task = "Change detection",
      name = "Three-parameter mixture model for single-probe change detection.",
      version = "NA",
      citation = glue(
        "Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). The precision of \\
        visual working memory is set by allocation of a shared resource. \\
        Journal of Vision, 9(10), 1-11; \\
        Lin, H.Y., & Oberauer, K. (2022). An interference model for visual \\
        working memory: Applications to the change detection task. \\
        Cognitive Psychology, 133, 101463."
      ),
      requirements = glue(
        "- response: binary, coded 0 = 'same' and 1 = 'change'
        - probe: the probed feature in radians
        - target: the feature shown at the probed location in radians
        - The non-target features should be in radians and be \\
        centered relative to the target"
      ),
      parameters = list(
        mu = glue(
          "Location of the target component of the retrieval distribution \\
          (in radians). Fixed internally to 0 by default."
        ),
        kappa = "Concentration parameter of the von Mises distribution",
        thetat = "Mixture weight for retrieving the target",
        thetant = "Mixture weight for retrieving a non-target",
        criterion = glue(
          "Decision criterion. A 'change' response is given when the \\
          log-likelihood ratio exceeds the criterion, so larger values make \\
          'change' responses less likely. Fixed to 0 (unbiased) by default; \\
          supply a formula for criterion to estimate it."
        )
      ),
      links = list(
        mu = "tan_half",
        kappa = "log",
        thetat = "identity",
        thetant = "identity",
        criterion = "identity"
      ),
      fixed_parameters = list(mu = 0, criterion = 0),
      default_priors = list(
        mu = list(main = "student_t(1, 0, 1)"),
        kappa = list(main = "normal(2, 1)", effects = "normal(0, 1)"),
        thetat = list(main = "logistic(0, 1)"),
        thetant = list(main = "logistic(0, 1)"),
        criterion = list(main = "normal(0, 0.5)", effects = "normal(0, 0.5)")
      ),
      void_mu = FALSE
    ),
    class = c("bmmodel", "change_detection", "non_targets", "mixture3p_cd"),
    call = call,
    regex = regex,
    regex_vars = c("nt_features")
  )
  out$links[names(links)] <- links
  out
}

#' @title Three-parameter mixture model for change detection (not available)
#' @name mixture3p_cd
#' @description
#' `mixture3p_cd()` is not available in this version of bmm. The model is
#' implemented but cannot currently run: it needs the per-trial non-target and
#' lure-index matrices that `check_data.non_targets()` used to attach, and those
#' were removed when the continuous reproduction models moved to the
#' circular-mixture custom families. Porting the model to that architecture is
#' the outstanding work.
#'
#' `sdm_cd()` and `mixture2p_cd()` are unaffected and still work.
#'
#' @param response The name of the variable in the dataset containing the binary
#'   change detection response, coded 0 = "same" and 1 = "change".
#' @param probe The name of the variable containing the probed feature in
#'   radians.
#' @param target The name of the variable containing the feature that was shown
#'   at the probed location, in radians.
#' @param nt_features A character vector with the names of the non-target
#'   variables, in radians and centered relative to the target.
#' @param set_size Name of the column containing the set size variable, or a
#'   numeric value if the set size is fixed.
#' @param regex Logical. If TRUE, `nt_features` is interpreted as a regular
#'   expression.
#' @param links A list of links for the model parameters
#' @param ... used internally for testing, ignore it
#' @return Nothing; the function always throws an error.
#' @keywords bmmodel
#' @export
mixture3p_cd <- function(response, probe, target, nt_features, set_size,
                         regex = FALSE, links = NULL, ...) {
  stop2(
    "mixture3p_cd() is not available in this version of bmm. The change \\
    detection variant of the three-parameter mixture model has not been ported \\
    to the circular-mixture custom family architecture, which removed the \\
    non-target data it depends on. sdm_cd() and mixture2p_cd() are unaffected."
  )
  call <- match.call()
  stop_missing_args()
  .model_mixture3p_cd(
    response = response, probe = probe, target = target,
    nt_features = nt_features, set_size = set_size, regex = regex,
    links = links, call = call, ...
  )
}

#' @export
configure_model.mixture3p_cd <- function(model, data, formula) {
  family <- brms::custom_family(
    name = "mixture3p_cd",
    dpars = c("mu", "kappa", "thetat", "thetant", "criterion"),
    links = c("tan_half", "log", "identity", "identity", "identity"),
    lb = c(NA, 0, NA, NA, NA),
    ub = c(NA, NA, NA, NA, NA),
    type = "int",
    vars = c("vreal1", "cd_nt_features", "cd_lure_idx", "cd_gl_x", "cd_gl_w",
             "cd_free_criterion"),
    loop = FALSE,
    log_lik = log_lik_mixture3p_cd,
    posterior_predict = posterior_predict_mixture3p_cd
  )

  stanvars <- .cd_stanvars(model, "mixture3p_cd_funs.stan") +
    brms::stanvar(x = attr(data, "cd_nt_features_matrix"), name = "cd_nt_features") +
    brms::stanvar(x = attr(data, "cd_lure_idx_matrix"), name = "cd_lure_idx")

  formula <- bmf2bf(model, formula)
  formula$family <- family

  nlist(formula, data, stanvars)
}

#' @export
bmf2bf.mixture3p_cd <- function(model, formula = bmmformula()) {
  brms::bf(glue(
    "{model$resp_vars$response} | vreal(probe_centered) ~ {.extract_mu_rhs(formula)}"
  ))
}

log_lik_mixture3p_cd <- function(i, prep) {
  nt <- .extract_cd_nt_data(i, prep)
  dmixture3p_cd(
    prep$data$Y[i],
    prep$data$vreal1[i],
    nt_features = nt$nt_features,
    lure_idx = nt$lure_idx,
    kappa = brms::get_dpar(prep, "kappa", i = i),
    thetat = brms::get_dpar(prep, "thetat", i = i),
    thetant = brms::get_dpar(prep, "thetant", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i),
    log = TRUE
  )
}

posterior_predict_mixture3p_cd <- function(i, prep, ...) {
  nt <- .extract_cd_nt_data(i, prep)
  kappa <- brms::get_dpar(prep, "kappa", i = i)
  rmixture3p_cd(
    length(kappa),
    prep$data$vreal1[i],
    nt_features = nt$nt_features,
    lure_idx = nt$lure_idx,
    kappa = kappa,
    thetat = brms::get_dpar(prep, "thetat", i = i),
    thetant = brms::get_dpar(prep, "thetant", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i)
  )
}

#' @export
configure_prior.mixture3p_cd <- function(model, data, formula, user_prior, ...) {
  .cd_configure_prior_set_size1(
    model, data, formula,
    nlpars = "thetant", fixef_value = "constant(-100)"
  )
}
