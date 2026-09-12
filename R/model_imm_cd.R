############################################################################# !
# IMM FOR CHANGE DETECTION                                               ####
############################################################################# !
# Split out of R/model_imm.R so that the change detection
# variant can be maintained independently of the continuous reproduction
# model. Behaviour-preserving move; see NEWS.md.

.model_imm_cd <- function(response = NULL, probe = NULL, target = NULL,
                          nt_features = NULL, nt_distances = NULL,
                          set_size = NULL, regex = FALSE, version = "full",
                          links = NULL, call = NULL, ...) {
  out <- structure(
    list(
      resp_vars = nlist(response, probe, target),
      other_vars = nlist(nt_features, nt_distances, set_size),
      domain = "Visual working memory",
      task = "Change detection",
      name = "Interference measurement model for single-probe change detection.",
      version = version,
      citation = glue(
        "Oberauer, K., & Lin, H.Y. (2017). An interference model of visual \\
        working memory. Psychological Review, 124(1), 21-59; \\
        Lin, H.Y., & Oberauer, K. (2022). An interference model for visual \\
        working memory: Applications to the change detection task. \\
        Cognitive Psychology, 133, 101463."
      ),
      requirements = glue(
        "- response: binary, coded 0 = 'same' and 1 = 'change'
        - probe: the probed feature in radians
        - target: the feature shown at the probed location in radians
        - The non-target features should be in radians and be centered \\
        relative to the target
        - The non-target distances should be positive"
      ),
      parameters = list(
        mu = glue(
          "Location of the target component of the retrieval distribution \\
          (in radians). Fixed internally to 0 by default."
        ),
        kappa = "Concentration parameter of the von Mises distribution",
        a = "General activation of memory items",
        c = "Context activation",
        s = "Spatial similarity gradient",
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
        a = "log",
        c = "log",
        s = "log",
        criterion = "identity"
      ),
      fixed_parameters = list(mu = 0, criterion = 0),
      default_priors = list(
        mu = list(main = "student_t(1, 0, 1)"),
        kappa = list(main = "normal(2, 1)", effects = "normal(0, 1)"),
        a = list(main = "normal(0, 1)", effects = "normal(0, 1)"),
        c = list(main = "normal(0, 1)", effects = "normal(0, 1)"),
        s = list(main = "normal(0, 1)", effects = "normal(0, 1)"),
        criterion = list(main = "normal(0, 0.5)", effects = "normal(0, 0.5)")
      ),
      void_mu = FALSE
    ),
    regex = regex,
    regex_vars = c("nt_features", "nt_distances"),
    class = c("bmmodel", "change_detection", "non_targets", "imm_cd",
              paste0("imm_cd_", version)),
    call = call
  )
  out$links[names(links)] <- links
  out
}

#' @title Interference measurement model for change detection (not available)
#' @name imm_cd
#' @description
#' `imm_cd()` is not available in this version of bmm. The model is implemented
#' but cannot currently run: it needs the per-trial non-target and lure-index
#' matrices that `check_data.non_targets()` used to attach, and those were
#' removed when the continuous reproduction models moved to the circular-mixture
#' custom families. Porting the model to that architecture is the outstanding
#' work.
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
#' @param nt_distances A vector of names of the columns containing the distances
#'   of non-target items to the target item.
#' @param set_size Name of the column containing the set size variable, or a
#'   numeric value if the set size is fixed.
#' @param regex Logical. If TRUE, `nt_features` and `nt_distances` are
#'   interpreted as regular expressions.
#' @param version Character. Only `"full"` was ever supported.
#' @param links A list of links for the model parameters
#' @param ... used internally for testing, ignore it
#' @return Nothing; the function always throws an error.
#' @keywords bmmodel
#' @export
imm_cd <- function(response, probe, target, nt_features, nt_distances, set_size,
                   regex = FALSE, version = "full", links = NULL, ...) {
  stop2(
    "imm_cd() is not available in this version of bmm. The change detection \\
    variant of the interference measurement model has not been ported to the \\
    circular-mixture custom family architecture, which removed the non-target \\
    data it depends on. sdm_cd() and mixture2p_cd() are unaffected."
  )
  call <- match.call()
  stop_missing_args()
  stopif(
    version != "full",
    "Only version = 'full' is currently supported by `imm_cd()`."
  )
  .model_imm_cd(
    response = response, probe = probe, target = target,
    nt_features = nt_features, nt_distances = nt_distances,
    set_size = set_size, regex = regex, version = version, links = links,
    call = call, ...
  )
}

#' @export
check_data.imm_cd <- function(model, data, formula) {
  data <- .check_data_imm_dist(model, data, formula)
  attr(data, "cd_nt_distances_matrix") <- data.matrix(
    data[, model$other_vars$nt_distances, drop = FALSE]
  )
  NextMethod("check_data")
}

#' @export
configure_model.imm_cd_full <- function(model, data, formula) {
  family <- brms::custom_family(
    name = "imm_cd_full",
    dpars = c("mu", "kappa", "c", "a", "s", "criterion"),
    links = c("tan_half", "log", "log", "log", "log", "identity"),
    lb = c(NA, 0, NA, NA, NA, NA),
    ub = rep(NA, 6),
    type = "int",
    vars = c("vreal1", "cd_nt_features", "cd_nt_distances", "cd_lure_idx",
             "cd_gl_x", "cd_gl_w", "cd_free_criterion"),
    loop = FALSE,
    log_lik = log_lik_imm_cd_full,
    posterior_predict = posterior_predict_imm_cd_full
  )

  stanvars <- .cd_stanvars(model, "imm_cd_full_funs.stan") +
    brms::stanvar(x = attr(data, "cd_nt_features_matrix"), name = "cd_nt_features") +
    brms::stanvar(x = attr(data, "cd_nt_distances_matrix"), name = "cd_nt_distances") +
    brms::stanvar(x = attr(data, "cd_lure_idx_matrix"), name = "cd_lure_idx")

  formula <- bmf2bf(model, formula)
  formula$family <- family

  nlist(formula, data, stanvars)
}

#' @export
bmf2bf.imm_cd_full <- function(model, formula = bmmformula()) {
  brms::bf(glue(
    "{model$resp_vars$response} | vreal(probe_centered) ~ {.extract_mu_rhs(formula)}"
  ))
}

log_lik_imm_cd_full <- function(i, prep) {
  nt <- .extract_cd_nt_data(i, prep, has_distances = TRUE)
  dimm_cd(
    prep$data$Y[i],
    prep$data$vreal1[i],
    nt_features = nt$nt_features,
    nt_distances = nt$nt_distances,
    lure_idx = nt$lure_idx,
    kappa = brms::get_dpar(prep, "kappa", i = i),
    c = brms::get_dpar(prep, "c", i = i),
    a = brms::get_dpar(prep, "a", i = i),
    s = brms::get_dpar(prep, "s", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i),
    log = TRUE
  )
}

posterior_predict_imm_cd_full <- function(i, prep, ...) {
  nt <- .extract_cd_nt_data(i, prep, has_distances = TRUE)
  kappa <- brms::get_dpar(prep, "kappa", i = i)
  rimm_cd(
    length(kappa),
    prep$data$vreal1[i],
    nt_features = nt$nt_features,
    nt_distances = nt$nt_distances,
    lure_idx = nt$lure_idx,
    kappa = kappa,
    c = brms::get_dpar(prep, "c", i = i),
    a = brms::get_dpar(prep, "a", i = i),
    s = brms::get_dpar(prep, "s", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i)
  )
}

#' @export
configure_prior.imm_cd_full <- function(model, data, formula, user_prior, ...) {
  .cd_configure_prior_set_size1(
    model, data, formula,
    nlpars = c("a", "s"), fixef_value = "constant(0)"
  )
}
