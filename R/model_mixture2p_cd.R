############################################################################# !
# TWO-PARAMETER MIXTURE FOR CHANGE DETECTION                             ####
############################################################################# !
# Split out of R/model_mixture2p.R so that the change detection
# variant can be maintained independently of the continuous reproduction
# model. Behaviour-preserving move; see NEWS.md.

.model_mixture2p_cd <- function(response = NULL, probe = NULL, target = NULL,
                                links = NULL, call = NULL, ...) {
  out <- structure(
    list(
      resp_vars = nlist(response, probe, target),
      other_vars = nlist(),
      domain = "Visual working memory",
      task = "Change detection",
      name = "Two-parameter mixture model for single-probe change detection.",
      version = "NA",
      citation = glue(
        "Zhang, W., & Luck, S. J. (2008). Discrete fixed-resolution \\
        representations in visual working memory. Nature, 453(7192), 233-235; \\
        Lin, H.Y., & Oberauer, K. (2022). An interference model for visual \\
        working memory: Applications to the change detection task. \\
        Cognitive Psychology, 133, 101463."
      ),
      requirements = glue(
        "- response: binary, coded 0 = 'same' and 1 = 'change'
        - probe: the probed feature in radians
        - target: the feature shown at the probed location in radians"
      ),
      parameters = list(
        mu = glue(
          "Bias of the retrieval distribution relative to the target \\
          (in radians). Fixed internally to 0 by default."
        ),
        kappa = "Concentration parameter of the von Mises distribution",
        thetat = "Probability of retrieving the target from memory",
        criterion = glue(
          "Decision criterion. A 'change' response is given when the \\
          log-likelihood ratio exceeds the criterion, so larger values make 'change' \\
          responses less likely. Fixed to 0 (unbiased) by default; supply a \\
          formula for criterion to estimate it."
        )
      ),
      links = list(
        mu = "tan_half",
        kappa = "log",
        thetat = "logit",
        criterion = "identity"
      ),
      fixed_parameters = list(mu = 0, criterion = 0),
      default_priors = list(
        mu = list(main = "student_t(1, 0, 1)"),
        kappa = list(main = "normal(2, 1)", effects = "normal(0, 1)"),
        thetat = list(main = "logistic(0, 1)"),
        criterion = list(main = "normal(0, 0.5)", effects = "normal(0, 0.5)")
      ),
      void_mu = FALSE
    ),
    class = c("bmmodel", "change_detection", "mixture2p_cd"),
    call = call
  )
  out$links[names(links)] <- links
  out
}

#' @title `r .model_mixture2p_cd()$name`
#' @name mixture2p_cd
#' @details
#' `r model_info(.model_mixture2p_cd())`
#'
#' Call `mixture2p_cd()` directly; `mixture2p()` builds the continuous
#' reproduction model only.
#' @param response The name of the variable in the dataset containing the binary
#'   change detection response, coded 0 = "same" and 1 = "change".
#' @param probe The name of the variable containing the probed feature in
#'   radians.
#' @param target The name of the variable containing the feature that was shown
#'   at the probed location, in radians.
#' @param links A list of links for the model parameters
#' @param ... used internally for testing, ignore it
#' @return An object of class `bmmodel`
#' @keywords bmmodel
#' @references
#' Zhang, W., & Luck, S. J. (2008). Discrete fixed-resolution representations in
#'   visual working memory. \emph{Nature}, \emph{453}(7192), 233--235.
#'
#' Lin, H. Y., & Oberauer, K. (2022). An interference model for visual working
#'   memory: Applications to the change detection task. \emph{Cognitive
#'   Psychology}, \emph{133}, 101463. \doi{10.1016/j.cogpsych.2022.101463}
#' @examplesIf isTRUE(Sys.getenv("BMM_EXAMPLES"))
#' dat <- data.frame(target = 0, probe = runif(2000, -pi, pi))
#' dat$resp <- rmixture2p_cd(2000, dat$probe, kappa = 5, p_mem = 0.7)
#' fit <- bmm(
#'   formula = bmmformula(kappa ~ 1, thetat ~ 1),
#'   data = dat,
#'   model = mixture2p_cd(response = "resp", probe = "probe", target = "target"),
#'   cores = 4, iter = 500, backend = "cmdstanr"
#' )
#' @export
mixture2p_cd <- function(response, probe, target, links = NULL, ...) {
  call <- match.call()
  stop_missing_args()
  .model_mixture2p_cd(
    response = response, probe = probe, target = target, links = links,
    call = call, ...
  )
}

#' @export
configure_model.mixture2p_cd <- function(model, data, formula) {
  family <- brms::custom_family(
    name = "mixture2p_cd",
    dpars = c("mu", "kappa", "thetat", "criterion"),
    links = c("tan_half", "log", "logit", "identity"),
    lb = c(NA, 0, 0, NA),
    ub = c(NA, NA, 1, NA),
    type = "int",
    vars = c("vreal1", "cd_gl_x", "cd_gl_w", "cd_free_criterion"),
    loop = FALSE,
    log_lik = log_lik_mixture2p_cd,
    posterior_predict = posterior_predict_mixture2p_cd
  )

  stanvars <- .cd_stanvars(model, "mixture2p_cd_funs.stan")

  formula <- bmf2bf(model, formula)
  formula$family <- family

  nlist(formula, data, stanvars)
}

#' @export
bmf2bf.mixture2p_cd <- function(model, formula = bmmformula()) {
  brms::bf(glue(
    "{model$resp_vars$response} | vreal(probe_centered) ~ {.extract_mu_rhs(formula)}"
  ))
}

log_lik_mixture2p_cd <- function(i, prep) {
  dmixture2p_cd(
    prep$data$Y[i],
    prep$data$vreal1[i],
    kappa = brms::get_dpar(prep, "kappa", i = i),
    p_mem = brms::get_dpar(prep, "thetat", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i),
    log = TRUE
  )
}

posterior_predict_mixture2p_cd <- function(i, prep, ...) {
  kappa <- brms::get_dpar(prep, "kappa", i = i)
  rmixture2p_cd(
    length(kappa),
    prep$data$vreal1[i],
    kappa = kappa,
    p_mem = brms::get_dpar(prep, "thetat", i = i),
    criterion = brms::get_dpar(prep, "criterion", i = i),
    mu = brms::get_dpar(prep, "mu", i = i)
  )
}
