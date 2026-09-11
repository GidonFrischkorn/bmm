#' Rejection Sampling
#'
#' Performs rejection sampling to generate samples from a target distribution.
#'
#' @param n Integer. The number of samples to generate.
#' @param f Function. The target density function from which to sample.
#' @param max_f Numeric. The maximum value of the target density function `f`.
#' @param proposal_fun Function. A function that generates samples from the proposal distribution.
#' @param ... Additional arguments to be passed to the target density function `f`.
#'
#' @return A numeric vector of length `n` containing samples from the target distribution.
#' @export
#' @keywords distribution
#'
#' @examples
#' target_density <- function(x) brms::dvon_mises(x, mu = 0, kappa = 10)
#' proposal <- function(n) runif(n, min = -pi, max = pi)
#' samples <- rejection_sampling(10000, target_density, max_f = target_density(0), proposal)
#' hist(samples, freq = FALSE)
#' curve(target_density, col = "red", add = TRUE)
rejection_sampling <- function(n, f, max_f, proposal_fun, ...) {
  stopifnot(is.numeric(n), length(n) == 1, n > 0)
  stopifnot(is.numeric(max_f), length(max_f) == 1 | length(max_f) == n, max_f > 0)

  inner <- function(n, f, max_f, proposal_fun, ..., acc = c()) {
    if (length(acc) > n) {
      return(acc[seq_len(n)])
    }
    x <- proposal_fun(n)
    y <- stats::runif(n) * max_f
    accept <- y < f(x, ...)
    inner(n, f, max_f, proposal_fun, ..., acc = c(acc, x[accept]))
  }

  inner(n, f, max_f, proposal_fun, ...)
}

#' @title Distribution functions for the Signal Discrimination Model (SDM)
#'
#' @description Density, distribution function, and random generation for the
#'   Signal Discrimination Model (SDM) Distribution with location `mu`,
#'   memory strength `c`, and precision `kappa`. Currently only a
#'   single activation source is supported.
#'
#' @name SDMdist
#'
#' @param x Vector of quantiles
#' @param q Vector of quantiles
#' @param p Vector of probabilities
#' @param n Number of observations to sample
#' @param mu Vector of location values in radians
#' @param c Vector of memory strength values
#' @param kappa Vector of precision values
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#' @param parametrization Character; either `"bessel"` or `"sqrtexp"`
#'   (default). See [the online article](https://venpopov.com/bmm/articles/bmm_sdm_simple.html) for details on the
#'   parameterization.
#' @param log.p Logical; if `TRUE`, probabilities are returned on the log
#'   scale.
#' @param lower.bound Numeric; Lower bound of integration for the cumulative
#'   distribution
#' @param lower.tail Logical; If `TRUE` (default), return P(X <= x). Else,
#'   return P(X > x)
#' @keywords distribution
#'
#' @references Oberauer, K. (2023). Measurement models for visual working
#'   memory - A factorial model comparison. Psychological Review, 130(3), 841–852
#'
#' @return `dsdm` gives the density, `psdm` gives the distribution
#'   function, `qsdm` gives the quantile function, `rsdm` generates
#'   random deviates, and `.dsdm_integrate` is a helper function for
#'   calculating the density of the SDM distribution.
#'
#' @details **Parametrization**
#'
#' See [the online article](https://venpopov.com/bmm/articles/bmm_sdm_simple.html) for details on the parameterization.
#' Oberauer (2023) introduced the SDM with the bessel parametrization. The
#' sqrtexp parametrization is the default in the `bmm` package for
#' numerical stability and efficiency. The two parametrizations are related by
#' the functions `c_bessel2sqrtexp()` and `c_sqrtexp2bessel()`.
#'
#' **The cumulative distribution function**
#'
#' Since responses are on the circle, the cumulative distribution function
#' requires you to choose a lower bound of integration. The default is
#' \eqn{-\pi}, as for the brms::pvon_mises() function but you can choose any
#' value in the argument `lower_bound` of `psdm`. Another useful
#' choice is the mean of the response distribution minus \eqn{\pi}, e.g.
#' `lower_bound = mu-pi`. This is the default in
#' `circular::pvonmises()`, and it ensures that 50% of the cumulative
#' probability mass is below the mean of the response distribution.
#'
#' @export
#'
#' @examples
#' # plot the density of the SDM distribution
#' x <- seq(-pi, pi, length.out = 10000)
#' plot(x, dsdm(x, 0, 2, 3),
#'   type = "l", xlim = c(-pi, pi), ylim = c(0, 1),
#'   xlab = "Angle error (radians)",
#'   ylab = "density",
#'   main = "SDM density"
#' )
#' lines(x, dsdm(x, 0, 9, 1), col = "red")
#' lines(x, dsdm(x, 0, 2, 8), col = "green")
#' legend("topright", c(
#'   "c=2, kappa=3.0, mu=0",
#'   "c=9, kappa=1.0, mu=0",
#'   "c=2, kappa=8, mu=1"
#' ),
#' col = c("black", "red", "green"), lty = 1, cex = 0.8
#' )
#'
#' # plot the cumulative distribution function of the SDM distribution
#' p <- psdm(x, mu = 0, c = 3.1, kappa = 5)
#' plot(x, p, type = "l")
#'
#' # generate random deviates from the SDM distribution and overlay the density
#' r <- rsdm(10000, mu = 0, c = 3.1, kappa = 5)
#' d <- dsdm(x, mu = 0, c = 3.1, kappa = 5)
#' hist(r, breaks = 60, freq = FALSE)
#' lines(x, d, type = "l", col = "red")
dsdm <- function(x, mu = 0, c = 3, kappa = 3.5, log = FALSE,
                 parametrization = "sqrtexp") {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(c < 0)), "c must be non-negative")

  .dsdm_numer <- switch(parametrization,
    bessel = .dsdm_numer_bessel,
    sqrtexp = .dsdm_numer_sqrtexp,
    stop2("Parametrization must be one of 'bessel' or 'sqrtexp'")
  )

  lnumerator <- .dsdm_numer(x, mu, c, kappa, log = TRUE)

  denom <- if (any(length(mu) > 1, length(c) > 1, length(kappa) > 1)) {
    .dsdm_integrate_numer_v(.dsdm_numer, mu, c, kappa, lower = mu, upper = mu + pi)
  } else {
    .dsdm_integrate_numer(.dsdm_numer, mu, c, kappa, lower = mu, upper = mu + pi)
  }

  denom <- 2 * denom

  if (!log) {
    return(exp(lnumerator) / denom)
  }
  lnumerator - log(denom)
}

#' @rdname SDMdist
#' @export
psdm <- function(q, mu = 0, c = 3, kappa = 3.5, lower.tail = TRUE, log.p = FALSE,
                 lower.bound = -pi, parametrization = "sqrtexp") {
  # parts adapted from brms::pvon_mises
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(c < 0)), "c must be non-negative")

  pi <- base::pi
  pi2 <- 2 * pi
  q <- (q + pi) %% pi2
  mu <- (mu + pi) %% pi2
  lower.bound <- (lower.bound + pi) %% pi2

  .dsdm_integrate <- function(mu, c, kappa, lower, upper, parametrization) {
    stats::integrate(dsdm,
      lower = lower, upper = upper, mu, c, kappa,
      parametrization = parametrization
    )$value
  }

  .dsdm_integrate_v <- Vectorize(.dsdm_integrate)

  if (any(length(q) > 1, length(mu) > 1, length(c) > 1, length(kappa) > 1)) {
    out <- .dsdm_integrate_v(mu, c, kappa,
      lower = lower.bound, upper = q,
      parametrization = parametrization
    )
  } else {
    out <- .dsdm_integrate(mu, c, kappa,
      lower = lower.bound, upper = q,
      parametrization = parametrization
    )
  }

  if (!lower.tail) {
    out <- 1 - out
  }
  if (log.p) {
    out <- log(out)
  }
  out
}

#' @rdname SDMdist
#' @export
qsdm <- function(p, mu = 0, c = 3, kappa = 3.5, parametrization = "sqrtexp") {
  .NotYetImplemented()
}

#' @rdname SDMdist
#' @export
rsdm <- function(n, mu = 0, c = 3, kappa = 3.5, parametrization = "sqrtexp") {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(c < 0)), "c must be non-negative")
  stopif(length(n) > 1, "n must be a single integer")

  .dsdm_numer <- switch(parametrization,
    bessel = .dsdm_numer_bessel,
    sqrtexp = .dsdm_numer_sqrtexp,
    stop2("Parametrization must be one of 'bessel' or 'sqrtexp'")
  )

  rejection_sampling(
    n = n,
    f = function(x) .dsdm_numer(x, mu, c, kappa),
    max_f = .dsdm_numer(0, 0, c, kappa),
    proposal_fun = function(n) stats::runif(n, -pi, pi)
  )
}

#' @title Distribution functions for the SDM change detection model
#'
#' @description Density and random generation for the signal discrimination
#'   model applied to the single-probe change detection task. The decision rule
#'   is the one of Lin & Oberauer (2022), extended to the sdm: the observer
#'   responds "change" when the memory density at the probe falls below the
#'   uniform, scaled by the criterion. The sdm is not one of the models they
#'   compare, so this is an extension of their framework rather than a model
#'   they fit.
#'
#' @name sdm_cd_dist
#'
#' @param response Binary vector (0 = "same", 1 = "change")
#' @param n Number of observations to generate
#' @param probe Probe value in radians, relative to the target
#' @param c Memory strength
#' @param kappa Precision of the memory distribution
#' @param criterion Decision criterion, called beta in Lin & Oberauer (2022).
#'   The response is "change" when the log-likelihood ratio exceeds
#'   `criterion`, so `criterion = 0` (the default) is the unbiased observer.
#' @param mu Location of the memory distribution in radians
#' @param log Logical; if `TRUE`, return log probability.
#'
#' @details Because the sdm density is far more peaked than a von Mises, the
#'   integral over the decision arc is taken with an adaptive rule: the arc is
#'   split at every periodic image of the density's peak and at multiples of
#'   the spike width, and Gauss-Legendre is applied to each piece. A fixed rule
#'   over the whole arc is not usable here.
#'
#' @keywords distribution
#'
#' @references Lin, H.Y., & Oberauer, K. (2022). An interference model for
#'   visual working memory: Applications to the change detection task.
#'   Cognitive Psychology, 133, 101463.
#'
#' @return `dsdm_cd` gives the likelihood of the binary response, `rsdm_cd`
#'   gives random binary responses.
#'
#' @export
dsdm_cd <- function(response, probe, c = 5, kappa = 4, criterion = 0, mu = 0,
                    log = FALSE) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(c < 0)), "c must be non-negative")

  obs <- .recycle_cd_args(
    response = response, probe = probe, c = c, kappa = kappa,
    criterion = criterion, mu = mu
  )
  stopif(
    !all(obs$response %in% c(0, 1)),
    "response must be binary (0 or 1)."
  )

  p_same <- .sdm_cd_psame(obs)
  loglik <- ifelse(obs$response == 1, log1p(-p_same), log(p_same))

  if (log) loglik else exp(loglik)
}

#' @rdname sdm_cd_dist
#' @export
rsdm_cd <- function(n, probe, c = 5, kappa = 4, criterion = 0, mu = 0) {
  obs <- .recycle_cd_args(probe = probe, c = c, kappa = kappa,
                          criterion = criterion, mu = mu)
  stats::rbinom(n, size = 1, prob = 1 - .sdm_cd_psame(obs))
}

.sdm_cd_psame <- function(obs) {
  gl <- .cd_gauss_legendre()
  vapply(seq_len(obs$n), function(i) {
    log_z <- .sdm_log_int(-pi, pi, 0, obs$c[i], obs$kappa[i], gl)
    hw <- .sdm_crit_angle(obs$c[i], obs$kappa[i], obs$criterion[i], log_z)
    if (hw <= 0) return(.Machine$double.eps)
    if (hw >= pi) return(1 - .Machine$double.eps)
    p <- exp(
      .sdm_log_int(obs$probe[i] - hw, obs$probe[i] + hw, obs$mu[i],
                   obs$c[i], obs$kappa[i], gl) - log_z
    )
    min(max(p, .Machine$double.eps), 1 - .Machine$double.eps)
  }, numeric(1))
}

# helper functions for calculating the density of the SDM distribution
.dsdm_numer_bessel <- function(x, mu, c, kappa, log = FALSE) {
  be <- besselI(kappa, nu = 0, expon.scaled = TRUE)
  out <- c * exp(kappa * (cos(x - mu) - 1)) / (2 * pi * be)
  if (!log) {
    out <- exp(out)
  }
  out
}

.dsdm_numer_sqrtexp <- function(x, mu, c, kappa, log = FALSE) {
  out <- c * exp(kappa * (cos(x - mu) - 1)) * sqrt(kappa) / sqrt(2 * pi)
  if (!log) {
    out <- exp(out)
  }
  out
}

.dsdm_integrate_numer <- function(fun, mu, c, kappa, lower, upper) {
  stats::integrate(fun, lower = lower, upper = upper, mu, c, kappa)$value
}

.dsdm_integrate_numer_v <- Vectorize(.dsdm_integrate_numer,
  vectorize.args = c("mu", "c", "kappa", "lower", "upper")
)


#' @title Distribution functions for the two-parameter mixture model (mixture2p)
#'
#' @description Density, distribution, and random generation functions for the
#'   two-parameter mixture model with the location of `mu`, precision of memory
#'   representations `kappa` and probability of recalling items from memory
#'   `p_mem`.
#'
#' @name mixture2p_dist
#'
#' @param x Vector of observed responses
#' @param q Vector of quantiles
#' @param p Vector of probability
#' @param n Number of observations to generate data for
#' @param mu Vector of locations
#' @param kappa Vector of precision values. With `tau > 0` this is the mean
#'   precision rather than the precision itself.
#' @param p_mem Vector of probabilities for memory recall. Used by the
#'   `"simple"` version; the other versions derive it from `K` and `set_size`.
#' @param tau Vector of scales for trial-to-trial variability in precision. The
#'   Fisher information `J` of a memory representation is drawn from
#'   `gamma(mean = J(kappa), scale = tau)`. `tau = 0`, the default, is constant
#'   precision.
#' @param K Vector of memory capacities. Used by the `"slot"` and
#'   `"slot_averaging"` versions and ignored by `"simple"`.
#' @param set_size Vector of set sizes. Used by the `"slot"` and
#'   `"slot_averaging"` versions and ignored by `"simple"`.
#' @param version A character string selecting the storage model: `"simple"`,
#'   `"slot"` or `"slot_averaging"`. See [mixture2p()].
#' @param vp_nodes Number of quadrature nodes used when `tau > 0`; must be an
#'   odd number of at least 41. See [mixture2p()].
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#'
#' @keywords distribution
#'
#' @references Zhang, W., & Luck, S. J. (2008). Discrete fixed-resolution
#'   representations in visual working memory. Nature, 453.
#'
#'   van den Berg, R., Shin, H., Chou, W.-C., George, R., & Ma, W. J. (2012).
#'   Variability in encoding precision accounts for visual short-term memory
#'   limitations. PNAS, 109(22), 8780-8785.
#'
#' @return `dmixture2p` gives the density of the two-parameter mixture model,
#'   `pmixture2p` gives the cumulative distribution function of the
#'   two-parameter mixture model, `qmixture2p` gives the quantile function of
#'   the two-parameter mixture model, and `rmixture2p` gives the random
#'   generation function for the two-parameter mixture model.
#'
#' @export
#'
#' @examples
#' # generate random samples from the mixture2p model and overlay the density
#' r <- rmixture2p(10000, mu = 0, kappa = 4, p_mem = 0.8)
#' x <- seq(-pi, pi, length.out = 10000)
#' d <- dmixture2p(x, mu = 0, kappa = 4, p_mem = 0.8)
#' hist(r, breaks = 60, freq = FALSE)
#' lines(x, d, type = "l", col = "red")
#'
dmixture2p <- function(x, mu = 0, kappa = 5, p_mem = 0.6, tau = 0, K = 3,
                       set_size = 1, version = "simple", vp_nodes = 41L,
                       log = FALSE) {
  version <- match.arg(version, names(.mixture2p_version_table))
  .check_mixture2p_args(kappa, p_mem, tau, K, version)

  density <- switch(version,
    simple = .dmixture2p_simple(x, mu, kappa, p_mem, tau, vp_nodes),
    slot = .dmixture2p_slot(x, mu, kappa, K, set_size, tau, vp_nodes),
    slot_averaging = .dmixture2p_slot_averaging(x, mu, kappa, K, set_size, tau, vp_nodes)
  )

  if (!log) {
    return(exp(density))
  }

  density
}

.check_mixture2p_args <- function(kappa, p_mem, tau, K, version) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(tau < 0)), "tau must be non-negative")
  if (version == "simple") {
    stopif(isTRUE(any(p_mem < 0)), "p_mem must be larger than zero.")
    stopif(isTRUE(any(p_mem > 1)), "p_mem must be smaller than one.")
    return(invisible())
  }
  stopif(isTRUE(any(K <= 0)), "K must be positive.")
}

.dmixture2p_simple <- function(x, mu, kappa, p_mem, tau, nodes) {
  args <- .circmix_recycle(x = x, mu = mu, kappa = kappa, p_mem = p_mem, tau = tau)
  .circmix_vp_ld(
    cosd = matrix(cos(args$x - args$mu)),
    logw = matrix(log(args$p_mem)),
    logw_guess = log1p(-args$p_mem),
    kappa = args$kappa, tau = args$tau, nodes = nodes
  )
}

.dmixture2p_slot <- function(x, mu, kappa, K, set_size, tau, nodes) {
  args <- .circmix_recycle(x = x, K = K, set_size = set_size)
  .dmixture2p_simple(
    args$x, mu, kappa, pmin(1, args$K / args$set_size), tau, nodes
  )
}

.dmixture2p_slot_averaging <- function(x, mu, kappa, K, set_size, tau, nodes) {
  args <- .circmix_recycle(
    x = x, mu = mu, kappa = kappa, K = K, set_size = set_size, tau = tau
  )
  .circmix_slot_averaging_ld(
    matrix(cos(args$x - args$mu)), matrix(0, nrow = length(args$x)),
    args$K, args$set_size, args$kappa, args$tau, nodes
  )
}

.rmixture2p_simple <- function(mu, kappa, p_mem, tau) {
  args <- .circmix_recycle(mu = mu, kappa = kappa, p_mem = p_mem, tau = tau)
  .rcircmix(
    mu = matrix(args$mu),
    logw = matrix(log(args$p_mem)),
    logw_guess = log1p(-args$p_mem),
    kappa = args$kappa, tau = args$tau
  )
}

.rmixture2p_slot_averaging <- function(mu, kappa, K, set_size, tau) {
  args <- .circmix_recycle(
    mu = mu, kappa = kappa, K = K, set_size = set_size, tau = tau
  )
  .rcircmix_slot_averaging(
    matrix(args$mu), matrix(0, nrow = length(args$mu)),
    args$K, args$set_size, args$kappa, args$tau
  )
}

#' @rdname mixture2p_dist
#' @export
pmixture2p <- function(q, mu = 0, kappa = 7, p_mem = 0.8) {
  .NotYetImplemented()
}

#' @rdname mixture2p_dist
#' @export
qmixture2p <- function(p, mu = 0, kappa = 5, p_mem = 0.6) {
  .NotYetImplemented()
}

#' @rdname mixture2p_dist
#' @export
rmixture2p <- function(n, mu = 0, kappa = 5, p_mem = 0.6, tau = 0, K = 3,
                       set_size = 1, version = "simple") {
  version <- match.arg(version, names(.mixture2p_version_table))
  .check_mixture2p_args(kappa, p_mem, tau, K, version)

  recycle <- function(x) rep_len(x, n)
  switch(version,
    simple = .rmixture2p_simple(
      recycle(mu), recycle(kappa), recycle(p_mem), recycle(tau)
    ),
    slot = .rmixture2p_simple(
      recycle(mu), recycle(kappa),
      pmin(1, recycle(K) / recycle(set_size)), recycle(tau)
    ),
    slot_averaging = .rmixture2p_slot_averaging(
      recycle(mu), recycle(kappa), recycle(K), recycle(set_size), recycle(tau)
    )
  )
}

#' @title Distribution functions for the mixture2p change detection model
#'
#' @name mixture2p_cd_dist
#'
#' @description Density and random generation for the two-parameter mixture
#'   model applied to the change detection task, based on Lin & Oberauer (2022).
#'
#' @param response Binary vector (0 = "same", 1 = "change")
#' @param n Number of observations to generate
#' @param probe Probe value in radians, relative to the target
#' @param kappa Concentration parameter of the von Mises distribution
#' @param p_mem Probability of retrieving the target from memory
#' @param criterion Decision criterion, called beta in Lin & Oberauer (2022).
#'   The response is "change" when the log-likelihood ratio exceeds `criterion`,
#'   so `criterion = 0` (the default) is the unbiased observer and larger values
#'   make "change" responses less likely.
#' @param mu Bias of the retrieval distribution in radians
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#'
#' @details The observer retrieves a feature `x` from memory and responds
#'   "change" when the log-likelihood ratio of Equation 8 in Lin & Oberauer
#'   (2022) exceeds `criterion`. Since the ratio increases monotonically in the
#'   distance between `x` and the probe, that decision region is an arc, and
#'   the probability of a "change" response is the retrieval mass outside it.
#'   When `criterion = 0` the boundary depends on `kappa` alone (their
#'   Appendix B).
#'
#' @keywords distribution
#'
#' @references Lin, H.Y., & Oberauer, K. (2022). An interference model for
#'   visual working memory: Applications to the change detection task.
#'   Cognitive Psychology, 133, 101463.
#'
#' @return `dmixture2p_cd` gives the likelihood of the binary response,
#'   `rmixture2p_cd` gives random binary responses.
#'
#' @export
dmixture2p_cd <- function(response, probe, kappa = 5, p_mem = 0.6,
                          criterion = 0, mu = 0, log = FALSE) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(p_mem < 0 | p_mem > 1)), "p_mem must be between zero and one.")

  obs <- .recycle_cd_args(
    response = response, probe = probe, kappa = kappa,
    p_mem = p_mem, criterion = criterion, mu = mu
  )
  stopif(
    !all(obs$response %in% c(0, 1)),
    "response must be binary (0 or 1)."
  )

  p_same <- .mixture2p_cd_psame(
    obs$probe, obs$kappa, obs$p_mem, obs$criterion, obs$mu
  )
  loglik <- ifelse(obs$response == 1, log1p(-p_same), log(p_same))

  if (log) loglik else exp(loglik)
}

#' @rdname mixture2p_cd_dist
#' @export
rmixture2p_cd <- function(n, probe, kappa = 5, p_mem = 0.6, criterion = 0,
                          mu = 0) {
  obs <- .recycle_cd_args(probe = probe, kappa = kappa, p_mem = p_mem,
                          criterion = criterion, mu = mu)
  p_same <- .mixture2p_cd_psame(obs$probe, obs$kappa, obs$p_mem, obs$criterion,
                                obs$mu)
  stats::rbinom(n, size = 1, prob = 1 - p_same)
}

# Probability of a "same" response: the retrieval mass inside the decision arc.
# Kept on the "same" scale rather than the complement so that the log-likelihood
# of rare "same" responses does not lose precision to cancellation.
.mixture2p_cd_psame <- function(probe, kappa, p_mem, criterion, mu) {
  half_width <- .cd_crit_angle(kappa, criterion, p_mem)

  p_same <- p_mem * .cd_vm_arc_mass(wrap(probe), half_width, kappa, mu) +
    (1 - p_mem) * half_width / pi
  p_same[half_width <= 0] <- 0
  p_same[half_width >= pi] <- 1

  pmin(pmax(p_same, .Machine$double.eps), 1 - .Machine$double.eps)
}

.log_mix <- function(weight, log_p1, log_p2) {
  matrixStats::logSumExp(c(log(weight) + log_p1, log(1 - weight) + log_p2))
}

#' @title Distribution functions for the three-parameter mixture model (mixture3p)
#'
#' @description Density, distribution, and random generation functions for the
#'   three-parameter mixture model with the location of `mu`, precision of
#'   memory representations `kappa`, probability of recalling items from memory
#'   `p_mem`, and probability of recalling non-targets `p_nt`.
#'
#' @name mixture3p_dist
#'
#' @param x Vector of observed responses
#' @param q Vector of quantiles
#' @param p Vector of probability
#' @param n Number of observations to generate data for
#' @param mu Vector of locations. First value represents the location of the
#'   target item and any additional values indicate the location of non-target
#'   items.
#' @param kappa Vector of precision values
#' @param p_mem Vector of probabilities for memory recall
#' @param p_nt Vector of probabilities for swap errors
#' @param tau Vector of scales for trial-to-trial variability in precision. The
#'   Fisher information `J` of a memory representation is drawn from
#'   `gamma(mean = J(kappa), scale = tau)`. `tau = 0`, the default, is constant
#'   precision. See [mixture3p()].
#' @param vp_nodes Number of quadrature nodes used when `tau > 0`; must be an
#'   odd number of at least 41. See [mixture2p()].
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#'
#' @keywords distribution
#'
#' @references Bays, P. M., Catalao, R. F. G., & Husain, M. (2009). The
#'   precision of visual working memory is set by allocation of a shared
#'   resource. Journal of Vision, 9(10), 7.
#'
#' @return `dmixture3p` gives the density of the three-parameter mixture model,
#'   `pmixture3p` gives the cumulative distribution function of the
#'   two-parameter mixture model, `qmixture3p` gives the quantile function of
#'   the two-parameter mixture model, and `rmixture3p` gives the random
#'   generation function for the two-parameter mixture model.
#'
#' @export
#'
#' @examples
#' # generate random samples from the mixture3p model and overlay the density
#' r <- rmixture3p(10000, mu = c(0, 2, -1.5), kappa = 4, p_mem = 0.6, p_nt = 0.2)
#' x <- seq(-pi, pi, length.out = 10000)
#' d <- dmixture3p(x, mu = c(0, 2, -1.5), kappa = 4, p_mem = 0.6, p_nt = 0.2)
#' hist(r, breaks = 60, freq = FALSE)
#' lines(x, d, type = "l", col = "red")
#'
dmixture3p <- function(x, mu = c(0, 2, -1.5), kappa = 5, p_mem = 0.6, p_nt = 0.2,
                       tau = 0, vp_nodes = 41L, log = FALSE) {
  .check_mixture3p_args(kappa, p_mem, p_nt, tau)

  set_size <- length(mu)
  weights <- .mixture3p_marginal_weights(p_mem, p_nt, set_size, length(x))
  density <- .circmix_vp_ld(
    .circmix_cos(x, mu[1], mu[-1], set_size),
    weights$logw, weights$logw_guess,
    rep_len(kappa, length(x)), rep_len(tau, length(x)), vp_nodes
  )

  if (!log) {
    return(exp(density))
  }

  density
}

.check_mixture3p_args <- function(kappa, p_mem, p_nt, tau) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(tau < 0)), "tau must be non-negative")
  stopif(isTRUE(any(p_mem < 0)), "p_mem must be larger than zero.")
  stopif(isTRUE(any(p_nt < 0)), "p_nt must be larger than zero.")
  stopif(isTRUE(any(p_mem + p_nt > 1)), "The sum of p_mem and p_nt must be smaller than one.")
}

# the weights the exported functions take: marginal probabilities of a target
# and of a non-target response, with guessing taking the rest
.mixture3p_marginal_weights <- function(p_mem, p_nt, set_size, n) {
  p_mem <- rep_len(p_mem, n)
  p_nt <- rep_len(p_nt, n)
  logw <- matrix(log(p_mem), nrow = n)
  if (set_size > 1) {
    logw <- cbind(logw, matrix(log(p_nt) - log(set_size - 1), nrow = n, ncol = set_size - 1))
  }
  list(logw = logw, logw_guess = log1p(-p_mem - p_nt))
}

# the "simple" version fits a softmax over the components a trial actually has,
# with guessing as the reference category
.mixture3p_softmax_weights <- function(thetat, thetant, set_size) {
  n <- length(thetat)
  logw <- matrix(thetat, nrow = n)
  if (set_size > 1) {
    logw <- cbind(logw, matrix(thetant - log(set_size - 1), nrow = n, ncol = set_size - 1))
  }
  total <- matrixStats::rowLogSumExps(cbind(logw, 0))
  list(logw = logw - total, logw_guess = -total)
}

# which stored item is reported: the target with 1 - p_nt and each non-target
# with an equal share of p_nt; at set size 1 there is nothing to swap to
.mixture3p_swap_weights <- function(p_nt, set_size) {
  n <- length(p_nt)
  if (set_size == 1) {
    return(matrix(0, nrow = n))
  }
  cbind(
    log1p(-p_nt),
    matrix(log(p_nt) - log(set_size - 1), nrow = n, ncol = set_size - 1)
  )
}

# the capacity versions separate storage from swapping: p_mem says how often a
# response comes from memory and p_nt which stored item is reported
.mixture3p_nested_weights <- function(p_mem, p_nt, set_size) {
  list(
    logw = log(p_mem) + .mixture3p_swap_weights(p_nt, set_size),
    logw_guess = log1p(-p_mem)
  )
}

.dmixture3p_simple <- function(x, mu, kappa, thetat, thetant, set_size, nt, tau, nodes) {
  args <- .circmix_recycle(
    x = x, mu = mu, kappa = kappa, thetat = thetat, thetant = thetant, tau = tau
  )
  weights <- .mixture3p_softmax_weights(args$thetat, args$thetant, set_size)
  .circmix_vp_ld(
    .circmix_cos(args$x, args$mu, nt, set_size),
    weights$logw, weights$logw_guess, args$kappa, args$tau, nodes
  )
}

.dmixture3p_slot <- function(x, mu, kappa, K, p_nt, set_size, nt, tau, nodes) {
  args <- .circmix_recycle(
    x = x, mu = mu, kappa = kappa, K = K, p_nt = p_nt, tau = tau
  )
  weights <- .mixture3p_nested_weights(
    pmin(1, args$K / set_size), args$p_nt, set_size
  )
  .circmix_vp_ld(
    .circmix_cos(args$x, args$mu, nt, set_size),
    weights$logw, weights$logw_guess, args$kappa, args$tau, nodes
  )
}

# Which item is reported and how many slots it holds are independent, so the
# swap weights serve both slot counts and only the concentration differs.
.dmixture3p_slot_averaging <- function(x, mu, kappa, K, p_nt, set_size, nt, tau, nodes) {
  args <- .circmix_recycle(
    x = x, mu = mu, kappa = kappa, K = K, p_nt = p_nt, tau = tau
  )
  .circmix_slot_averaging_ld(
    .circmix_cos(args$x, args$mu, nt, set_size),
    .mixture3p_swap_weights(args$p_nt, set_size),
    args$K, set_size, args$kappa, args$tau, nodes
  )
}

.mixture3p_locations <- function(mu, nt, set_size) {
  locations <- matrix(mu, nrow = length(mu))
  if (set_size > 1) {
    locations <- cbind(locations, matrix(
      nt[seq_len(set_size - 1)],
      nrow = length(mu), ncol = set_size - 1, byrow = TRUE
    ))
  }
  locations
}

.rmixture3p <- function(mu, nt, set_size, weights, kappa, tau) {
  .rcircmix(
    .mixture3p_locations(mu, nt, set_size), weights$logw, weights$logw_guess,
    kappa, tau
  )
}

.rmixture3p_slot_averaging <- function(mu, nt, set_size, kappa, K, p_nt, tau) {
  args <- .circmix_recycle(mu = mu, kappa = kappa, K = K, p_nt = p_nt, tau = tau)
  .rcircmix_slot_averaging(
    .mixture3p_locations(args$mu, nt, set_size),
    .mixture3p_swap_weights(args$p_nt, set_size),
    args$K, set_size, args$kappa, args$tau
  )
}

#' @rdname mixture3p_dist
#' @export
pmixture3p <- function(q, mu = c(0, 2, -1.5), kappa = 5, p_mem = 0.6, p_nt = 0.2) {
  .NotYetImplemented()
}

#' @rdname mixture3p_dist
#' @export
qmixture3p <- function(p, mu = c(0, 2, -1.5), kappa = 5, p_mem = 0.6, p_nt = 0.2) {
  .NotYetImplemented()
}

#' @rdname mixture3p_dist
#' @export
rmixture3p <- function(n, mu = c(0, 2, -1.5), kappa = 5, p_mem = 0.6, p_nt = 0.2,
                       tau = 0) {
  .check_mixture3p_args(kappa, p_mem, p_nt, tau)

  set_size <- length(mu)
  .rmixture3p(
    rep_len(mu[1], n), mu[-1], set_size,
    .mixture3p_marginal_weights(p_mem, p_nt, set_size, n),
    rep_len(kappa, n), rep_len(tau, n)
  )
}

#' @title Distribution functions for the mixture3p change detection model
#'
#' @name mixture3p_cd_dist
#'
#' @description Density and random generation for the three-parameter mixture
#'   model applied to the single-probe change detection task, based on
#'   Lin & Oberauer (2022).
#'
#' @param response Binary vector (0 = "same", 1 = "change")
#' @param n Number of observations to generate
#' @param probe Probe value in radians, relative to the target
#' @param nt_features Numeric vector or matrix of non-target feature values in
#'   radians, relative to the target
#' @param lure_idx Numeric vector or matrix flagging active non-targets (1) and
#'   inactive ones (0). Defaults to all active.
#' @param kappa Concentration parameter of the von Mises distribution
#' @param thetat Mixture weight for retrieving the target
#' @param thetant Mixture weight for retrieving a non-target
#' @param criterion Decision criterion, called beta in Lin & Oberauer (2022).
#'   The response is "change" when the log-likelihood ratio exceeds
#'   `criterion`, so `criterion = 0` (the default) is the unbiased observer.
#' @param mu Location of the target component in radians
#' @param log Logical; if `TRUE`, return log probability.
#'
#' @details The mixture weights are on the log scale and normalised by softmax
#'   together with a fixed guessing weight of 0, matching the continuous
#'   reproduction model. Only the target component counts towards the decision
#'   process, which treats non-target retrievals and guesses alike as uniform
#'   (Lin & Oberauer, 2022, Eq. 5).
#'
#' @references Lin, H.Y., & Oberauer, K. (2022). An interference model for
#'   visual working memory: Applications to the change detection task.
#'   Cognitive Psychology, 133, 101463.
#'
#' @return `dmixture3p_cd` gives the likelihood of the binary response,
#'   `rmixture3p_cd` gives random binary responses.
#'
#' @keywords distribution
#' @export
dmixture3p_cd <- function(response, probe, nt_features, lure_idx = NULL,
                          kappa = 5, thetat = 1, thetant = 0, criterion = 0,
                          mu = 0, log = FALSE) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")

  obs <- .recycle_cd_args(
    response = response, probe = probe, kappa = kappa, thetat = thetat,
    thetant = thetant, criterion = criterion, mu = mu
  )
  stopif(
    !all(obs$response %in% c(0, 1)),
    "response must be binary (0 or 1)."
  )
  nt <- .prepare_cd_nt_inputs(nt_features, lure_idx, n = obs$n)

  p_same <- .mixture3p_cd_psame(obs, nt)
  loglik <- ifelse(obs$response == 1, log1p(-p_same), log(p_same))

  if (log) loglik else exp(loglik)
}

#' @rdname mixture3p_cd_dist
#' @export
rmixture3p_cd <- function(n, probe, nt_features, lure_idx = NULL, kappa = 5,
                          thetat = 1, thetant = 0, criterion = 0, mu = 0) {
  obs <- .recycle_cd_args(
    probe = probe, kappa = kappa, thetat = thetat, thetant = thetant,
    criterion = criterion, mu = mu
  )
  nt <- .prepare_cd_nt_inputs(nt_features, lure_idx, n = obs$n)
  stats::rbinom(n, size = 1, prob = 1 - .mixture3p_cd_psame(obs, nt))
}

.mixture3p_cd_psame <- function(obs, nt) {
  n_active <- rowSums(nt$lure_idx)
  w_target <- exp(obs$thetat)
  w_nt <- ifelse(n_active > 0, exp(obs$thetant), 0)
  z <- w_target + w_nt + 1

  half_width <- .cd_crit_angle(obs$kappa, obs$criterion, w_target / z)
  centre <- wrap(obs$probe)

  inside <- w_target * .cd_vm_arc_mass(centre, half_width, obs$kappa, obs$mu) +
    half_width / pi
  for (k in seq_len(ncol(nt$nt_features))) {
    active <- nt$lure_idx[, k] > 0.5
    if (!any(active)) next
    contrib <- (w_nt / pmax(n_active, 1)) *
      .cd_vm_arc_mass(centre, half_width, obs$kappa, nt$nt_features[, k])
    inside <- inside + ifelse(active, contrib, 0)
  }

  p_same <- inside / z
  p_same[half_width <= 0] <- 0
  p_same[half_width >= pi] <- 1
  pmin(pmax(p_same, .Machine$double.eps), 1 - .Machine$double.eps)
}

#' @title Distribution functions for the Interference Measurement Model (IMM)
#'
#' @description Density, distribution, and random generation functions for the
#'   interference measurement model with the location of `mu`, strength of cue-
#'   dependent activation `c`, strength of cue-independent activation `a`, the
#'   generalization gradient `s`, and the precision of memory representations
#'   `kappa`.
#'
#' @name IMMdist
#'
#' @param x Vector of observed responses
#' @param q Vector of quantiles
#' @param p Vector of probability
#' @param n Number of observations to generate data for
#' @param mu Vector of locations
#' @param dist Vector of distances of the item locations to the cued location
#' @param kappa Vector of precision values
#' @param c Vector of strengths for cue-dependent activation
#' @param a Vector of strengths for cue-independent activation
#' @param s Vector of generalization gradients
#' @param b Vector of baseline activation
#' @param tau Vector of scales for trial-to-trial variability in precision. The
#'   Fisher information `J` of a memory representation is drawn from
#'   `gamma(mean = J(kappa), scale = tau)`. `tau = 0`, the default, is constant
#'   precision. See [imm()].
#' @param vp_nodes Number of quadrature nodes used when `tau > 0`; must be an
#'   odd number of at least 41. See [mixture2p()].
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#'
#' @keywords distribution
#'
#' @references Oberauer, K., Stoneking, C., Wabersich, D., & Lin, H.-Y. (2017).
#'   Hierarchical Bayesian measurement models for continuous reproduction of
#'   visual features from working memory. Journal of Vision, 17(5), 11.
#'
#' @return `dimm` gives the density of the interference measurement model,
#'   `pimm` gives the cumulative distribution function of the interference
#'   measurement model, `qimm` gives the quantile function of the interference
#'   measurement model, and `rimm` gives the random generation function for the
#'   interference measurement model.
#'
#' @export
#'
#' @examples
#' # generate random samples from the imm and overlay the density
#' r <- rimm(10000,
#'   mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
#'   c = 5, a = 2, s = 2, b = 1, kappa = 4
#' )
#' x <- seq(-pi, pi, length.out = 10000)
#' d <- dimm(x,
#'   mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
#'   c = 5, a = 2, s = 2, b = 1, kappa = 4
#' )
#' hist(r, breaks = 60, freq = FALSE)
#' lines(x, d, type = "l", col = "red")
#'
dimm <- function(x, mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
                 c = 5, a = 2, b = 1, s = 2, kappa = 5, tau = 0,
                 vp_nodes = 41L, log = FALSE) {
  .check_imm_args(kappa, s, dist, tau, length(mu))

  n <- length(x)
  weights <- .imm_item_weights(
    rep_len(c, n), rep_len(a, n), rep_len(s, n), rep_len(b, n), dist
  )
  density <- .circmix_vp_ld(
    .circmix_cos(x, mu[1], mu[-1], length(mu)),
    weights$logw, weights$logw_guess,
    rep_len(kappa, n), rep_len(tau, n), vp_nodes
  )

  if (!log) {
    return(exp(density))
  }

  density
}

.check_imm_args <- function(kappa, s, dist, tau, n_items) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(
    n_items != length(dist),
    "The number of items does not match the distances provided from the cued location."
  )
  stopif(isTRUE(any(s < 0)), "s must be non-negative")
  stopif(isTRUE(any(dist < 0)), "all distances have to be positive.")
  stopif(isTRUE(any(tau < 0)), "tau must be non-negative")
}

.log_sum2 <- function(x, y) {
  pmax(x, y) + log1p(exp(-abs(x - y)))
}

# Activation of every item, including the target at distance zero, weighed
# against the background. Assembled on the log scale, which is the same
# quantity as c * exp(-s * d) + a without the intermediate exponentials.
.imm_item_weights <- function(c, a, s, b, dist) {
  n <- length(c)
  logw <- vapply(dist, function(d) .log_sum2(log(c) - s * d, log(a)), numeric(n))
  logw <- matrix(logw, nrow = n)
  total <- matrixStats::rowLogSumExps(cbind(logw, log(b)))
  list(logw = logw - total, logw_guess = log(b) - total)
}

# As .imm_item_weights(), but for the reduced versions and with the non-target
# distances padded to max_set_size - 1. "abc" has no distance gradient at all,
# and "bsc" no cue-independent activation.
.imm_log_weights <- function(c, a, s, b, set_size, dist, version) {
  n <- length(c)
  log_c <- log(c)
  log_a <- log(a)

  logw <- matrix(
    if (version == "bsc") log_c else .log_sum2(log_c, log_a),
    nrow = n
  )
  for (j in seq_len(set_size - 1)) {
    logw <- cbind(logw, switch(version,
      abc = log_a,
      bsc = log_c - s * dist[j],
      .log_sum2(log_c - s * dist[j], log_a)
    ))
  }

  total <- matrixStats::rowLogSumExps(cbind(logw, log(b)))
  list(logw = logw - total, logw_guess = log(b) - total)
}

.dimm_version <- function(x, mu, kappa, c, a, s, b, set_size, nt, dist, tau,
                          nodes, version) {
  args <- .circmix_recycle(
    x = x, mu = mu, kappa = kappa, c = c, a = a %||% 1, s = s %||% 0,
    b = b, tau = tau
  )
  weights <- .imm_log_weights(
    args$c, args$a, args$s, args$b, set_size, dist, version
  )
  .circmix_vp_ld(
    .circmix_cos(args$x, args$mu, nt, set_size),
    weights$logw, weights$logw_guess, args$kappa, args$tau, nodes
  )
}

.rimm_version <- function(mu, kappa, c, a, s, b, set_size, nt, dist, tau,
                          version) {
  args <- .circmix_recycle(
    mu = mu, kappa = kappa, c = c, a = a %||% 1, s = s %||% 0, b = b, tau = tau
  )
  n <- length(args$mu)
  weights <- .imm_log_weights(
    args$c, args$a, args$s, args$b, set_size, dist, version
  )

  locations <- matrix(args$mu, nrow = n)
  for (j in seq_len(set_size - 1)) {
    locations <- cbind(locations, nt[j])
  }
  .rcircmix(locations, weights$logw, weights$logw_guess, args$kappa, args$tau)
}

#' @rdname IMMdist
#' @export
pimm <- function(q, mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
                 c = 1, a = 0.2, b = 0, s = 2, kappa = 5) {
  .NotYetImplemented()
}

#' @rdname IMMdist
#' @export
qimm <- function(p, mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
                 c = 1, a = 0.2, b = 0, s = 2, kappa = 5) {
  .NotYetImplemented()
}

#' @rdname IMMdist
#' @export
rimm <- function(n, mu = c(0, 2, -1.5), dist = c(0, 0.5, 2),
                 c = 1, a = 0.2, b = 1, s = 2, kappa = 5, tau = 0) {
  .check_imm_args(kappa, s, dist, tau, length(mu))

  weights <- .imm_item_weights(
    rep_len(c, n), rep_len(a, n), rep_len(s, n), rep_len(b, n), dist
  )
  .rcircmix(
    matrix(mu, nrow = n, ncol = length(mu), byrow = TRUE),
    weights$logw, weights$logw_guess, rep_len(kappa, n), rep_len(tau, n)
  )
}

#' @title Distribution functions for the IMM change detection model
#'
#' @name imm_cd_dist
#'
#' @description Density and random generation for the interference measurement
#'   model applied to the single-probe change detection task, based on
#'   Lin & Oberauer (2022).
#'
#' @param response Binary vector (0 = "same", 1 = "change")
#' @param n Number of observations to generate
#' @param probe Probe value in radians, relative to the target
#' @param nt_features Numeric vector or matrix of non-target feature values in
#'   radians, relative to the target
#' @param nt_distances Numeric vector or matrix of non-negative distances
#'   between each non-target location and the probed location
#' @param lure_idx Numeric vector or matrix flagging active non-targets (1) and
#'   inactive ones (0). Defaults to all active.
#' @param kappa Concentration parameter of the von Mises distribution
#' @param c Context activation, on the natural scale
#' @param a General activation of memory items, on the natural scale
#' @param s Spatial similarity gradient, on the natural scale
#' @param criterion Decision criterion, called beta in Lin & Oberauer (2022).
#'   The response is "change" when the log-likelihood ratio exceeds
#'   `criterion`, so `criterion = 0` (the default) is the unbiased observer.
#' @param mu Location of the target component in radians
#' @param log Logical; if `TRUE`, return log probability.
#'
#' @details The retrieval distribution is the activation-weighted mixture of the
#'   continuous reproduction model: the target draws activation from both the
#'   context cue and the context-independent source, each non-target draws
#'   context activation attenuated over its distance from the probed location,
#'   and the background contributes a constant. The decision process treats
#'   everything but the target as uniform, and the target's mixture weight plays
#'   the role of P_s in Equation B.21 of Lin & Oberauer (2022).
#'
#' @references Lin, H.Y., & Oberauer, K. (2022). An interference model for
#'   visual working memory: Applications to the change detection task.
#'   Cognitive Psychology, 133, 101463.
#'
#' @return `dimm_cd` gives the likelihood of the binary response, `rimm_cd`
#'   gives random binary responses.
#'
#' @keywords distribution
#' @export
dimm_cd <- function(response, probe, nt_features, nt_distances,
                    lure_idx = NULL, kappa = 5, c = 5, a = 2, s = 2,
                    criterion = 0, mu = 0, log = FALSE) {
  stopif(isTRUE(any(kappa < 0)), "kappa must be non-negative")
  stopif(isTRUE(any(c < 0)), "c must be non-negative")
  stopif(isTRUE(any(a < 0)), "a must be non-negative")
  stopif(isTRUE(any(s < 0)), "s must be non-negative")

  obs <- .recycle_cd_args(
    response = response, probe = probe, kappa = kappa, c = c, a = a, s = s,
    criterion = criterion, mu = mu
  )
  stopif(
    !all(obs$response %in% c(0, 1)),
    "response must be binary (0 or 1)."
  )
  nt <- .prepare_cd_nt_inputs(nt_features, lure_idx, nt_distances, n = obs$n)

  p_same <- .imm_cd_psame(obs, nt)
  loglik <- ifelse(obs$response == 1, log1p(-p_same), log(p_same))

  if (log) loglik else exp(loglik)
}

#' @rdname imm_cd_dist
#' @export
rimm_cd <- function(n, probe, nt_features, nt_distances, lure_idx = NULL,
                    kappa = 5, c = 5, a = 2, s = 2, criterion = 0, mu = 0) {
  obs <- .recycle_cd_args(
    probe = probe, kappa = kappa, c = c, a = a, s = s, criterion = criterion,
    mu = mu
  )
  nt <- .prepare_cd_nt_inputs(nt_features, lure_idx, nt_distances, n = obs$n)
  stats::rbinom(n, size = 1, prob = 1 - .imm_cd_psame(obs, nt))
}

.imm_cd_psame <- function(obs, nt) {
  w_target <- obs$c + obs$a
  w_nt <- (obs$c * exp(-obs$s * nt$nt_distances) + obs$a) * nt$lure_idx
  z <- w_target + rowSums(w_nt) + 1

  half_width <- .cd_crit_angle(obs$kappa, obs$criterion, w_target / z)
  centre <- wrap(obs$probe)

  inside <- w_target * .cd_vm_arc_mass(centre, half_width, obs$kappa, obs$mu) +
    half_width / pi
  for (k in seq_len(ncol(nt$nt_features))) {
    inside <- inside + w_nt[, k] *
      .cd_vm_arc_mass(centre, half_width, obs$kappa, nt$nt_features[, k])
  }

  p_same <- inside / z
  p_same[half_width <= 0] <- 0
  p_same[half_width >= pi] <- 1
  pmin(pmax(p_same, .Machine$double.eps), 1 - .Machine$double.eps)
}

#' @title Distribution functions for the Memory Measurement Model (M3)
#'
#' @description Density and random generation functions for the memory
#'   measurement model. Please note that these functions are currently not
#'   vectorized.
#'
#' @name m3dist
#'
#' @param x Integer vector of length `K` where K is the number of response categories
#'   and each value is the number of observed responses per category
#' @param n Integer. Number of observations to generate data for
#' @param size The total number of observations in all categories
#' @param pars A named vector of parameters of the memory measurement model.
#'   Note: The fixed parameter `b` does not need to be provided - it will be
#'   automatically added from the model specification if missing.
#' @param m3_model A `bmmodel` object specifying the m3 model that densities or
#'   random samples should be generated for
#' @param act_funs A `bmmformula` object specifying the activation functions for
#'   the different response categories. This can be either:
#'   (1) Just the activation formulas (one for each response category), or
#'   (2) A full bmmformula including both activation formulas and other parameters.
#'   If a full formula is provided, only the formulas matching response categories
#'   will be extracted. The default will attempt to construct the standard
#'   activation functions for the "ss" and "cs" model version. For a custom m3
#'   model you need to specify the act_funs argument manually.
#' @param log Logical; if `TRUE` (default), values are returned on the log scale.
#' @param unpack Logical; if `TRUE` and `n = 1`, returns a named vector instead of
#'   a matrix. This allows automatic unpacking of response categories into separate
#'   columns when used with `dplyr::reframe()`. Default is `FALSE` for backward
#'   compatibility.
#' @param ... can be used to pass additional variables that are used in the
#'   activation functions, but not parameters of the model
#'
#' @keywords distribution
#'
#' @references Oberauer, K., & Lewandowsky, S. (2019). Simple measurement models
#'   for complex working-memory tasks. Psychological Review, 126(6), 880–932.
#'   https://doi.org/10.1037/rev0000159
#'
#' @return `dm3` gives the density of the memory measurement model, and `rm3`
#'   gives the random generation function for the memory measurement model.
#'
#' @examples
#' # Basic usage - b parameter is added automatically
#' model <- m3(
#'   resp_cats = c("corr", "other", "npl"),
#'   num_options = c(1, 4, 5),
#'   choice_rule = "simple",
#'   version = "ss"
#' )
#'
#' # No need to provide b parameter
#' dm3(x = c(20, 10, 10), pars = c(a = 1, c = 2), m3_model = model)
#' rm3(n = 10, size = 100, pars = c(a = 1, c = 2), m3_model = model)
#'
#' # Can also use full formula (activation formulas are extracted automatically)
#' full_formula <- bmf(
#'   corr ~ b + a + c,
#'   other ~ b + a,
#'   npl ~ b,
#'   a ~ 1,
#'   c ~ 1
#' )
#' rm3(
#'   n = 10, size = 100, pars = c(a = 1, c = 2),
#'   m3_model = model, act_funs = full_formula
#' )
#'
#' \dontrun{
#' # Use with dplyr::reframe() for automatic unpacking into columns
#' library(dplyr)
#' library(tibble)
#' param_grid <- expand.grid(a = c(0.5, 1, 1.5), c = c(1, 2, 3))
#' 
#' simulated_data <- param_grid |>
#'   rowwise() |>
#'   reframe(
#'     a = a,
#'     c = c,
#'     # unpack=TRUE returns named vector; wrap in as_tibble_row for auto-unpacking
#'     as_tibble_row(rm3(
#'       n = 1, size = 100, pars = c(a = a, c = c),
#'       m3_model = model, unpack = TRUE
#'     ))
#'   )
#' # Result has columns: a, c, corr, other, npl
#' }
#' @export
dm3 <- function(x, pars, m3_model, act_funs = NULL,
                log = TRUE, ...) {
  probs <- .compute_m3_probability_vector(pars, m3_model, act_funs, ...)
  dmultinom(x, prob = probs, log = log)
}

#' @rdname m3dist
#' @export
rm3 <- function(n, size, pars, m3_model, act_funs = NULL, unpack = FALSE,
                ...) {
  probs <- .compute_m3_probability_vector(pars, m3_model, act_funs, ...)
  result <- t(rmultinom(n, size = size, prob = probs))

  # If unpack=TRUE and n=1, return named vector for automatic unpacking
  if (unpack && n == 1) {
    result_vec <- as.vector(result[1, ])
    names(result_vec) <- colnames(result)
    return(result_vec)
  }

  result
}

.compute_m3_probability_vector <-
  function(pars, m3_model, act_funs = NULL, ...) {
    pars <- c(pars, unlist(list(...)))

    # If act_funs is NULL, construct default activation functions
    if (is.null(act_funs)) {
      act_funs <- construct_m3_act_funs(m3_model, warnings = FALSE)
    }

    # Extract activation functions if full formula is provided
    if (inherits(act_funs, "bmmformula")) {
      resp_cats <- m3_model$resp_vars$resp_cats
      # Keep only formulas that match response categories
      act_funs_filtered <- act_funs[names(act_funs) %in% resp_cats]
      stopif(
        length(act_funs_filtered) == 0,
        "No activation formulas found in the provided formula. Expected formulas for: {collapse_comma(resp_cats)}"
      )
      act_funs <- act_funs_filtered
    }

    stopif(
      is_try_error(try(act_funs, silent = TRUE)),
      'No activation functions for version "custom" provided.
      Please pass activation functions for the different response categories
      using the "act_funs" argument.'
    )

    # Get required parameters from activation functions
    required_pars <- rhs_vars(act_funs)

    # Add fixed b parameter if not provided
    if ("b" %in% required_pars && !("b" %in% names(pars))) {
      b_value <- m3_model$fixed_parameters$b
      if (!is.null(b_value)) {
        pars <- c(pars, b = b_value)
      }
    }

    stopif(
      !identical(sort(required_pars), sort(names(pars))),
      'The names or number of parameters used in the activation functions mismatch the names or number
      of parameters ("pars") and additional arguments (i.e. ...) passed to the function.
      Required parameters: {collapse_comma(required_pars)}
      Provided parameters: {collapse_comma(names(pars))}'
    )

    acts <- sapply(act_funs, function(pform) eval(pform[[length(pform)]], envir = as.list(pars)))

    num_options <- m3_model$other_vars$num_options
    choice_rule <- tolower(m3_model$other_vars$choice_rule)
    if (choice_rule == "softmax") acts <- exp(acts)
    acts <- acts * num_options
    acts / sum(acts)
  }


#' @title Distribution functions for Multinomial Processing Tree (MPT) models
#'
#' @description Density and random generation functions for multinomial
#'   processing tree models specified with [mpt()]. Please note that these
#'   functions are currently not vectorized.
#'
#' @name mptdist
#'
#' @param x Integer vector of length `K`, where `K` is the number of response
#'   categories, giving the number of observed responses per category. The
#'   order of the categories follows the branch names of the trees.
#' @param n Integer. Number of observations to generate data for.
#' @param size The total number of observations across all response categories.
#' @param pars A named vector or list with the values of all latent parameters
#'   appearing in the branch expressions of the selected tree, on the
#'   probability scale. Parameters of a simplex group must sum to 1.
#' @param mpt_model A `bmmodel` object created with [mpt()] specifying the
#'   model that densities or random samples should be generated for.
#' @param tree Character. For models with multiple trees, the name of the tree
#'   to compute probabilities for. Can be omitted for single-tree models.
#' @param covariates A named vector or list with the values of all covariates
#'   declared in the model that appear in the branch expressions of the
#'   selected tree.
#' @param log Logical; if `TRUE` (default), densities are returned on the log
#'   scale.
#' @param unpack Logical; if `TRUE` and `n = 1`, returns a named vector instead
#'   of a matrix. This allows automatic unpacking of response categories into
#'   separate columns when used with `dplyr::reframe()`. Default is `FALSE`.
#' @param ... can be used to pass additional values used in the branch
#'   expressions, as an alternative to the `covariates` argument.
#'
#' @note Unlike the densities of the circular models in this package (`dsdm()`,
#'   `dmixture2p()`, `dmixture3p()`, `dimm()`) and unlike [stats::dmultinom()],
#'   `dmpt()` returns the log density by default, matching [dm3()].
#'
#' @keywords distribution
#'
#' @references Batchelder, W. H., & Riefer, D. M. (1999). Theoretical and
#'   empirical review of multinomial process tree modeling. Psychonomic
#'   Bulletin & Review, 6(1), 57-86. https://doi.org/10.3758/BF03210812
#'
#' @return `dmpt` gives the multinomial density of a vector of response counts,
#'   and `rmpt` generates random response counts for the response categories.
#'
#' @examples
#' tree_old <- mpt_tree("old", list(
#'   old = "D + (1 - D) * g",
#'   new = "(1 - D) * (1 - g)"
#' ))
#' tree_new <- mpt_tree("new", list(
#'   old = "(1 - D) * g",
#'   new = "D + (1 - D) * (1 - g)"
#' ))
#' model <- mpt(list(tree_old, tree_new), tree_id = "item_type")
#'
#' dmpt(
#'   x = c(35, 15), pars = c(D = 0.7, g = 0.5),
#'   mpt_model = model, tree = "old"
#' )
#' rmpt(
#'   n = 10, size = 50, pars = c(D = 0.7, g = 0.5),
#'   mpt_model = model, tree = "new"
#' )
#' @export
dmpt <- function(x, pars, mpt_model, tree = NULL, covariates = NULL,
                 log = TRUE, ...) {
  probs <- .mpt_probability_vector(pars, mpt_model, tree, covariates, ...)
  dmultinom(x, prob = probs, log = log)
}

#' @rdname mptdist
#' @export
rmpt <- function(n, size, pars, mpt_model, tree = NULL, covariates = NULL,
                 unpack = FALSE, ...) {
  probs <- .mpt_probability_vector(pars, mpt_model, tree, covariates, ...)
  result <- t(rmultinom(n, size = size, prob = probs))
  colnames(result) <- names(probs)

  if (unpack && n == 1) {
    result_vec <- as.vector(result[1, ])
    names(result_vec) <- colnames(result)
    return(result_vec)
  }

  result
}

.mpt_probability_vector <- function(pars, mpt_model, tree = NULL,
                                    covariates = NULL, ...) {
  stopif(
    !inherits(mpt_model, "mpt"),
    "The mpt_model argument must be a bmmodel object created with mpt()."
  )
  trees <- mpt_model$trees
  if (is.null(tree)) {
    stopif(
      length(trees) > 1,
      "The model has multiple trees ({collapse_comma(names(trees))}).
      Please select one with the tree argument."
    )
    tree <- names(trees)[1]
  }
  stopif(
    !tree %in% names(trees),
    "Unknown tree '{tree}'. The model contains: {collapse_comma(names(trees))}"
  )
  values <- c(as.list(pars), as.list(covariates), list(...))
  required <- .mpt_expr_vars(trees[[tree]])
  stopif(
    !identical(sort(required), sort(names(values))),
    "The names or number of the provided values mismatch the symbols used in \\
    the branch expressions of tree '{tree}'.
    Required: {collapse_comma(required)}
    Provided: {collapse_comma(names(values))}"
  )

  par_values <- unlist(values[intersect(names(values), names(mpt_model$parameters))])
  stopif(
    any(par_values < 0 | par_values > 1),
    "All parameter values must be probabilities between 0 and 1."
  )

  probs <- .mpt_eval_branches(trees[[tree]], values)
  warnif(
    abs(sum(probs) - 1) > 1e-6,
    "The branch probabilities of tree '{tree}' sum to {signif(sum(probs), 6)} \\
    instead of 1 for the provided values. Check the parameter values (e.g., \\
    simplex constraints) and covariates."
  )

  resp_cats <- mpt_model$resp_vars$resp_cats
  full_probs <- setNames(numeric(length(resp_cats)), resp_cats)
  full_probs[names(probs)] <- probs
  full_probs
}


#' @title Distribution function for the Diffusion Decision Model (`ddm`)
#'
#' @description
#'   Density and random generation function for the Diffusion Decision Model.
#'
#' @name ddm_dist
#'
#' @param rt Vector of response times for which the density should be returned
#' @param response Vector of responses for which the density should be returned
#' @param n Number of random samples to generate
#' @param drift Drift rates of the ddm
#' @param bound Boundary separation of the ddm
#' @param ndt Non-decision time of the ddm
#' @param zr relative starting point of the ddm
#' @param log Logical, indicating if log-densities should be returned (default = TRUE)
#'
#' @keywords distribution
#'
#' @export
dddm <- function(rt, response, drift, bound, ndt, zr = 0.5, log = TRUE) {
  stopif(
    any(rt < 0),
    "Negative RTs are not allowed. Please check your rt variable."
  )

  if (!is.character(response)) {
    stopif(
      any(!response %in% c(0, 1)),
      "Invalid numeric responses. Numeric responses must be 0 (lower) or 1 (upper)."
    )
    response <- ifelse(response == 1, "upper", "lower")
  }

  stopif(
    any(!response %in% c("upper", "lower")),
    "Invalid responses. Pass a numeric vector with 0/1, or a character \\
    vector with 'upper' and 'lower'."
  )

  stopif(
    length(rt) != length(response),
    "Different number of RTs and responses passed to dddm. \\
    Please pass vectors of equal length."
  )

  # recycle rt/response to match parameter length for log_lik (one observation,
  # multiple posterior draws)
  max_len <- max(lengths(list(drift, bound, ndt, zr)))

  if (length(rt) == 1 && max_len > 1) {
    rt <- rep(rt, max_len)
    response <- rep(response, max_len)
  }

  out <- rtdists::ddiffusion(
    rt = rt,
    response = response,
    a = bound,
    v = drift,
    t0 = ndt,
    z = zr * bound
  )

  if (log) log(out) else out
}

#' @name ddm_dist
#' @export
rddm <- function(n, drift, bound, ndt, zr = 0.5) {
  max_len <- max(lengths(list(drift, bound, ndt, zr)))

  if (max_len > 1L) {
    if (!n %in% c(1, max_len)) {
      stop2("Can only sample exactly once for each condition.")
    }
    n <- max_len
  }

  sim_data <- rtdists::rdiffusion(n = n, a = bound, v = drift, t0 = ndt, z = zr * bound)
  sim_data$response <- ifelse(sim_data$response == "upper",1,0)
  sim_data
}

#' @title Distribution functions for the censored shifted Wald model (`cswald`)
#'
#' @name cswald_dist
#'
#' @description
#'   These functions provide the density, distribution, quantile, and random
#'   generation functions for the censored shifted Wald model: `cswald`.
#'   The random generation (`rcswald`) and distribution functions (`pcswald`,
#'   `qcswald`) use [rtdists::rdiffusion()], [rtdists::pdiffusion()], and
#'   [rtdists::qdiffusion()] internally for the `"crisk"` version, which is
#'   theoretically consistent since the censored shifted Wald model is an
#'   approximation to the Wiener diffusion model for tasks with high accuracy
#'   (few errors).
#'
#'   With `sndt > 0`, the `"crisk"` density gives the two accumulators
#'   independent non-decision-time draws, whereas the rtdists-based functions
#'   share one draw per trial, so `dcswald()` and `rcswald()` are not exact
#'   inverses for a biased `zr`; see the section on `sndt` in [cswald()].
#'
#' @param rt A vector of response times in seconds for which the likelihood
#'   should be evaluated
#' @param response A vector of responses coded numerically: 0 = lower response,
#'   1 = upper response
#' @param n The number of random samples that should be generated
#' @param drift The drift rate
#' @param bound The boundary separation
#' @param ndt The non-decision time
#' @param zr The relative starting point (proportion of boundary separation).
#'   Default is `0.5` (unbiased). Values must be between 0 and 1.
#' @param s The diffusion constant - the standard deviation of the noise in the
#'   evidence accumulation process. Default is `s = 1`
#' @param sndt The range of the trial-to-trial variability in the non-decision
#'   time. The non-decision time is uniformly distributed on
#'   `[ndt, ndt + sndt]`, so `ndt` is the *minimum* non-decision time and the
#'   mean non-decision time is `ndt + sndt/2`. Default is `sndt = 0` (no
#'   variability), which reproduces the standard censored shifted Wald model.
#'   Corresponds to the `st0` parameter of [rtdists::rdiffusion()]. (fast-dm
#'   uses the same name for a uniform of the same width but centers it on `t0`,
#'   so its `t0` is the mean rather than the minimum non-decision time.)
#' @param version A character string specifying the version of the `cswald` for
#'   which the likelihood should be returned. Available versions are "simple"
#'   and "crisk", the default is "simple."
#' @param log A single logical value indicating if log-likelihoods should be
#'   returned, the default is `TRUE`
#'
#' @return
#'   - `dcswald()` returns a numeric vector of (log-)likelihoods.
#'   - `rcswald()` returns a data.frame with columns `rt` (response times) and
#'     `response` (1 = upper, 0 = lower).
#'   - `pcswald()` returns a numeric vector of (log-)probabilities.
#'   - `qcswald()` returns a numeric vector of quantiles (response times).
#'
#' @seealso [rtdists::rdiffusion()], [rtdists::pdiffusion()],
#'   [rtdists::qdiffusion()] for the underlying functions
#'
#' @keywords distribution
#'
#' @examples
#' dat <- rcswald(n = 1000, drift = 2, bound = 1, ndt = 0.3)
#' head(dat)
#' hist(dat$rt)
#'
#' # with uniform trial-to-trial variability in the non-decision time: ndt is
#' # then the minimum, so the fastest responses no longer pin it
#' dat_var <- rcswald(n = 1000, drift = 2, bound = 1, ndt = 0.3, sndt = 0.15)
#' min(dat_var$rt) - min(dat$rt)
#' dcswald(0.5, 1, drift = 2, bound = 1, ndt = 0.3, sndt = 0.15)
#' @export
dcswald <- function(rt, response, drift, bound, ndt, zr = 0.5, s = 1, sndt = 0,
                    version = c("simple", "crisk"), log = TRUE) {
  validate_cswald_parameters(drift, bound, ndt, zr, s, sndt)
  version <- match.arg(version)

  stopif(
    any(rt - ndt <= 0),
    "Some reaction times are smaller than the non-decision time. \\
    You need to specify a non-decision time 'ndt' smaller than \\
    the shortest reaction time."
  )

  .dcswald(rt, response, drift, bound, ndt, zr, s, sndt, version, log)
}

# Fits made before sndt existed store a log_lik closure that calls .dcswald()
# without it; the default keeps those fits working
.dcswald <- function(rt, response, drift, bound, ndt, zr, s, sndt = 0, version, log) {
  rt_shifted <- rt - ndt

  if (version == "simple") {
    log_ll <- .pwald_sndt(rt_shifted, drift, bound, s, sndt)
    ll1 <- .dwald_sndt(rt_shifted, drift, bound, s, sndt)
  } else {
    log_ll <- .dwald_sndt(rt_shifted, -drift, bound * zr, s, sndt) +
      .pwald_sndt(rt_shifted, drift, bound - bound * zr, s, sndt)
    ll1 <- .dwald_sndt(rt_shifted, drift, bound - bound * zr, s, sndt) +
      .pwald_sndt(rt_shifted, -drift, bound * zr, s, sndt)
  }

  log_ll[response == 1] <- ll1[response == 1]

  if (log) log_ll else exp(log_ll)
}

#' @rdname cswald_dist
#' @export
rcswald <- function(n, drift, bound, ndt, zr = 0.5, s = 1, sndt = 0) {
  validate_cswald_parameters(drift, bound, ndt, zr, s, sndt)
  .rcswald(n, drift, bound, ndt, zr, s, sndt)
}

.rcswald <- function(n, drift, bound, ndt, zr, s, sndt = 0) {
  out <- rtdists::rdiffusion(
    n = n, a = bound, v = drift, t0 = ndt, z = zr * bound, s = s, st0 = sndt
  )
  data.frame(rt = out$rt, response = as.numeric(out$response == "upper"))
}

#' @rdname cswald_dist
#' @param q A vector of quantiles (response times) at which to evaluate the CDF
#' @param lower.tail Logical; if `TRUE` (default), probabilities are P(RT <= q),
#'   otherwise P(RT > q)
#' @param log.p Logical; if `TRUE`, probabilities are returned on the log scale.
#'   Default is `FALSE`
#' @details
#'   **Cumulative Distribution Function (`pcswald`)**
#'
#'   For the `"simple"` version, the CDF is only defined for `response = 1`
#'   (correct responses), as errors are treated as censored observations. The
#'   CDF returns the probability that a correct response occurs by time `q`.
#'   For `response = 0`, `NA` is returned with a warning.
#'
#'   For the `"crisk"` version (competing risks), the CDF computes the defective
#'   cumulative distribution P(RT <= q, response = r), which is the probability
#'   of responding with the specified response by time `q`. This uses
#'
#'   [rtdists::pdiffusion()] internally for accurate computation.
#'
#'   **Quantile Function (`qcswald`)**
#'
#'   The quantile function returns the response time `q` such that
#'   P(RT <= q) = p. Similar to the CDF, for the `"simple"` version this is only

#'   defined for `response = 1`. For the `"crisk"` version, this uses
#'   [rtdists::qdiffusion()] internally.
#' @export
pcswald <- function(q, response, drift, bound, ndt, zr = 0.5, s = 1, sndt = 0,
                    version = "simple", lower.tail = TRUE, log.p = FALSE) {
  validate_cswald_parameters(drift, bound, ndt, zr, s, sndt)
  q_shifted <- q - ndt
  p <- numeric(length(q))

  if (version == "simple") {
    warnif(
      any(response == 0),
      "CDF for response=0 is not well-defined in the 'simple' version. \\
        The simple version treats errors as censored observations. \\
        Returning NA for these values."
    )

    idx1 <- response == 1 & q_shifted > 0
    if (any(idx1)) {
      p[idx1] <- exp(.pwald_sndt(q_shifted, drift, bound, s, sndt,
        lower.tail = TRUE
      ))[idx1]
    }

    p[response == 0] <- NA
  } else if (version == "crisk") {
    idx_valid <- q_shifted > 0
    if (any(idx_valid)) {
      p[idx_valid] <- rtdists::pdiffusion(
        q,
        response = ifelse(response == 1, "upper", "lower"),
        a = bound,
        v = drift,
        t0 = ndt,
        z = zr * bound,
        s = s,
        st0 = sndt
      )[idx_valid]
    }
  } else {
    stop2(
      "The version you specified is not valid. ",
      "Please choose between version = \"simple\" or \"crisk\"."
    )
  }

  if (!lower.tail) {
    p <- 1 - p
  }

  if (log.p) {
    p <- log(p)
  }

  p
}

#' @rdname cswald_dist
#' @param p A vector of probabilities for which to compute quantiles
#' @export
qcswald <- function(p, response, drift, bound, ndt, zr = 0.5, s = 1, sndt = 0,
                    version = "simple", lower.tail = TRUE, log.p = FALSE) {
  validate_cswald_parameters(drift, bound, ndt, zr, s, sndt)

  if (log.p) {
    p <- exp(p)
  }

  if (!lower.tail) {
    p <- 1 - p
  }

  stopif(any(p < 0 | p > 1, na.rm = TRUE), "Probabilities must be between 0 and 1.")
  n <- length(p)
  ndt <- rep(ndt, length.out = n)
  drift <- rep(drift, length.out = n)
  bound <- rep(bound, length.out = n)
  s <- rep(s, length.out = n)
  sndt <- rep(sndt, length.out = n)
  response <- rep(response, length.out = n)
  q <- ndt # default


  if (version == "simple") {
    warnif(
      any(response == 0),
      "Quantile for response=0 is not well-defined in the 'simple' version. \\
      The simple version treats errors as censored observations. \\
      Returning NA for these values."
    )

    q[p >= 1] <- Inf
    # adaptive upper bound based on expected RT (mean of Wald ~ bound/drift)
    # use 20x the expected RT as upper bound, with minimum of 10 seconds
    expected_rt <- bound / max(abs(drift), 0.01)
    upper_bound <- ndt + sndt + max(10, 20 * expected_rt)

    idx1 <- which(response == 1)
    for (i in idx1) {
      q[i] <- stats::uniroot(
        function(x) {
          exp(.pwald_sndt(x - ndt[i], drift[i], bound[i], s[i], sndt[i],
            lower.tail = TRUE
          )) - p[i]
        },
        interval = c(ndt[i] + 1e-10, upper_bound[i]),
        extendInt = "upX"
      )$root
    }

    q[response == 0] <- NA
  } else if (version == "crisk") {
    q <- rtdists::qdiffusion(
      p,
      response = ifelse(response == 1, "upper", "lower"),
      a = bound,
      v = drift,
      t0 = ndt,
      z = zr * bound,
      s = s,
      st0 = sndt
    )
  } else {
    stop2(
      "The version you specified is not valid. ",
      "Please choose between version = \"simple\" or \"crisk\"."
    )
  }

  q
}

validate_cswald_parameters <- function(drift, bound, ndt, zr, s, sndt = 0) {
  stopif(
    any(bound <= 0),
    "Values for the boundary separation 'bound' must be positive."
  )
  stopif(
    any(ndt <= 0),
    "Values for the non-decision time 'ndt' must be positive."
  )
  stopif(
    any(zr <= 0) || any(zr >= 1),
    "Values for the relative starting point 'zr' must be between 0 and 1"
  )
  stopif(
    any(s <= 0),
    "Values for diffusion constant 's' must be positive."
  )
  stopif(
    any(sndt < 0),
    "Values for the non-decision time variability 'sndt' must be non-negative."
  )
}


.dwald <- function(rt, drift, bound, s, log = TRUE) {
  n <- max(length(rt), length(drift), length(bound), length(s))
  rt <- rep_len(rt, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)

  # zero density before the accumulation can finish (rt is the already
  # shifted decision time here), mirroring Stan's swald_lpdf
  log_d <- rep(-Inf, n)
  pos <- rt > 0
  log_d[pos] <- log(bound[pos]) - 0.5 * log(2 * pi * rt[pos]^3) - log(s[pos]) -
    (bound[pos] - drift[pos] * rt[pos])^2 / (2 * s[pos]^2 * rt[pos])
  if (log) log_d else exp(log_d)
}

# sndt below this is a point mass at ndt for every purpose the likelihood has;
# the convolution is continuous there, so the plain Wald forms take over
.sndt_min <- 1e-8

# a difference of two similar numbers that falls below this fraction of them has
# lost half of its 16-digit mantissa; what remains is noise, not a small number
.cancellation_tol <- 1e-8

# |drift| below this multiple of s^2 / bound is treated as the exact zero-drift
# limit, where bound / drift would otherwise diverge against a vanishing bracket
.zero_drift_tol <- 1e-6

# Stable log-space helpers mirroring the Stan functions of the same name. The
# naive forms log(1 - exp(x)) and log(exp(a) - exp(b)) cancel catastrophically
# near their boundaries, returning NaN/-Inf where the stable forms stay finite.
log1m_exp <- function(x) {
  ifelse(x > -log(2), log(-expm1(x)), log1p(-exp(x)))
}

# returns -Inf instead of NaN when rounding makes b >= a, so one underflowing
# survivor cannot poison a whole vector of log-likelihoods
log_diff_exp <- function(a, b) {
  out <- a + log1m_exp(pmin(b - a, 0))
  out[b >= a] <- -Inf
  out
}

.logsumexp2 <- function(a, b) {
  m <- pmax(a, b)
  m + log(exp(a - m) + exp(b - m))
}

.logdiffexp <- function(a, b) {
  out <- rep(-Inf, length(a))
  ok <- is.finite(a) & (a > b)
  out[ok] <- a[ok] + log1p(-exp(b[ok] - a[ok]))
  out
}

.log_normal_cdf_diff <- function(lower, upper) {
  out <- rep(-Inf, length(lower))
  valid <- upper > lower
  if (!any(valid)) {
    return(out)
  }

  lower_v <- lower[valid]
  upper_v <- upper[valid]
  lower_pos <- lower_v >= 0
  upper_neg <- upper_v <= 0
  mixed <- !(lower_pos | upper_neg)
  valid_idx <- which(valid)

  if (any(lower_pos)) {
    idx <- valid_idx[lower_pos]
    out[idx] <- .logdiffexp(
      stats::pnorm(lower_v[lower_pos], lower.tail = FALSE, log.p = TRUE),
      stats::pnorm(upper_v[lower_pos], lower.tail = FALSE, log.p = TRUE)
    )
  }
  if (any(upper_neg)) {
    idx <- valid_idx[upper_neg]
    out[idx] <- .logdiffexp(
      stats::pnorm(upper_v[upper_neg], log.p = TRUE),
      stats::pnorm(lower_v[upper_neg], log.p = TRUE)
    )
  }
  if (any(mixed)) {
    idx <- valid_idx[mixed]
    out[idx] <- log(
      stats::pnorm(upper_v[mixed]) - stats::pnorm(lower_v[mixed])
    )
  }

  out
}

# count * log_prob, treating a zero count as contributing nothing even when the
# log probability is -Inf. The R counterpart of the `if (y > 0)` guards Stan
# likelihoods use to keep 0 * -Inf from becoming NaN. Both arguments are
# recycled first because ifelse() returns the length of its test, which would
# otherwise collapse a vector of posterior draws to a scalar count's length.
times_nonzero <- function(count, log_prob) {
  n <- max(length(count), length(log_prob))
  count <- rep_len(count, n)
  ifelse(count == 0, 0, count * rep_len(log_prob, n))
}

.pwald <- function(rt, drift, bound, s, lower.tail = TRUE, log.p = TRUE) {
  n <- max(length(rt), length(drift), length(bound), length(s))
  rt <- rep_len(rt, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)

  # before the accumulation can finish the CDF is 0 (survival 1),
  # mirroring Stan's swald_lccdf
  log_p <- rep(if (lower.tail) -Inf else 0, n)
  pos <- rt > 0

  if (any(pos)) {
    z1 <- (drift[pos] * rt[pos] - bound[pos]) / (s[pos] * sqrt(rt[pos]))
    z2 <- -(drift[pos] * rt[pos] + bound[pos]) / (s[pos] * sqrt(rt[pos]))
    a2 <- (2 * drift[pos] * bound[pos]) / (s[pos]^2) + stats::pnorm(z2, log.p = TRUE)

    if (lower.tail) {
      a1 <- stats::pnorm(z1, log.p = TRUE)
      log_p[pos] <- pmax(a1, a2) + log1p(exp(-abs(a1 - a2)))
    } else {
      # log-survival via log_diff_exp mirrors Stan's swald_lccdf, staying finite
      # in the upper tail where log(1 - exp(cdf)) would cancel to NaN/-Inf
      log_p[pos] <- log_diff_exp(stats::pnorm(z1, lower.tail = FALSE, log.p = TRUE), a2)
    }
  }

  if (log.p) log_p else exp(log_p)
}

# Integrated tail probabilities of the (possibly defective) Wald, both built from
# the partial expectation M1(x) = int_0^x u f_W(u) du:
#   lower.tail = FALSE: G(x) = int_0^x S_W(u) du = x * S_W(x) + M1(x)
#   lower.tail = TRUE:  H(x) = int_0^x F_W(u) du = x * F_W(x) - M1(x)
# Both are extended below zero by their limits (G(x) = x, H(x) = 0). H is formed
# directly rather than as x - G, which would cancel wherever F_W(x) is small.
.gwald <- function(x, drift, bound, s, lower.tail = FALSE) {
  n <- max(length(x), length(drift), length(bound), length(s))
  x <- rep_len(x, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)

  out <- if (lower.tail) rep(0, n) else x
  pos <- x > 0
  if (any(pos)) {
    xp <- x[pos]
    dp <- drift[pos]
    bp <- bound[pos]
    sp <- s[pos]
    sqrt_x <- sqrt(xp)
    z1 <- (dp * xp - bp) / (sp * sqrt_x)
    z2 <- -(dp * xp + bp) / (sp * sqrt_x)
    m1 <- (bp / dp) *
      (stats::pnorm(z1) - exp(2 * dp * bp / sp^2 + stats::pnorm(z2, log.p = TRUE)))

    # mu = bound/drift diverges as drift -> 0 while the Phi-bracket vanishes;
    # switch to the exact drift = 0 limit to avoid the 0 * Inf cancellation
    tiny <- abs(dp) < .zero_drift_tol * sp^2 / bp
    if (any(tiny)) {
      w <- bp[tiny] / (sp[tiny] * sqrt_x[tiny])
      m1[tiny] <- 2 * bp[tiny] * (sqrt_x[tiny] * stats::dnorm(w) / sp[tiny] -
        (bp[tiny] / sp[tiny]^2) * stats::pnorm(-w))
    }

    tail_prob <- .pwald(xp, dp, bp, sp, lower.tail = lower.tail, log.p = FALSE)
    out[pos] <- if (lower.tail) xp * tail_prob - m1 else xp * tail_prob + m1
  }
  out
}

# log density of the Wald whose shift is smeared over Uniform(0, sndt):
# f(x) = [S_W(x - sndt) - S_W(x)] / sndt (Miller et al., 2017, Eq. 6), where
# x is the onset-shifted time rt - ndt. Entries with sndt below .sndt_min use the
# plain Wald density (the convolution is continuous at sndt = 0); negative
# sndt yields -Inf so the brms log_lik path rejects rather than errors.
.dwald_sndt <- function(x, drift, bound, s, sndt) {
  n <- max(length(x), length(drift), length(bound), length(s), length(sndt))
  x <- rep_len(x, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)
  sndt <- rep_len(sndt, n)

  out <- rep(-Inf, n)
  novar <- sndt >= 0 & sndt < .sndt_min
  conv <- sndt >= .sndt_min
  out[novar] <- .dwald(x[novar], drift[novar], bound[novar], s[novar], log = TRUE)
  if (any(conv)) {
    xc <- x[conv]
    dc <- drift[conv]
    bc <- bound[conv]
    sc <- s[conv]
    snc <- sndt[conv]
    ld <- rep(-Inf, length(xc))

    # strip 0 < x <= sndt: the earlier survivor is exactly 1, so the density is
    # F_W(x) / sndt; the log-CDF stays finite where log(1 - S) would underflow
    strip <- xc > 0 & xc <= snc
    ld[strip] <- .pwald(xc[strip], dc[strip], bc[strip], sc[strip],
      lower.tail = TRUE, log.p = TRUE
    ) - log(snc[strip])

    interior <- xc > snc
    if (any(interior)) {
      ls_lo <- .pwald(xc[interior] - snc[interior], dc[interior], bc[interior],
        sc[interior],
        lower.tail = FALSE, log.p = TRUE
      )
      ls_hi <- .pwald(xc[interior], dc[interior], bc[interior], sc[interior],
        lower.tail = FALSE, log.p = TRUE
      )
      # for defective (negative-drift) accumulators both survivors converge to
      # the same constant in the deep tail and their difference cancels; the
      # midpoint rule (second order in sndt) is stable there
      fallback <- (ls_lo - ls_hi) < .cancellation_tol
      li <- rep(-Inf, sum(interior))
      li[!fallback] <- log_diff_exp(ls_lo[!fallback], ls_hi[!fallback]) -
        log(snc[interior][!fallback])
      li[fallback] <- .dwald(
        xc[interior][fallback] - snc[interior][fallback] / 2,
        dc[interior][fallback], bc[interior][fallback], sc[interior][fallback],
        log = TRUE
      )
      ld[interior] <- li
    }
    out[conv] <- ld
  }
  out
}

# log tail probability of the Wald + Uniform(0, sndt) shift, as a difference
# quotient of the integrated tails from .gwald():
#   S_conv(x) = [G(x) - G(x - sndt)] / sndt      (lower.tail = FALSE)
#   F_conv(x) = [H(x) - H(x - sndt)] / sndt      (lower.tail = TRUE)
# Each difference cancels in its own far tail. Once it drops below
# .cancellation_tol of its terms (a relative guard, as in .dwald_sndt), the same
# integral is recovered by Simpson quadrature in log space, whose terms are all
# positive and so cannot cancel.
.pwald_sndt <- function(x, drift, bound, s, sndt, lower.tail = FALSE) {
  n <- max(length(x), length(drift), length(bound), length(s), length(sndt))
  x <- rep_len(x, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)
  sndt <- rep_len(sndt, n)

  out <- rep(-Inf, n)
  novar <- sndt >= 0 & sndt < .sndt_min
  conv <- sndt >= .sndt_min
  out[novar] <- .pwald(x[novar], drift[novar], bound[novar], s[novar],
    lower.tail = lower.tail, log.p = TRUE
  )
  if (any(conv)) {
    xc <- x[conv]
    dc <- drift[conv]
    bc <- bound[conv]
    sc <- s[conv]
    snc <- sndt[conv]

    g_hi <- .gwald(xc, dc, bc, sc, lower.tail = lower.tail)
    g_lo <- .gwald(xc - snc, dc, bc, sc, lower.tail = lower.tail)
    delta <- g_hi - g_lo

    fallback <- delta <= .cancellation_tol * pmax(abs(g_hi), abs(g_lo))
    lp <- rep(-Inf, length(xc))
    lp[!fallback] <- log(delta[!fallback] / snc[!fallback])
    if (any(fallback)) {
      lp[fallback] <- .simpson_log_mean(
        xc[fallback], dc[fallback], bc[fallback], sc[fallback], snc[fallback],
        lower.tail = lower.tail
      )
    }
    out[conv] <- lp
  }
  out
}

# log of (1/sndt) * int_{x-sndt}^{x} P(u) du by composite Simpson on four
# intervals, evaluated in log space
.simpson_log_mean <- function(x, drift, bound, s, sndt, lower.tail) {
  weights <- log(c(1, 4, 2, 4, 1) / 12)
  nodes <- vapply(0:4, function(k) {
    .pwald(x - sndt + k * sndt / 4, drift, bound, s,
      lower.tail = lower.tail, log.p = TRUE
    ) + weights[k + 1]
  }, numeric(length(x)))
  if (length(x) == 1) nodes <- matrix(nodes, nrow = 1)

  peak <- do.call(pmax, as.data.frame(nodes))
  peak + log(rowSums(exp(nodes - peak)))
}


############################################################################# !
# Log-Normal Race (LNR) distributions                                    ####
############################################################################# !

#' @title Distribution functions for the Log-Normal Race Model (LNR)
#'
#' @description Density, random generation, and cumulative distribution
#'   functions for the Log-Normal Race Model. The LNR (Rouder et al., 2015) is
#'   a K-accumulator race model where each accumulator's finishing time follows
#'   a lognormal distribution. The first accumulator to finish determines both
#'   the response and the response time.
#'
#' @name lnr_dist
#'
#' @param rt Numeric vector of response times in seconds.
#' @param response Integer vector of responses (1:K, where K is the number of
#'   alternatives).
#' @param m Numeric vector of meanlog parameters (one per accumulator).
#' @param s Numeric vector of sdlog parameters (one per accumulator, or a
#'   single value shared across all accumulators).
#' @param ndt Non-decision time in seconds.
#' @param n Number of samples to generate.
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#' @param q Numeric vector of quantiles (response times).
#' @param lower.tail Logical; if `TRUE` (default), probabilities are P(X <= x).
#' @param log.p Logical; if `TRUE`, probabilities are given as log(p).
#'
#' @param p Numeric vector of probabilities.
#'
#' @return
#'   - `dlnr()` returns a numeric vector of (log-)densities.
#'   - `rlnr()` returns a data.frame with columns `rt` and `response`.
#'   - `plnr()` returns a numeric vector of (log-)probabilities.
#'   - `qlnr()` returns a numeric vector of quantiles (response times).
#'
#' @references
#' Rouder, J. N., Province, J. M., Morey, R. D., Gomez, P., & Heathcote, A.
#'   (2015). The Lognormal Race: A Cognitive-Process Model of Choice and Latency
#'   with Desirable Psychometric Properties. Psychometrika, 80(2), 491-513.
#'
#' @keywords distribution
#'
#' @examples
#' dat <- rlnr(n = 1000, m = c(-1, 0), s = c(1, 1), ndt = 0.2)
#' head(dat)
#' hist(dat$rt)
#' @export
dlnr <- function(rt, response, m, s, ndt, log = FALSE) {
  validate_lnr_parameters(s, ndt)
  stopif(
    !is.numeric(response) || anyNA(response),
    "response must contain integers in 1:{length(m)}."
  )
  stopif(
    any(response < 1) || any(response > length(m)) ||
      any(response != round(response)),
    "response must contain integers in 1:{length(m)}."
  )
  stopif(
    any(rt - ndt <= 0),
    "Some reaction times are smaller than the non-decision time. \\
    You need to specify a non-decision time 'ndt' smaller than \\
    the shortest reaction time."
  )
  .dlnr(rt, response, m, s, ndt, log)
}

.dlnr <- function(rt, response, m, s, ndt, log) {
  K <- length(m)
  if (length(s) == 1) s <- rep(s, K)
  t <- rt - ndt

  log_lik <- stats::dlnorm(t, meanlog = m[response], sdlog = s[response],
                           log = TRUE)

  for (j in seq_len(K)) {
    is_loser <- (j != response)
    if (!any(is_loser)) next
    log_lik[is_loser] <- log_lik[is_loser] +
      stats::plnorm(t[is_loser], meanlog = m[j], sdlog = s[j],
                    lower.tail = FALSE, log.p = TRUE)
  }

  if (log) log_lik else exp(log_lik)
}

#' @rdname lnr_dist
#' @export
rlnr <- function(n, m, s, ndt) {
  validate_lnr_parameters(s, ndt)
  .rlnr(n, m, s, ndt)
}

.rlnr <- function(n, m, s, ndt) {
  K <- length(m)
  if (length(s) == 1) s <- rep(s, K)
  ft <- matrix(stats::rlnorm(n * K, meanlog = rep(m, each = n),
                              sdlog = rep(s, each = n)), nrow = n, ncol = K)
  winner <- apply(ft, 1, which.min)
  data.frame(rt = apply(ft, 1, min) + ndt, response = winner)
}

#' @rdname lnr_dist
#' @export
plnr <- function(q, response, m, s, ndt, lower.tail = TRUE, log.p = FALSE) {
  validate_lnr_parameters(s, ndt)
  K <- length(m)
  if (length(s) == 1) s <- rep(s, K)
  t <- q - ndt

  # no closed form for response-specific CDF; marginal CDF has one
  if (missing(response)) {
    log_surv <- numeric(length(t))
    for (j in seq_len(K)) {
      log_surv <- log_surv + stats::plnorm(t, meanlog = m[j], sdlog = s[j],
                                            lower.tail = FALSE, log.p = TRUE)
    }
    log_p <- log1p(-exp(log_surv))
  } else {
    stop2("Response-specific CDF for the LNR is not yet implemented. \\
           Omit the 'response' argument to get the marginal RT CDF.")
  }

  if (!lower.tail) log_p <- log1p(-exp(log_p))
  if (log.p) log_p else exp(log_p)
}

#' @rdname lnr_dist
#' @export
qlnr <- function(p, m, s, ndt, lower.tail = TRUE, log.p = FALSE) {
  validate_lnr_parameters(s, ndt)
  K <- length(m)
  if (length(s) == 1) s <- rep(s, K)
  if (log.p) p <- exp(p)
  if (!lower.tail) p <- 1 - p

  vapply(p, function(pi) {
    if (pi <= 0) return(ndt)
    if (pi >= 1) return(Inf)
    cdf_fn <- function(q) {
      t <- q - ndt
      if (t <= 0) return(-pi)
      log_surv <- sum(stats::plnorm(t, meanlog = m, sdlog = s,
                                     lower.tail = FALSE, log.p = TRUE))
      (1 - exp(log_surv)) - pi
    }
    upper <- ndt + stats::qlnorm(0.999, meanlog = max(m), sdlog = max(s))
    while (cdf_fn(upper) < 0) {
      upper <- ndt + 2 * (upper - ndt)
    }
    stats::uniroot(cdf_fn, interval = c(ndt + 1e-10, upper),
                   tol = 1e-8)$root
  }, numeric(1))
}

validate_lnr_parameters <- function(s, ndt) {
  stopif(
    any(!is.finite(s)) || any(s <= 0),
    "s (sdlog) must be finite and positive."
  )
  stopif(
    any(!is.finite(ndt)) || any(ndt < 0),
    "ndt (non-decision time) must be finite and non-negative."
  )
}


#' @title Distribution functions for the EZ-Diffusion Model (ezdm)
#'
#' @description Density and random generation functions for the EZ-Diffusion
#'   Model. The model operates on aggregated data: mean
#'   reaction time, variance of reaction time, and number of responses to the
#'   upper boundary.
#'
#' @name ezdm_dist
#'
#' @param mean_rt Observed mean reaction time(s) in seconds. For version
#'   "3par", a numeric vector or single value. For version "4par", either a vector
#'   of length 2 (c(mean_rt_upper, mean_rt_lower)) for single observation, or a matrix with 2
#'   columns for multiple observations.
#' @param var_rt Observed variance of reaction times in seconds^2. For version
#'   "3par", a numeric vector or single value. For version "4par", either a vector
#'   of length 2 (c(var_rt_upper, var_rt_lower)) for single observation, or a matrix with 2
#'   columns for multiple observations.
#' @param n_upper Number of responses to the upper boundary
#' @param n_trials Total number of trials
#' @param drift Drift rate (evidence accumulation rate; can be positive or negative
#'   for below-chance performance).
#' @param bound Boundary separation (distance between decision thresholds).
#' @param ndt Non-decision time (seconds).
#' @param zr Relative starting point (0 to 1). Only used for version "4par".
#' @param s Diffusion constant (standard deviation of noise), default = 1.
#' @param version Character; either "3par" (default) or "4par"
#' @param n Number of samples to generate
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#'
#' @keywords distribution
#'
#' @references
#' Wagenmakers, E.-J., Van Der Maas, H. L. J., & Grasman, R. P. P. P. (2007).
#'   An EZ-diffusion model for response time and accuracy. Psychonomic Bulletin
#'   & Review, 14(1), 3-22.
#'
#' Chávez De la Peña, A. F., & Vandekerckhove, J. (2025). An EZ Bayesian
#'   hierarchical drift diffusion model for response time and accuracy.
#'   Psychonomic Bulletin & Review.
#'
#' @return `dezdm` gives the log-density of the observed summary statistics
#'   under the EZDM, and `rezdm` generates random summary statistics from the
#'   implied sampling distributions.
#'
#' @export
#'
#' @examples
#' # 3-parameter version (single observation)
#' dezdm(
#'   mean_rt = 0.5, var_rt = 0.02, n_upper = 80, n_trials = 100,
#'   drift = 2, bound = 1.5, ndt = 0.3
#' )
#'
#' # 3-parameter version (vectorized)
#' dezdm(
#'   mean_rt = c(0.5, 0.55), var_rt = c(0.02, 0.025),
#'   n_upper = c(80, 75), n_trials = c(100, 100),
#'   drift = 2, bound = 1.5, ndt = 0.3
#' )
#'
#' # 4-parameter version (single observation)
#' dezdm(
#'   mean_rt = c(0.45, 0.55), var_rt = c(0.018, 0.025),
#'   n_upper = 80, n_trials = 100,
#'   drift = 2, bound = 1.5, ndt = 0.3, zr = 0.55, version = "4par"
#' )
#'
#' # generate random summary statistics
#' rezdm(n = 100, n_trials = 100, drift = 2, bound = 1.5, ndt = 0.3)
#' rezdm(
#'   n = 100, n_trials = 100, drift = 2, bound = 1.5, ndt = 0.3,
#'   zr = 0.55, version = "4par"
#' )
#'
dezdm <- function(mean_rt, var_rt, n_upper, n_trials,
                  drift, bound, ndt, zr = 0.5, s = 1,
                  version = c("3par", "4par"), log = TRUE) {
  version <- match.arg(version)

  stopif(isTRUE(any(bound <= 0)), "bound must be positive")
  stopif(isTRUE(any(ndt <= 0)), "ndt must be positive")
  stopif(isTRUE(any(s <= 0)), "s must be positive")
  stopif(isTRUE(any(n_trials <= 2)), "n_trials must be larger than 2")
  stopif(isTRUE(any(n_upper < 0)), "n_upper cannot be negative")
  stopif(isTRUE(any(n_upper > n_trials)), "n_upper cannot exceed n_trials")

  if (version == "4par") {
    stopif(isTRUE(any(zr <= 0 | zr >= 1)), "zr must be between 0 and 1")
    if (!is.matrix(mean_rt)) {
      stopif(
        length(mean_rt) != 2 || length(var_rt) != 2,
        "mean_rt and var_rt must be length 2 or matrices with 2 cols"
      )
    } else {
      stopif(ncol(mean_rt) != 2, "mean_rt matrix must have 2 columns")
      stopif(ncol(var_rt) != 2, "var_rt matrix must have 2 columns")
    }
    ll <- .dezdm_4par(
      mean_rt, var_rt, n_upper, n_trials,
      drift, bound, ndt, zr, s
    )
  } else {
    ll <- .dezdm_3par(
      mean_rt, var_rt, n_upper, n_trials,
      drift, bound, ndt, s
    )
  }

  if (!log) {
    return(exp(ll))
  }
  ll
}

#' @rdname ezdm_dist
#' @export
rezdm <- function(n, n_trials, drift, bound, ndt, zr = 0.5, s = 1,
                  version = c("3par", "4par")) {
  version <- match.arg(version)

  stopif(isTRUE(any(bound <= 0)), "bound must be positive")
  stopif(isTRUE(any(ndt <= 0)), "ndt must be positive")
  stopif(isTRUE(any(s <= 0)), "s must be positive")
  stopif(length(n) > 1, "n must be a single integer")
  stopif(n_trials <= 2, "n_trials must be larger than 2")

  if (version == "4par") {
    stopif(isTRUE(any(zr <= 0 | zr >= 1)), "zr must be between 0 and 1")
    .rezdm_4par(n, n_trials, drift, bound, ndt, zr, s)
  } else {
    .rezdm_3par(n, n_trials, drift, bound, ndt, s)
  }
}

# Internal: 3par density - vectorized
# Handles both: (1) vector observations with scalar parameters, and
#               (2) scalar observations with vector parameters (for log_lik)
.dezdm_3par <- function(mean_rt, var_rt, n_upper, n_trials,
                        drift, bound, ndt, s) {
  # determine common length from observations AND parameters
  # this allows log_lik to work (scalar obs, vector params)
  n <- max(
    length(mean_rt), length(var_rt), length(n_upper),
    length(n_trials), length(drift), length(bound),
    length(ndt), length(s)
  )

  # recycle all inputs to common length
  mean_rt <- rep_len(mean_rt, n)
  var_rt <- rep_len(var_rt, n)
  n_upper <- rep_len(n_upper, n)
  n_trials <- rep_len(n_trials, n)
  ndt <- rep_len(ndt, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)

  # compute moments (already vectorized)
  moments <- .ezdm_moments_3par(drift, bound, s)
  p_c <- moments$pC
  mdt <- moments$MDT
  vrt <- moments$VRT

  # binomial for n_upper
  ll <- stats::dbinom(n_upper, size = n_trials, prob = p_c, log = TRUE)

  # normal for mean RT
  ll <- ll + stats::dnorm(mean_rt,
    mean = ndt + mdt,
    sd = sqrt(vrt / n_trials), log = TRUE
  )

  # gamma for variance RT
  shape <- (n_trials - 1) / 2
  rate <- (n_trials - 1) / (2 * vrt)

  ll + stats::dgamma(var_rt, shape = shape, rate = rate, log = TRUE)
}

# Internal: 4par density - vectorized
# Handles both: (1) vector observations with scalar parameters, and
#               (2) scalar observations with vector parameters (for log_lik)
# mean_rt, var_rt: matrices with 2 columns (upper, lower) and n rows
#                  OR vectors of length 2 for single observation
# n_upper, n_trials: vectors of length n (or scalars for single obs)
# drift, bound, ndt, zr, s: scalars or vectors (recycled)
.dezdm_4par <- function(mean_rt, var_rt, n_upper, n_trials,
                        drift, bound, ndt, zr, s) {
  # handle single observation (vectors) vs multiple (matrices)
  if (is.matrix(mean_rt)) {
    n_obs <- nrow(mean_rt)
    mean_rt_upper <- mean_rt[, 1]
    mean_rt_lower <- mean_rt[, 2]
    var_rt_upper <- var_rt[, 1]
    var_rt_lower <- var_rt[, 2]
  } else {
    # single observation - length 2 vectors
    n_obs <- 1
    mean_rt_upper <- mean_rt[1]
    mean_rt_lower <- mean_rt[2]
    var_rt_upper <- var_rt[1]
    var_rt_lower <- var_rt[2]
  }

  # determine common length from observations AND parameters

  # this allows log_lik to work (scalar obs, vector params)
  n <- max(
    n_obs, length(n_upper), length(n_trials),
    length(drift), length(bound), length(ndt),
    length(zr), length(s)
  )

  # recycle observation values to common length
  mean_rt_upper <- rep_len(mean_rt_upper, n)
  mean_rt_lower <- rep_len(mean_rt_lower, n)
  var_rt_upper <- rep_len(var_rt_upper, n)
  var_rt_lower <- rep_len(var_rt_lower, n)
  n_upper <- rep_len(n_upper, n)
  n_trials <- rep_len(n_trials, n)

  n_lower <- n_trials - n_upper
  moments <- .ezdm_moments_4par(drift, bound, zr, s)

  # recycle moments and ndt to common length
  pC <- rep_len(moments$pC, n)
  mdt_upper <- rep_len(moments$mdt_upper, n)
  mdt_lower <- rep_len(moments$mdt_lower, n)
  vrt_upper <- rep_len(moments$vrt_upper, n)
  vrt_lower <- rep_len(moments$vrt_lower, n)
  ndt <- rep_len(ndt, n)

  # binomial for n_upper
  ll <- stats::dbinom(n_upper, size = n_trials, prob = pC, log = TRUE)

  # upper boundary contributions (vectorized)
  upper_valid <- n_upper >= 2
  if (any(upper_valid)) {
    ll[upper_valid] <- ll[upper_valid] +
      stats::dnorm(mean_rt_upper[upper_valid],
        mean = ndt[upper_valid] + mdt_upper[upper_valid],
        sd = sqrt(vrt_upper[upper_valid] / n_upper[upper_valid]),
        log = TRUE
      ) +
      stats::dgamma(var_rt_upper[upper_valid],
        shape = (n_upper[upper_valid] - 1) / 2,
        rate = (n_upper[upper_valid] - 1) / (2 * vrt_upper[upper_valid]),
        log = TRUE
      )
  }

  # lower boundary contributions (vectorized)
  lower_valid <- n_lower >= 2
  if (any(lower_valid)) {
    ll[lower_valid] <- ll[lower_valid] +
      stats::dnorm(mean_rt_lower[lower_valid],
        mean = ndt[lower_valid] + mdt_lower[lower_valid],
        sd = sqrt(vrt_lower[lower_valid] / n_lower[lower_valid]),
        log = TRUE
      ) +
      stats::dgamma(var_rt_lower[lower_valid],
        shape = (n_lower[lower_valid] - 1) / 2,
        rate = (n_lower[lower_valid] - 1) / (2 * vrt_lower[lower_valid]),
        log = TRUE
      )
  }

  ll
}

# Internal: truncated normal sampling via rejection sampling
# Samples from N(mean, sd) truncated to [lower, Inf)
# @param n Number of samples
# @param mean Mean of the normal distribution (scalar or vector of length n)
# @param sd Standard deviation (scalar or vector of length n)
# @param lower Lower truncation bound (scalar)
# @param max_iter Maximum rejection sampling iterations (default 1000)
# @return Numeric vector of n samples >= lower
.rtruncnorm_lower <- function(n, mean, sd, lower, max_iter = 1000) {
  samples <- stats::rnorm(n, mean = mean, sd = sd)
  rejected <- samples < lower
  iter <- 0

  while (any(rejected) && iter < max_iter) {
    n_rejected <- sum(rejected)
    # Resample only rejected values, using corresponding mean/sd if vectorized
    if (length(mean) == 1) {
      samples[rejected] <- stats::rnorm(n_rejected, mean = mean, sd = sd)
    } else {
      samples[rejected] <- stats::rnorm(
        n_rejected,
        mean = mean[rejected],
        sd = sd[rejected]
      )
    }
    rejected <- samples < lower
    iter <- iter + 1
  }

  # Fallback: clamp any remaining rejected samples (should be extremely rare)
  if (any(rejected)) {
    samples[rejected] <- lower
  }

  samples
}

# Internal: 3par random generation
.rezdm_3par <- function(n, n_trials, drift, bound, ndt, s) {
  # recycle arguments to common size for vectorization
  n_trials <- rep_len(n_trials, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  ndt <- rep_len(ndt, n)
  s <- rep_len(s, n)

  moments <- .ezdm_moments_3par(drift, bound, s)

  n_upper <- stats::rbinom(n, size = n_trials, prob = moments$pC)
  var_rt <- moments$VRT * stats::rchisq(n, df = n_trials - 1) / (n_trials - 1)

  # Use truncated normal to ensure mean_rt >= ndt
  mean_rt <- .rtruncnorm_lower(
    n = n,
    mean = ndt + moments$MDT,
    sd = sqrt(var_rt / n_trials),
    lower = ndt
  )

  data.frame(
    mean_rt = mean_rt,
    var_rt = var_rt,
    n_upper = n_upper,
    n_trials = n_trials
  )
}

# Internal: 4par random generation
.rezdm_4par <- function(n, n_trials, drift, bound, ndt, zr, s) {
  # recycle arguments to common size for vectorization
  n_trials <- rep_len(n_trials, n)
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  ndt <- rep_len(ndt, n)
  zr <- rep_len(zr, n)
  s <- rep_len(s, n)

  moments <- .ezdm_moments_4par(drift, bound, zr, s)

  n_upper <- stats::rbinom(n, size = n_trials, prob = moments$pC)
  upper <- .rezdm_boundary_stats(n_upper, moments$mdt_upper,
                                 moments$vrt_upper, ndt)
  lower <- .rezdm_boundary_stats(n_trials - n_upper, moments$mdt_lower,
                                 moments$vrt_lower, ndt)

  data.frame(
    mean_rt_upper = upper$mean_rt,
    mean_rt_lower = lower$mean_rt,
    var_rt_upper = upper$var_rt,
    var_rt_lower = lower$var_rt,
    n_upper = n_upper,
    n_trials = n_trials
  )
}

# Sample mean and variance of one boundary's RTs; both are undefined (NA)
# where fewer than 2 responses reached that boundary
.rezdm_boundary_stats <- function(n_k, mdt, vrt, ndt) {
  mean_rt <- var_rt <- rep(NA_real_, length(n_k))
  ok <- n_k >= 2
  if (any(ok)) {
    n_ok <- n_k[ok]
    var_rt[ok] <- vrt[ok] * stats::rchisq(sum(ok), df = n_ok - 1) / (n_ok - 1)
    # truncated normal keeps mean_rt >= ndt
    mean_rt[ok] <- .rtruncnorm_lower(
      n = sum(ok),
      mean = ndt[ok] + mdt[ok],
      sd = sqrt(var_rt[ok] / n_ok),
      lower = ndt[ok]
    )
  }
  nlist(mean_rt, var_rt)
}

# Internal: compute 3par moments (zr = 0.5) - vectorized
.ezdm_moments_3par <- function(drift, bound, s) {
  # pre-allocate based on longest input
  n <- max(length(drift), length(bound), length(s))

  # recycle to common length
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  s <- rep_len(s, n)

  # initialize outputs
  pC <- rep(NA_real_, n)
  MDT <- rep(NA_real_, n)
  VRT <- rep(NA_real_, n)

  # identify near-zero drift cases
  zero_drift <- abs(drift) < 1e-6

  # zero-drift formulas
  if (any(zero_drift)) {
    pC[zero_drift] <- 0.5
    MDT[zero_drift] <- bound[zero_drift]^2 / (4 * s[zero_drift]^2)
    VRT[zero_drift] <- bound[zero_drift]^4 / (24 * s[zero_drift]^4)
  }

  # non-zero drift formulas
  if (any(!zero_drift)) {
    i <- !zero_drift
    # Use signed drift for pC calculation
    y <- -(bound[i] * drift[i]) / s[i]^2
    expy <- exp(y)
    pC[i] <- 1 / (1 + expy)
    # Use soft absolute value: sqrt(drift^2 + tau^2) with tau = 0.01
    # This avoids extreme curvature while maintaining smoothness
    tau <- 0.01
    drift_abs <- sqrt(drift[i]^2 + tau^2)
    y_abs <- -(bound[i] * drift_abs) / s[i]^2
    expy_abs <- exp(y_abs)
    MDT[i] <- (bound[i] / (2 * drift_abs)) * ((1 - expy_abs) / (1 + expy_abs))
    VRT[i] <- ((bound[i] * s[i]^2) / (2 * drift_abs^3)) *
      (2 * y_abs * expy_abs - exp(2 * y_abs) + 1) / ((expy_abs + 1)^2)
  }

  nlist(pC, MDT, VRT)
}

# Internal: compute 4par moments (Srivastava et al. formulas) - vectorized
.ezdm_moments_4par <- function(drift, bound, zr, s) {
  # helper functions
  coth <- function(x) cosh(x) / sinh(x)
  csch <- function(x) 1 / sinh(x)

  # pre-allocate based on longest input
  n <- max(length(drift), length(bound), length(zr), length(s))

  # recycle to common length
  drift <- rep_len(drift, n)
  bound <- rep_len(bound, n)
  zr <- rep_len(zr, n)
  s <- rep_len(s, n)

  # compute intermediate values
  z <- bound / 2
  x0 <- (zr * bound) - z

  # Use signed drift for pC calculation
  k_z_signed <- (drift * z) / s^2
  k_x_signed <- (drift * x0) / s^2

  # proportion correct
  # Guard against drift -> 0, where the analytic limit is pC = zr
  zero_drift <- abs(drift) < 1e-6
  pC <- numeric(n)
  if (any(!zero_drift)) {
    kz_nz <- k_z_signed[!zero_drift]
    kx_nz <- k_x_signed[!zero_drift]
    denom <- exp(2 * kz_nz) - exp(-2 * kz_nz)
    num <- exp(-2 * kx_nz) - exp(-2 * kz_nz)
    pC[!zero_drift] <- 1 - num / denom
  }
  if (any(zero_drift)) {
    pC[zero_drift] <- zr[zero_drift]
  }
  # Use soft absolute value: sqrt(drift^2 + tau^2) with tau = 0.01
  # This provides smooth gradients without extreme curvature
  tau <- 0.01
  a <- sqrt(drift^2 + tau^2)
  kz <- (a * z) / s^2
  kx <- (a * x0) / s^2

  # initialize outputs
  mdt_upper <- rep(NA_real_, n)
  mdt_lower <- rep(NA_real_, n)
  vrt_upper <- rep(NA_real_, n)
  vrt_lower <- rep(NA_real_, n)

  # zero-drift formulas
  if (any(zero_drift)) {
    z_ <- z[zero_drift]
    x0_ <- x0[zero_drift]
    s_ <- s[zero_drift]

    mdt_upper[zero_drift] <- (4 * z_^2 - (z_ + x0_)^2) / (3 * s_^2)
    mdt_lower[zero_drift] <- (4 * z_^2 - (z_ - x0_)^2) / (3 * s_^2)
    vrt_upper[zero_drift] <- (32 * z_^4 - 2 * (z_ + x0_)^4) / (45 * s_^4)
    vrt_lower[zero_drift] <- (32 * z_^4 - 2 * (z_ - x0_)^4) / (45 * s_^4)
  }

  # non-zero drift formulas
  if (any(!zero_drift)) {
    a <- a[!zero_drift]
    s <- s[!zero_drift]
    kz <- kz[!zero_drift]
    kx <- kx[!zero_drift]

    mdt_upper[!zero_drift] <- (s / a)^2 * (2 * kz * coth(2 * kz) - (kx + kz) * coth(kx + kz))
    mdt_lower[!zero_drift] <- (s / a)^2 * (2 * kz * coth(2 * kz) - (-kx + kz) * coth(-kx + kz))

    vrt_upper[!zero_drift] <- (s / a)^4 *
      (4 * kz^2 * csch(2 * kz)^2 +
        2 * kz * coth(2 * kz) -
        (kx + kz)^2 * csch(kx + kz)^2 -
        (kx + kz) * coth(kx + kz))
    vrt_lower[!zero_drift] <- (s / a)^4 *
      (4 * kz^2 * csch(2 * kz)^2 +
        2 * kz * coth(2 * kz) -
        (-kx + kz)^2 * csch(-kx + kz)^2 -
        (-kx + kz) * coth(-kx + kz))
  }

  nlist(pC, mdt_upper, mdt_lower, vrt_upper, vrt_lower)
}


# Ex-Gaussian density function
# @param x Numeric vector of values
# @param mu Mean of the Gaussian component
# @param sigma Standard deviation of the Gaussian component
# @param tau Rate parameter of the exponential component
# @param log Logical, return log density if TRUE
dexgauss <- function(x, mu, sigma, tau, log = FALSE) {
  # Ensure positive parameters
  if (sigma <= 0 || tau <= 0) {
    return(rep(if (log) -Inf else 0, length(x)))
  }

  # Ex-Gaussian density: convolution of Gaussian and Exponential
  # Using the standard formula with numerical stability
  z <- (x - mu) / sigma - sigma / tau
  log_dens <- -log(tau) + (sigma^2) / (2 * tau^2) - (x - mu) / tau +
    pnorm(z, log.p = TRUE)

  if (log) {
    return(log_dens)
  }
  exp(log_dens)
}

# Inverse Gaussian (Wald) density function
# @param x Numeric vector of values
# @param mu Mean parameter
# @param lambda Shape parameter
# @param log Logical, return log density if TRUE
dinvgauss <- function(x, mu, lambda, log = FALSE) {
  # Ensure positive parameters and values
  if (mu <= 0 || lambda <= 0) {
    return(rep(if (log) -Inf else 0, length(x)))
  }

  valid <- x > 0
  log_dens <- rep(-Inf, length(x))

  if (any(valid)) {
    xv <- x[valid]
    log_dens[valid] <- 0.5 * (log(lambda) - log(2 * pi) - 3 * log(xv)) -
      (lambda * (xv - mu)^2) / (2 * mu^2 * xv)
  }

  if (log) {
    return(log_dens)
  }
  exp(log_dens)
}

# Compute log-likelihood for a distribution
# @param x Numeric vector of RT values
# @param params Named list of distribution parameters
# @param distribution Character specifying the distribution type
# @param weights Optional numeric vector of observation weights
# @return Log-likelihood value
neg_loglik <- function(x, params, distribution, weights = NULL) {
  if (is.null(weights)) {
    weights <- rep(1, length(x))
  }

  log_dens <- switch(distribution,
    exgaussian = dexgauss(x, params["mu"], params["sigma"], params["tau"], log = TRUE),
    lognormal = dlnorm(x, params["mu"], params["sigma"], log = TRUE),
    invgaussian = dinvgauss(x, params["mu"], params["lambda"], log = TRUE)
  )

  -sum(weights * log_dens, na.rm = TRUE)
}


# Extract mean and variance from fitted distribution parameters
# @param x Named list of distribution parameters
# @param distribution Character specifying the distribution type
# @return List with mean and var components
.dist_moments <- function(x, distribution = c("exgaussian", "lognormal", "invgaussian")) {
  distribution <- match.arg(distribution)
  switch(distribution,
    exgaussian = list(
      mean = x["mu"] + x["tau"],
      var = x["sigma"]^2 + x["tau"]^2
    ),
    lognormal = list(
      mean = exp(x["mu"] + x["sigma"]^2 / 2),
      var = exp(2 * x["mu"] + x["sigma"]^2) * (exp(x["sigma"]^2) - 1)
    ),
    invgaussian = list(
      mean = x["mu"],
      var = x["mu"]^3 / x["lambda"]
    )
  )
}

# Initialize distribution parameters using method of moments
# @param x Numeric vector of RT values
# @param distribution Character specifying the distribution type
# @return Named list of initial parameter estimates
.init_dist_params <- function(x, distribution) {
  m <- mean(x)
  v <- var(x)
  s <- sd(x)

  switch(distribution,
    exgaussian = {
      # Method of moments for ex-Gaussian
      # Skewness = 2 * tau^3 / (sigma^2 + tau^2)^(3/2)
      # Use simple heuristic: tau captures about 1/3 of the variance
      tau <- max(s / 3, 0.01)
      sigma <- max(sqrt(max(v - tau^2, 0.0001)), 0.01)
      mu <- max(m - tau, 0.01)
      c(mu = mu, sigma = sigma, tau = tau)
    },
    lognormal = {
      # Method of moments for lognormal
      sigma2 <- log(1 + v / m^2)
      sigma <- sqrt(max(sigma2, 0.01))
      mu <- log(m) - sigma2 / 2
      c(mu = mu, sigma = sigma)
    },
    invgaussian = {
      # Method of moments for inverse Gaussian
      mu <- max(m, 0.01)
      lambda <- max(mu^3 / v, 0.01)
      c(mu = mu, lambda = lambda)
    }
  )
}

# Fit distribution parameters using weighted MLE
# @param x Numeric vector of RT values
# @param distribution Character specifying the distribution type
# @param weights Numeric vector of observation weights
# @param init_params Initial parameter estimates
# @return Named list of fitted parameters
.fit_dist_params <- function(x, distribution, weights, init_params) {
  bounds <- .get_param_bounds(distribution)
  result <- tryCatch(
    stats::optim(
      par = init_params,
      fn = \(par) neg_loglik(x, par, distribution, weights),
      method = "L-BFGS-B",
      lower = bounds$lower,
      upper = bounds$upper
    ),
    error = function(e) NULL
  )

  if (is.null(result) || result$convergence != 0) {
    return(init_params)
  }

  result$par
}

# Get parameter bounds for optimization
.get_param_bounds <- function(distribution) {
  switch(distribution,
    exgaussian = list(
      lower = c(-Inf, 1e-6, 1e-6),
      upper = c(Inf, Inf, Inf)
    ),
    lognormal = list(
      lower = c(-Inf, 1e-6),
      upper = c(Inf, Inf)
    ),
    invgaussian = list(
      lower = c(1e-6, 1e-6),
      upper = c(Inf, Inf)
    )
  )
}

# Fit RT mixture model using EM algorithm
# @param x Numeric vector of RT values
# @param distribution Character specifying the parametric distribution
# @param contaminant_bound Numeric vector of length 2 for uniform bounds
# @param init_contaminant Initial contaminant proportion
# @param max_contaminant Maximum allowed contaminant proportion (clipping)
# @param maxit Maximum EM iterations
# @param tol Convergence tolerance
# @return List with fitted params, contaminant proportion, convergence info
.fit_rt_mixture <- function(x, distribution, contaminant_bound,
                            init_contaminant, max_contaminant, maxit, tol) {
  n <- length(x)

  # Filter to valid range for fitting
  x_valid <- x[x >= contaminant_bound[1] & x <= contaminant_bound[2]]
  n_valid <- length(x_valid)

  if (n_valid < 5) {
    return(list(
      params = NULL,
      contaminant_prop = NA,
      converged = FALSE,
      iterations = 0,
      message = "Too few observations in valid range"
    ))
  }

  # Initialize parameters
  pi_c <- init_contaminant # contaminant proportion
  pi_rt <- 1 - pi_c # RT distribution proportion
  dist_params <- .init_dist_params(x_valid, distribution)

  # Uniform density (constant for contaminant component)
  uniform_dens <- 1 / (contaminant_bound[2] - contaminant_bound[1])

  prev_loglik <- -Inf
  converged <- FALSE

  for (iter in seq_len(maxit)) {
    # E-step: compute responsibilities
    dens_rt <- switch(distribution,
      exgaussian = dexgauss(x_valid, dist_params["mu"], dist_params["sigma"],
        dist_params["tau"],
        log = FALSE
      ),
      lognormal = dlnorm(x_valid, dist_params["mu"], dist_params["sigma"]),
      invgaussian = dinvgauss(x_valid, dist_params["mu"], dist_params["lambda"],
        log = FALSE
      )
    )

    # Ensure numerical stability
    dens_rt <- pmax(dens_rt, 1e-300)

    # Posterior probabilities
    numer_rt <- pi_rt * dens_rt
    numer_c <- pi_c * uniform_dens
    denom <- numer_rt + numer_c

    # Responsibilities (prob of being from RT distribution)
    gamma_rt <- numer_rt / denom
    gamma_c <- 1 - gamma_rt

    # Handle numerical issues (NA or NaN in responsibilities)
    if (any(is.na(gamma_rt)) || any(is.nan(gamma_rt))) {
      # Fall back to previous iteration's estimates
      break
    }

    # Compute log-likelihood
    loglik <- sum(log(denom))

    # Handle numerical issues in log-likelihood
    if (is.na(loglik) || is.nan(loglik) || is.infinite(loglik)) {
      break
    }

    # Check convergence
    if (abs(loglik - prev_loglik) < tol) {
      converged <- TRUE
      break
    }
    prev_loglik <- loglik

    # M-step: update parameters
    # Update mixing proportions
    pi_rt <- mean(gamma_rt, na.rm = TRUE)
    pi_c <- 1 - pi_rt

    # Handle edge case where pi_c is NA
    if (is.na(pi_c)) {
      pi_c <- init_contaminant
      pi_rt <- 1 - pi_c
    }

    # Clip contaminant proportion to maximum allowed value
    if (pi_c > max_contaminant) {
      pi_c <- max_contaminant
      pi_rt <- 1 - pi_c
    }

    # Update distribution parameters using weighted MLE
    dist_params <- .fit_dist_params(
      x_valid, distribution, gamma_rt,
      dist_params
    )
  }

  # Warn if contaminant proportion hit the maximum bound
  if (pi_c >= max_contaminant) {
    warning2("Contaminant proportion was clipped to max_contaminant \\
             ({max_contaminant}). This may indicate data quality issues.",
      env.frame = -1
    )
  }

  list(
    params = dist_params,
    contaminant_prop = pi_c,
    converged = converged,
    iterations = iter,
    loglik = if (converged) loglik else NA
  )
}


############################################################################# !
# LBA Distribution Functions                                             ####
############################################################################# !

#' @title LBA Distribution
#' @name lba_dist
#'
#' @description Density, distribution function, quantile function, and random
#'   generation for the Linear Ballistic Accumulator (LBA) model with multiple
#'   drift rate distributions.
#'
#' @param rt Numeric vector of response times in seconds.
#' @param n Integer. Number of samples to generate.
#' @param response Integer vector indicating the winning accumulator
#'   (1, 2, ..., K).
#' @param drift Numeric vector of drift rate parameters (one per accumulator).
#'   Interpretation depends on `distribution`: mean drift for `"normal"`, shape
#'   for `"gamma"` and `"frechet"`, meanlog for `"lognormal"`.
#' @param gap Numeric. Threshold gap (> 0). The distance between the maximum
#'   starting point and the decision threshold. The total threshold is computed
#'   as `b = gap + sp`, ensuring `b > sp` structurally.
#' @param sp Numeric. Maximum starting point (>= 0). Starting evidence is
#'   uniformly distributed on `[0, sp]`. When `sp = 0`, there is no starting
#'   point variability.
#' @param ndt Numeric. Non-decision time in seconds (>= 0).
#' @param s Numeric. Scale parameter (> 0, default = 1). Interpretation depends
#'   on `distribution`: drift SD for `"normal"`, rate for `"gamma"`, scale for
#'   `"frechet"`, sdlog for `"lognormal"`. Typically fixed to 1 for
#'   identifiability.
#' @param distribution Character. The drift rate distribution. One of
#'   `"normal"` (default), `"gamma"`, `"frechet"`, or `"lognormal"`.
#' @param log Logical. If `TRUE`, return log-densities. Default `FALSE`.
#' @param q Numeric vector of quantiles (response times).
#' @param p Numeric vector of probabilities.
#' @param lower.tail Logical. If `TRUE` (default), probabilities are
#'   `P(RT <= q)`.
#' @param log.p Logical. If `TRUE`, probabilities are on the log scale.
#'
#' @return
#'   - `dlba()` returns a numeric vector of (log-)densities.
#'   - `rlba()` returns a data.frame with columns `rt` and `response`.
#'   - `plba()` returns a numeric vector of (log-)probabilities.
#'   - `qlba()` returns a numeric vector of quantiles (response times).
#'
#' @references Brown, S. D., & Heathcote, A. (2008). The simplest complete
#'   model of choice response time: Linear ballistic accumulation. *Cognitive
#'   Psychology*, 57(3), 153-178.
#'
#' @keywords distribution
#'
#' @examples
#' dat <- rlba(n = 1000, drift = c(3, 1.5), gap = 0.5, sp = 0.3, ndt = 0.3)
#' head(dat)
#' dlba(dat$rt[1:5], dat$response[1:5], drift = c(3, 1.5),
#'      gap = 0.5, sp = 0.3, ndt = 0.3)
#'
#' @export
dlba <- function(rt, response, drift, gap, sp, ndt, s = 1,
                 distribution = c("normal", "gamma", "frechet", "lognormal"),
                 log = FALSE) {
  distribution <- match.arg(distribution)
  validate_lba_parameters(drift, gap, sp, ndt, s, distribution)
  b <- gap + sp
  A <- sp
  .dlba(rt, response, drift, b, A, ndt, s, distribution, log)
}

#' @rdname lba_dist
#' @export
rlba <- function(n, drift, gap, sp, ndt, s = 1,
                 distribution = c("normal", "gamma", "frechet", "lognormal")) {
  distribution <- match.arg(distribution)
  validate_lba_parameters(drift, gap, sp, ndt, s, distribution)
  b <- gap + sp
  A <- sp
  .rlba(n, drift, b, A, ndt, s, distribution)
}

#' @rdname lba_dist
#' @export
plba <- function(q, drift, gap, sp, ndt, s = 1,
                 distribution = c("normal", "gamma", "frechet", "lognormal"),
                 lower.tail = TRUE, log.p = FALSE) {
  distribution <- match.arg(distribution)
  validate_lba_parameters(drift, gap, sp, ndt, s, distribution)
  K <- length(drift)
  t <- q - ndt
  b <- gap + sp
  A <- sp

  p_total <- numeric(length(q))
  for (i in seq_along(q)) {
    if (t[i] <= 0) {
      p_total[i] <- 0
      next
    }
    survs <- vapply(seq_len(K), function(j) {
      1 - .plba_single(t[i], drift[j], b, A, s, distribution)
    }, numeric(1))
    p_total[i] <- 1 - prod(survs)
  }

  if (!lower.tail) p_total <- 1 - p_total
  if (log.p) p_total <- log(p_total)
  p_total
}

#' @rdname lba_dist
#' @export
qlba <- function(p, drift, gap, sp, ndt, s = 1,
                 distribution = c("normal", "gamma", "frechet", "lognormal"),
                 lower.tail = TRUE, log.p = FALSE) {
  distribution <- match.arg(distribution)
  validate_lba_parameters(drift, gap, sp, ndt, s, distribution)

  if (log.p) p <- exp(p)
  if (!lower.tail) p <- 1 - p

  vapply(p, function(pi) {
    stats::uniroot(
      function(q) {
        plba(q, drift = drift, gap = gap, sp = sp, ndt = ndt, s = s,
             distribution = distribution) - pi
      },
      interval = c(ndt + 1e-6, ndt + 20),
      extendInt = "upX",
      tol = 1e-8
    )$root
  }, numeric(1))
}


.dlba <- function(rt, response, drift, b, A, ndt, s, distribution, log) {
  K <- length(drift)

  out <- vapply(seq_along(rt), function(i) {
    t <- rt[i] - ndt
    if (t <= 0) return(-Inf)

    resp <- response[i]
    log_pdf <- .dlba_single(t, drift[resp], b, A, s, distribution, log = TRUE)
    if (!is.finite(log_pdf)) return(-Inf)

    log_lik <- log_pdf
    for (j in seq_len(K)) {
      if (j == resp) next
      cdf_j <- .plba_single(t, drift[j], b, A, s, distribution)
      surv_j <- 1 - cdf_j
      if (surv_j <= 0) return(-Inf)
      log_lik <- log_lik + log(surv_j)
    }
    log_lik
  }, numeric(1))

  if (log) out else exp(out)
}

# Draw trial-to-trial drift rates for a single LBA accumulator. `mean` and `s`
# must be conformable (equal-length vectors or equal-shape matrices). The normal
# distribution resamples non-positive draws so drifts stay positive, matching the
# posdrift likelihood; the other distributions are positive by construction. This
# is the single source of drift sampling shared by rlba() and the posterior
# predict/epred methods.
.rlba_drift <- function(distribution, mean, s) {
  d <- switch(distribution,
    normal = {
      out <- stats::rnorm(length(mean), mean, s)
      neg <- which(out <= 0)
      while (length(neg) > 0) {
        out[neg] <- stats::rnorm(length(neg), mean[neg], s[neg])
        neg <- neg[out[neg] <= 0]
      }
      out
    },
    gamma = stats::rgamma(length(mean), shape = mean, rate = s),
    frechet = .rfrechet(length(mean), shape = mean, scale = s),
    lognormal = stats::rlnorm(length(mean), meanlog = mean, sdlog = s)
  )
  if (is.matrix(mean)) dim(d) <- dim(mean)
  d
}

.rlba <- function(n, drift, b, A, ndt, s, distribution) {
  K <- length(drift)

  ft <- matrix(NA_real_, nrow = n, ncol = K)
  for (j in seq_len(K)) {
    start <- stats::runif(n, min = 0, max = A)
    d <- .rlba_drift(distribution, rep_len(drift[j], n), rep_len(s, n))
    ft[, j] <- (b - start) / d
  }

  data.frame(
    rt = apply(ft, 1, min) + ndt,
    response = apply(ft, 1, which.min)
  )
}


.dlba_single <- function(t, v, b, A, s, distribution, log = FALSE) {
  pdf_val <- switch(distribution,
    normal = .dlba_normal_single(t, v, b, A, s),
    gamma = .dlba_gamma_single(t, v, b, A, s),
    frechet = .dlba_frechet_single(t, v, b, A, s),
    lognormal = .dlba_lognormal_single(t, v, b, A, s)
  )
  pdf_val <- pmax(pdf_val, 0)
  if (log) log(pdf_val) else pdf_val
}

.plba_single <- function(t, v, b, A, s, distribution) {
  cdf_val <- switch(distribution,
    normal = .plba_normal_single(t, v, b, A, s),
    gamma = .plba_gamma_single(t, v, b, A, s),
    frechet = .plba_frechet_single(t, v, b, A, s),
    lognormal = .plba_lognormal_single(t, v, b, A, s)
  )
  pmin(pmax(cdf_val, 0), 1)
}


# --- General LBA single-accumulator formulas ---
#
# The LBA finishing time T = (b - k) / d, where k ~ Uniform(0, A) and
# d ~ F_drift(params). The general CDF and PDF are:
#
#   CDF(t) = 1 + (1/A) * [t*M(t) - b*F(b/t) + (b-A)*F((b-A)/t)]
#   PDF(t) = M(t) / A
#
# where M(t) = integral from (b-A)/t to b/t of u * f_drift(u) du
#            = E[d * I((b-A)/t < d < b/t)]
#
# For A ~ 0:  CDF(t) = 1 - F(b/t),  PDF(t) = (b/t^2) * f(b/t)


.dlba_normal_single <- function(t, v, b, A, s) {
  denom <- stats::pnorm(v / s)
  if (A < 1e-10) {
    (b / (t^2 * s)) * stats::dnorm((b / t - v) / s) / denom
  } else {
    z1 <- (b - A - t * v) / (t * s)
    z2 <- (b - t * v) / (t * s)
    (1 / (A * denom)) * (
      -v * stats::pnorm(z1) + s * stats::dnorm(z1) +
       v * stats::pnorm(z2) - s * stats::dnorm(z2)
    )
  }
}

.plba_normal_single <- function(t, v, b, A, s) {
  denom <- stats::pnorm(v / s)
  if (A < 1e-10) {
    stats::pnorm((v * t - b) / (s * t)) / denom
  } else {
    z1 <- (b - A - t * v) / (t * s)
    z2 <- (b - t * v) / (t * s)
    (1 + (1 / A) * (
      (b - A - t * v) * stats::pnorm(z1) + t * s * stats::dnorm(z1) -
      (b - t * v) * stats::pnorm(z2) - t * s * stats::dnorm(z2)
    )) / denom
  }
}


.dlba_gamma_single <- function(t, shape, b, A, rate) {
  if (A < 1e-10) {
    (b / t^2) * stats::dgamma(b / t, shape = shape, rate = rate)
  } else {
    upper <- b / t
    lower <- (b - A) / t
    (shape / (rate * A)) * (
      stats::pgamma(upper, shape = shape + 1, rate = rate) -
      stats::pgamma(lower, shape = shape + 1, rate = rate)
    )
  }
}

.plba_gamma_single <- function(t, shape, b, A, rate) {
  if (A < 1e-10) {
    stats::pgamma(b / t, shape = shape, rate = rate, lower.tail = FALSE)
  } else {
    upper <- b / t
    lower <- (b - A) / t
    M_t <- (shape / rate) * (
      stats::pgamma(upper, shape = shape + 1, rate = rate) -
      stats::pgamma(lower, shape = shape + 1, rate = rate)
    )
    1 + (1 / A) * (
      t * M_t -
      b * stats::pgamma(upper, shape = shape, rate = rate) +
      (b - A) * stats::pgamma(lower, shape = shape, rate = rate)
    )
  }
}


.rfrechet <- function(n, shape, scale) {
  scale * (-log(stats::runif(n)))^(-1 / shape)
}

.dfrechet <- function(x, shape, scale) {
  z <- x / scale
  (shape / scale) * z^(-(1 + shape)) * exp(-z^(-shape))
}

.pfrechet <- function(x, shape, scale) {
  exp(-(x / scale)^(-shape))
}

.dlba_frechet_single <- function(t, shape, b, A, scale) {
  if (A < 1e-10) {
    (b / t^2) * .dfrechet(b / t, shape, scale)
  } else {
    lower <- (b - A) / t
    upper <- b / t
    M_t <- stats::integrate(
      function(u) u * .dfrechet(u, shape, scale),
      lower = lower, upper = upper
    )$value
    M_t / A
  }
}

.plba_frechet_single <- function(t, shape, b, A, scale) {
  if (A < 1e-10) {
    1 - .pfrechet(b / t, shape, scale)
  } else {
    lower <- (b - A) / t
    upper <- b / t
    M_t <- stats::integrate(
      function(u) u * .dfrechet(u, shape, scale),
      lower = lower, upper = upper
    )$value
    1 + (1 / A) * (
      t * M_t -
      b * .pfrechet(upper, shape, scale) +
      (b - A) * .pfrechet(lower, shape, scale)
    )
  }
}


.dlba_lognormal_single <- function(t, meanlog, b, A, sdlog) {
  if (A < 1e-10) {
    (b / t^2) * stats::dlnorm(b / t, meanlog = meanlog, sdlog = sdlog)
  } else {
    upper <- b / t
    lower <- (b - A) / t
    mu_s2 <- exp(meanlog + sdlog^2 / 2)
    M_t <- mu_s2 * (
      stats::pnorm((log(upper) - meanlog - sdlog^2) / sdlog) -
      stats::pnorm((log(lower) - meanlog - sdlog^2) / sdlog)
    )
    M_t / A
  }
}

.plba_lognormal_single <- function(t, meanlog, b, A, sdlog) {
  if (A < 1e-10) {
    stats::plnorm(b / t, meanlog = meanlog, sdlog = sdlog, lower.tail = FALSE)
  } else {
    upper <- b / t
    lower <- (b - A) / t
    mu_s2 <- exp(meanlog + sdlog^2 / 2)
    M_t <- mu_s2 * (
      stats::pnorm((log(upper) - meanlog - sdlog^2) / sdlog) -
      stats::pnorm((log(lower) - meanlog - sdlog^2) / sdlog)
    )
    1 + (1 / A) * (
      t * M_t -
      b * stats::plnorm(upper, meanlog = meanlog, sdlog = sdlog) +
      (b - A) * stats::plnorm(lower, meanlog = meanlog, sdlog = sdlog)
    )
  }
}


validate_lba_parameters <- function(drift, gap, sp, ndt, s, distribution) {
  stopif(any(gap <= 0), "gap (threshold gap) must be positive.")
  stopif(any(sp < 0), "sp (maximum starting point) must be non-negative.")
  stopif(any(ndt < 0), "ndt (non-decision time) must be non-negative.")
  stopif(any(s <= 0), "s (scale parameter) must be positive.")
  if (distribution %in% c("gamma", "frechet", "lognormal")) {
    stopif(any(drift <= 0),
           "drift must be positive for distribution '{distribution}'.")
  }
}

############################################################################# !
# RACING DIFFUSION MODEL (RDM) DISTRIBUTION FUNCTIONS                   ####
############################################################################# !

#' @title Distribution functions for the Racing Diffusion Model (RDM)
#'
#' @description Density, random generation, CDF, and quantile functions for the
#'   Racing Diffusion Model (Tillman, Van Zandt, & Logan, 2020). The RDM is a
#'   multi-accumulator race model where each accumulator follows a Wald (inverse
#'   Gaussian) distribution. The first accumulator to finish determines the
#'   response and the RT.
#'
#' @name rdm_dist
#'
#' @param rt Numeric vector of response times (in seconds).
#' @param q Numeric vector of quantiles (response times in seconds).
#' @param p Numeric vector of probabilities.
#' @param n Number of observations to generate.
#' @param response Integer vector indicating which accumulator won (1-indexed).
#' @param drift Numeric vector of drift rates for each accumulator (all > 0).
#' @param gap Threshold gap (> 0). The distance between the maximum starting
#'   point and the decision threshold. The total threshold is computed as
#'   `b = gap + sp`, ensuring `b > sp` structurally.
#' @param ndt Non-decision time in seconds (>= 0).
#' @param s Diffusion constant (> 0), default = 1.
#' @param sp Maximum starting point (>= 0). Starting evidence is uniformly
#'   distributed on `[0, sp]`. Default = 0 (no starting point variability).
#' @param log Logical; if `TRUE`, values are returned on the log scale.
#' @param lower.tail Logical; if `TRUE` (default), probabilities are P(X <= x).
#' @param log.p Logical; if `TRUE`, probabilities are given as log(p).
#'
#' @return
#'   - `drdm()` returns a numeric vector of (log-)densities.
#'   - `rrdm()` returns a data.frame with columns `rt` and `response`.
#'   - `prdm()` returns a numeric vector of (log-)probabilities.
#'   - `qrdm()` returns a numeric vector of quantiles (response times).
#'
#' @references
#' Tillman, G., Van Zandt, T., & Logan, G. D. (2020). Sequential sampling
#'   models without random between-trial variability: the racing diffusion
#'   model of speeded decision making. Psychonomic Bulletin & Review, 27,
#'   911-936.
#'
#' @keywords distribution
#'
#' @examples
#' dat <- rrdm(n = 1000, drift = c(3, 1.5), gap = 1, sp = 0, ndt = 0.2)
#' head(dat)
#' hist(dat$rt)
#'
#' # with starting point variability
#' dat2 <- rrdm(n = 1000, drift = c(3, 1.5), gap = 0.7, sp = 0.3, ndt = 0.2)
#' @export
drdm <- function(rt, response, drift, gap, ndt, s = 1, sp = 0,
                 log = FALSE) {
  validate_rdm_parameters(drift, gap, ndt, s, sp)

  n <- max(length(rt), length(response), length(gap), length(ndt), length(s), length(sp))
  rt <- rep_len(rt, n)
  response <- rep_len(response, n)
  gap <- rep_len(gap, n)
  ndt <- rep_len(ndt, n)
  s <- rep_len(s, n)
  sp <- rep_len(sp, n)

  b <- gap + sp
  A <- sp
  invalid <- rt - ndt <= 0

  if (!any(invalid)) {
    return(.drdm(rt, response, drift, b, A, ndt, s, log))
  }

  out <- rep(if (log) -Inf else 0, n)
  valid <- !invalid
  if (any(valid)) {
    out[valid] <- .drdm(rt[valid], response[valid], drift, b[valid], A[valid],
                        ndt[valid], s[valid], log)
  }
  out
}

.drdm <- function(rt, response, drift, b, A, ndt, s, log) {
  K <- length(drift)
  t <- rt - ndt

  if (all(A == 0)) {
    log_lik <- .dwald(t, drift = drift[response], bound = b, s = s, log = TRUE)
    for (j in seq_len(K)) {
      is_loser <- (j != response)
      if (!any(is_loser)) next
      log_lik[is_loser] <- log_lik[is_loser] +
        .pwald(t[is_loser], drift = drift[j], bound = b[is_loser],
               s = s[is_loser],
               lower.tail = FALSE, log.p = TRUE)
    }
  } else if (all(A > 0)) {
    log_lik <- .dwald_full(t, drift = drift[response], bound = b, A = A,
                           s = s, log = TRUE)
    for (j in seq_len(K)) {
      is_loser <- (j != response)
      if (!any(is_loser)) next
      log_lik[is_loser] <- log_lik[is_loser] +
        .pwald_full(t[is_loser], drift = drift[j], bound = b[is_loser],
                    A = A[is_loser], s = s[is_loser], lower.tail = FALSE,
                    log.p = TRUE)
    }
  } else {
    zero_idx <- A == 0
    log_lik <- numeric(length(t))

    if (any(zero_idx)) {
      log_lik[zero_idx] <- .drdm(
        rt[zero_idx], response[zero_idx], drift,
        b[zero_idx], A = 0, ndt[zero_idx], s[zero_idx], log = TRUE
      )
    }
    if (any(!zero_idx)) {
      log_lik[!zero_idx] <- .drdm(
        rt[!zero_idx], response[!zero_idx], drift,
        b[!zero_idx], A[!zero_idx], ndt[!zero_idx], s[!zero_idx], log = TRUE
      )
    }
  }

  if (log) log_lik else exp(log_lik)
}

#' @rdname rdm_dist
#' @export
rrdm <- function(n, drift, gap, ndt, s = 1, sp = 0) {
  validate_rdm_parameters(drift, gap, ndt, s, sp)
  b <- gap + sp
  A <- sp
  .rrdm(n, drift, b, A, ndt, s)
}

.rrdm <- function(n, drift, b, A, ndt, s) {
  K <- length(drift)

  if (A == 0) {
    ft <- matrix(
      .rwald_ig(n * K, drift = rep(drift, each = n),
                bound = b, s = s),
      nrow = n, ncol = K
    )
  } else {
    start <- matrix(stats::runif(n * K, min = 0, max = A), nrow = n, ncol = K)
    ft <- matrix(NA_real_, nrow = n, ncol = K)
    for (j in seq_len(K)) {
      ft[, j] <- .rwald_ig(n, drift = drift[j], bound = b - start[, j], s = s)
    }
  }

  winner <- apply(ft, 1, which.min)
  data.frame(rt = apply(ft, 1, min) + ndt, response = winner)
}

#' @rdname rdm_dist
#' @export
prdm <- function(q, drift, gap, ndt, s = 1, sp = 0,
                 lower.tail = TRUE, log.p = FALSE) {
  validate_rdm_parameters(drift, gap, ndt, s, sp)
  K <- length(drift)
  t <- q - ndt
  b <- gap + sp
  A <- sp

  log_surv <- numeric(length(t))
  if (A == 0) {
    for (j in seq_len(K)) {
      log_surv <- log_surv +
        .pwald(t, drift = drift[j], bound = b, s = s,
               lower.tail = FALSE, log.p = TRUE)
    }
  } else {
    for (j in seq_len(K)) {
      log_surv <- log_surv +
        .pwald_full(t, drift = drift[j], bound = b, A = A, s = s,
                    lower.tail = FALSE, log.p = TRUE)
    }
  }
  log_p <- log(1 - exp(log_surv))

  if (!lower.tail) log_p <- log(1 - exp(log_p))
  if (log.p) log_p else exp(log_p)
}

#' @rdname rdm_dist
#' @export
qrdm <- function(p, drift, gap, ndt, s = 1, sp = 0,
                 lower.tail = TRUE, log.p = FALSE) {
  validate_rdm_parameters(drift, gap, ndt, s, sp)
  if (log.p) p <- exp(p)
  if (!lower.tail) p <- 1 - p

  b <- gap + sp
  A <- sp
  vapply(p, function(pi) {
    if (pi <= 0) return(ndt)
    if (pi >= 1) return(Inf)
    cdf_fn <- function(q) {
      prdm(q, drift = drift, gap = gap, ndt = ndt, s = s, sp = sp) - pi
    }
    upper <- ndt + max(b / drift) * 5
    stats::uniroot(cdf_fn, interval = c(ndt + 1e-10, upper),
                   tol = 1e-8)$root
  }, numeric(1))
}

validate_rdm_parameters <- function(drift, gap, ndt, s, sp) {
  stopif(any(drift <= 0), "drift rates must be positive.")
  stopif(any(gap <= 0), "gap (threshold gap) must be positive.")
  stopif(any(ndt < 0), "ndt (non-decision time) must be non-negative.")
  stopif(any(s <= 0), "s (diffusion constant) must be positive.")
  stopif(any(sp < 0), "sp (maximum starting point) must be non-negative.")
}


# Michael-Schucany-Haas algorithm for inverse Gaussian
.rwald_ig <- function(n, drift, bound, s) {
  mu_ig <- bound / drift
  lambda_ig <- (bound / s)^2
  y <- stats::rchisq(n, df = 1)
  x <- mu_ig + (mu_ig^2 * y -
    mu_ig * sqrt(4 * mu_ig * lambda_ig * y + mu_ig^2 * y^2)) /
    (2 * lambda_ig)
  u <- stats::runif(n)
  ifelse(u <= mu_ig / (mu_ig + x), x, mu_ig^2 / x)
}


.rdm_full_pdf_raw <- function(t, drift, bound, A, s) {
  s_sqrt_t <- s * sqrt(t)
  alpha <- (bound - A - t * drift) / s_sqrt_t
  beta <- (bound - t * drift) / s_sqrt_t

  (1 / A) * (
    -drift * stats::pnorm(alpha) +
      (s / sqrt(t)) * stats::dnorm(alpha) +
      drift * stats::pnorm(beta) -
      (s / sqrt(t)) * stats::dnorm(beta)
  )
}

.rdm_full_cdf_raw <- function(t, drift, bound, A, s) {
  s2 <- s^2
  sqrt_t <- sqrt(t)
  bA <- bound - A
  alpha1 <- (drift * t - bound) / (s * sqrt_t)
  alpha2 <- (drift * t - bA) / (s * sqrt_t)
  beta1 <- -(drift * t + bound) / (s * sqrt_t)
  beta2 <- -(drift * t + bA) / (s * sqrt_t)

  use_limit <- abs(drift) < 1e-10
  cdf_val <- numeric(length(t))

  if (any(!use_limit)) {
    idx <- !use_limit
    cdf_val[idx] <-
      (1 / (2 * drift * A)) *
        (stats::pnorm(alpha2[idx]) - stats::pnorm(alpha1[idx])) +
      (s * sqrt_t[idx] / A) *
        (alpha2[idx] * stats::pnorm(alpha2[idx]) -
           alpha1[idx] * stats::pnorm(alpha1[idx])) -
      (1 / (2 * drift * A)) *
        (exp(2 * drift * bA / s2) * stats::pnorm(beta2[idx]) -
           exp(2 * drift * bound / s2) * stats::pnorm(beta1[idx])) +
      (s * sqrt_t[idx] / A) *
        (stats::dnorm(alpha2[idx]) - stats::dnorm(alpha1[idx]))
  }

  if (any(use_limit)) {
    idx <- use_limit
    a1_0 <- -bound / (s * sqrt_t[idx])
    a2_0 <- -bA / (s * sqrt_t[idx])
    cdf_val[idx] <-
      (s * sqrt_t[idx] / A) *
        (a2_0 * stats::pnorm(a2_0) - a1_0 * stats::pnorm(a1_0) +
           stats::dnorm(a2_0) - stats::dnorm(a1_0))
  }

  cdf_val
}

.rdm_full_surv_antiderivative <- function(u, t, drift, s) {
  q <- s^2 / (2 * drift)
  s_sqrt_t <- s * sqrt(t)
  drift_t <- drift * t
  y <- (u - drift_t) / s_sqrt_t
  z <- -(drift_t + u) / s_sqrt_t

  (u - drift_t - q) * stats::pnorm(y) +
    s_sqrt_t * stats::dnorm(y) -
    q * exp(2 * drift * u / (s^2)) * stats::pnorm(z)
}

.rdm_full_surv_raw <- function(t, drift, bound, A, s) {
  (
    .rdm_full_surv_antiderivative(bound, t, drift, s) -
      .rdm_full_surv_antiderivative(bound - A, t, drift, s)
  ) / A
}

# Tillman et al. (2020), Eq. 5
.dwald_full <- function(t, drift, bound, A, s, log = TRUE) {
  s_sqrt_t <- s * sqrt(t)
  alpha <- (bound - A - t * drift) / s_sqrt_t
  beta <- (bound - t * drift) / s_sqrt_t

  use_tail <- alpha > 0
  log_pdf <- rep(NA_real_, length(t))

  if (any(use_tail)) {
    idx <- use_tail
    log_term1 <- log(drift) + .log_normal_cdf_diff(alpha[idx], beta[idx])
    log_term2 <- log(s / sqrt(t[idx])) + .logdiffexp(
      stats::dnorm(alpha[idx], log = TRUE),
      stats::dnorm(beta[idx], log = TRUE)
    )
    log_pdf[idx] <- .logsumexp2(log_term1, log_term2) - log(A)
  }

  if (any(!use_tail)) {
    idx <- !use_tail
    pdf_val <- .rdm_full_pdf_raw(t[idx], drift, bound, A, s)
    log_pdf[idx] <- log(pdf_val)
  }

  if (log) log_pdf else exp(log_pdf)
}


# Tillman et al. (2020), Appendix A
.pwald_full <- function(t, drift, bound, A, s, lower.tail = TRUE,
                        log.p = TRUE) {
  cdf_val <- .rdm_full_cdf_raw(t, drift, bound, A, s)

  if (lower.tail) {
    log_p <- rep(-Inf, length(t))
    use_cdf <- cdf_val > 0 & cdf_val < 1 & cdf_val >= 0.5
    log_p[use_cdf] <- log(cdf_val[use_cdf])

    need_surv <- !use_cdf
    if (any(need_surv)) {
      idx <- which(need_surv)
      surv_val <- .rdm_full_surv_raw(t[idx], drift, bound, A, s)
      use_surv <- surv_val >= 0 & surv_val < 1
      log_p[idx[use_surv]] <- log1p(-surv_val[use_surv])
      use_fallback <- !use_surv & cdf_val[idx] > 0 & cdf_val[idx] < 1
      log_p[idx[use_fallback]] <- log(cdf_val[idx[use_fallback]])
      log_p[idx[!use_surv & cdf_val[idx] >= 1]] <- 0
    }
  } else {
    log_p <- rep(0, length(t))
    use_cdf <- cdf_val > 0 & cdf_val < 0.5
    log_p[use_cdf] <- log1p(-cdf_val[use_cdf])

    need_surv <- !use_cdf & cdf_val > 0
    if (any(need_surv)) {
      idx <- which(need_surv)
      surv_val <- .rdm_full_surv_raw(t[idx], drift, bound, A, s)
      use_surv <- surv_val > 0 & surv_val < 1
      log_p[idx[use_surv]] <- log(surv_val[use_surv])
      use_fallback <- !use_surv & cdf_val[idx] >= 0 & cdf_val[idx] < 1
      log_p[idx[use_fallback]] <- log1p(-cdf_val[idx[use_fallback]])
      log_p[idx[!use_surv & cdf_val[idx] >= 1]] <- -Inf
    }
  }

  if (log.p) log_p else exp(log_p)
}

############################################################################# !
# SIGNAL DETECTION THEORY (SDT) — SHARED NUMERICS                        ####
############################################################################# !

# SDT distribution registry: single source of truth for all CDF/quantile logic
# Each entry: cdf, qf (quantile function), pdf (density, the derivative of cdf),
# lcdf/lccdf (log CDF and log complementary CDF), and qf_label (axis label for
# the inverse-CDF transformed ROC). The lcdf/lccdf entries mirror the Stan
# dispatchers in inst/stan_chunks/sdt_dist_funs.stan branch for branch, so the
# two implementations can be read side by side.
#
# The list position defines the integer dist_type code passed to Stan --
# reordering entries changes the R <-> Stan contract.
#
# gumbel_min / gumbel_max follow the extreme-value convention: gumbel_min is
# the smallest-extreme-value (cloglog) distribution, gumbel_max the largest
# (loglog, i.e. evd::pgumbel). Taking the max of gumbel_max variates is what
# yields the m-AFC softmax; the ranking Gamma-ratio kernel is the gumbel_min
# result. Swapping these labels silently fits the mirror model.
.sdt_dists <- list(
  normal = list(
    cdf = pnorm,
    qf = qnorm,
    pdf = dnorm,
    lcdf = function(x) pnorm(x, log.p = TRUE),
    lccdf = function(x) pnorm(x, lower.tail = FALSE, log.p = TRUE),
    qf_label = "z"
  ),
  gumbel_min = list(
    cdf = function(x) 1 - exp(-exp(x)),
    qf = function(p) log(-log(1 - p)),
    pdf = function(x) exp(x - exp(x)),
    lcdf = function(x) log1m_exp(-exp(x)),
    lccdf = function(x) -exp(x),
    qf_label = "cloglog"
  ),
  gumbel_max = list(
    cdf = function(x) exp(-exp(-x)),
    qf = function(p) -log(-log(p)),
    pdf = function(x) exp(-x - exp(-x)),
    lcdf = function(x) -exp(-x),
    lccdf = function(x) log1m_exp(-exp(-x)),
    qf_label = "loglog"
  ),
  logistic = list(
    cdf = plogis,
    qf = qlogis,
    pdf = dlogis,
    lcdf = function(x) plogis(x, log.p = TRUE),
    lccdf = function(x) plogis(x, lower.tail = FALSE, log.p = TRUE),
    qf_label = "logit"
  )
)

# Internal CDF helpers for SDT distributions. All vectorized over eta.
# Prefer the log-scale pair inside likelihoods: the probability scale
# underflows to 0 or 1 in the tails, where Stan stays finite.
.sdt_cdf <- function(eta, dist) {
  .sdt_dists[[dist]]$cdf(eta)
}

.sdt_log_cdf <- function(eta, dist) {
  .sdt_dists[[dist]]$lcdf(eta)
}

.sdt_log_ccdf <- function(eta, dist) {
  .sdt_dists[[dist]]$lccdf(eta)
}


# Probability of responding "old"/"signal" under the SDT decision rule: the
# evidence exceeds the criterion. `dist` names the distribution of the evidence
# itself, so this is its survival function; .sdt_eta() returns the distance from
# the distribution to the criterion, hence the sign flip. For symmetric
# distributions S(-eta) == F(eta) and the flip is invisible, which is why it
# only bites for the extreme-value distributions.
.sdt_log_p_old <- function(eta, dist) {
  .sdt_log_ccdf(-eta, dist)
}

.sdt_log_p_new <- function(eta, dist) {
  .sdt_log_cdf(-eta, dist)
}


# Internal: root-mean-square of the noise and signal scales, in noise units.
# Sensitivity is reported as d_a = separation / this factor, which weights the
# two distributions equally instead of privileging the noise distribution. The
# factor is 1 whenever sdratio is 1, so everything below is a no-op for an
# equal-variance fit. sdratio arrives on the natural scale (the model uses a log
# link, so brms and get_dpar() have already applied the inverse link).
.sdt_rms_scale <- function(sdratio) {
  sqrt((1 + sdratio^2) / 2)
}


# Internal: compute SDT decision variable (eta)
# Shared by density, random generation, and log_lik across versions
# `d` is the balanced sensitivity index d_a; the separation between the
# distributions in noise units is d * .sdt_rms_scale(sdratio), which is d itself
# for EV-SDT (sdratio = 1). The criterion is NOT rescaled: it stays on the
# noise-standardized axis, so eta is unchanged for any equal-variance fit.
# All arguments are vectorized (recycled to common length)
.sdt_eta <- function(d, criterion, stimulus, sdratio = 1) {
  shift <- d * .sdt_rms_scale(sdratio) / 2 * (2 * stimulus - 1)
  # sdratio^(stimulus == 1) scales the signal by sdratio and the noise by 1,
  # broadcasting whether stimulus is a per-observation vector (likelihood) or a
  # scalar with sdratio a vector of draws (ROC points) -- unlike ifelse(), whose
  # result length follows the scalar condition and would drop all but sdratio[1].
  scale <- sdratio^(stimulus == 1)
  (shift - criterion) / scale
}


.validate_sdt_rates <- function(hit_rate, fa_rate) {
  stopif(anyNA(hit_rate) || anyNA(fa_rate),
         "hit_rate and fa_rate must not contain missing values")
  stopif(any(hit_rate <= 0 | hit_rate >= 1),
         "hit_rate must be between 0 and 1 (exclusive)")
  stopif(any(fa_rate <= 0 | fa_rate >= 1),
         "fa_rate must be between 0 and 1 (exclusive)")
}


#' @title Utility functions for Signal Detection Theory
#'
#' @description Compute sensitivity and criterion from hit and false alarm
#'   rates for different SDT distribution families. A single (hit, false alarm)
#'   pair cannot identify the signal-to-noise SD ratio, so both quantities are
#'   the equal-variance values; see [sdt_yn()] for the unequal-variance
#'   model.
#'
#' @name SDTdist
#'
#' @param hit_rate Numeric. Proportion of hits (P("old" | signal)).
#' @param fa_rate Numeric. Proportion of false alarms (P("old" | noise)).
#' @param dist Character. The distribution assumed for the latent evidence,
#'   given here by its cumulative distribution function:
#'   \itemize{
#'     \item "normal" (default): Gaussian, \eqn{\Phi(x)}
#'     \item "gumbel_min": smallest extreme value, \eqn{1 - \exp(-\exp(x))}
#'       (the complementary log-log distribution)
#'     \item "gumbel_max": largest extreme value, \eqn{\exp(-\exp(-x))}
#'       (the log-log distribution, as in \code{evd::pgumbel})
#'     \item "logistic": \eqn{1 / (1 + \exp(-x))}
#'   }
#'
#' @references
#' Green, D. M., & Swets, J. A. (1966). \emph{Signal detection theory and
#'   psychophysics}. Wiley.
#'
#' @keywords distribution
NULL


#' @rdname SDTdist
#' @return `sdt_d` returns the distance between the signal and noise
#'   distributions on the latent evidence axis, obtained by inverting the
#'   decision rule "respond old when the evidence exceeds the criterion":
#'   \eqn{Q(1 - FA) - Q(1 - H)}, where \eqn{Q} is the quantile function of
#'   `dist`. For `dist = "normal"` this reduces to the familiar
#'   \eqn{d' = \Phi^{-1}(H) - \Phi^{-1}(FA)}. Because one operating point implies
#'   equal variance, this matches the `d` parameter of [sdt_yn()] whenever
#'   `sdratio` is at its default.
#' @export
#' @examples
#' # Compute d from hit and false alarm rates (Gaussian SDT)
#' sdt_d(hit_rate = 0.8, fa_rate = 0.2, dist = "normal")
#'
#' # The extreme-value analogue
#' sdt_d(hit_rate = 0.75, fa_rate = 0.25, dist = "gumbel_min")
sdt_d <- function(hit_rate, fa_rate,
                  dist = c("normal", "gumbel_min", "gumbel_max",
                           "logistic")) {
  dist <- match.arg(dist)
  .validate_sdt_rates(hit_rate, fa_rate)
  qf <- .sdt_dists[[dist]]$qf
  qf(1 - fa_rate) - qf(1 - hit_rate)
}


#' @rdname SDTdist
#' @return `sdt_criterion` returns the criterion (response bias) on the
#'   centred, noise-standardized evidence axis used by [sdt_yn()], where the
#'   noise and signal distributions sit at -d'/2 and +d'/2:
#'   \eqn{(Q(1 - FA) + Q(1 - H)) / 2}. For `dist = "normal"` this reduces to
#'   the familiar \eqn{-(\Phi^{-1}(H) + \Phi^{-1}(FA)) / 2}.
#' @export
#' @examples
#' # Compute criterion from hit and false alarm rates
#' sdt_criterion(hit_rate = 0.8, fa_rate = 0.2, dist = "normal")
sdt_criterion <- function(hit_rate, fa_rate,
                          dist = c("normal", "gumbel_min", "gumbel_max",
                                   "logistic")) {
  dist <- match.arg(dist)
  .validate_sdt_rates(hit_rate, fa_rate)
  qf <- .sdt_dists[[dist]]$qf
  (qf(1 - fa_rate) + qf(1 - hit_rate)) / 2
}


############################################################################# !
# BINARY SDT DISTRIBUTION FUNCTIONS                                       ####
############################################################################# !

#' @title Distribution functions for Yes/No SDT
#'
#' @description Density and random generation for the yes/no signal detection
#'   theory model, where the response is the number of "old"/"signal" responses
#'   out of a fixed number of trials (a binomial likelihood).
#'
#' @name sdt_yn_dist
#'
#' @param n_old Integer vector. Number of "old"/"signal" responses.
#' @param n_trials Integer vector. Total number of trials per cell.
#' @param stimulus Integer vector (0/1). Stimulus type: 0 = noise, 1 = signal.
#' @param d Numeric. Sensitivity: the balanced discriminability index
#'   \eqn{d_a}, which equals \eqn{d'} when `sdratio` is 1. The separation
#'   between the distributions in noise units is `d * sqrt((1 + sdratio^2) / 2)`.
#' @param criterion Numeric. Response bias (decision boundary location), on the
#'   noise-standardized axis.
#' @param sdratio Numeric. Ratio of signal to noise standard deviations
#'   (default 1, i.e., equal variance). Must be positive. Note that this is the
#'   natural scale: the `sdratio` parameter of [sdt_yn()] is sampled on the log
#'   scale, so it corresponds to `log(sdratio)` here.
#' @inheritParams SDTdist
#' @param log Logical. If `TRUE`, returns log-density (default `FALSE`).
#' @param n Integer. Number of observations to generate. `n_trials`,
#'   `stimulus`, and the model parameters are recycled to this length.
#'
#' @return `dsdt_yn` returns the (log-)density (binomial probability).
#'   `rsdt_yn` returns an integer vector with the number of "old"/"signal"
#'   responses per observation.
#'
#' @references
#' Green, D. M., & Swets, J. A. (1966). \emph{Signal detection theory and
#'   psychophysics}. Wiley.
#'
#' @keywords distribution
#' @export
#' @examples
#' # Density of yes/no SDT data
#' dsdt_yn(n_old = 80, n_trials = 100, stimulus = 1,
#'         d = 1.5, criterion = 0.2)
#'
#' # Vectorized over observations
#' dsdt_yn(n_old = c(30, 80), n_trials = c(100, 100),
#'         stimulus = c(0, 1), d = 1.5, criterion = 0.2,
#'         log = TRUE)
dsdt_yn <- function(n_old, n_trials, stimulus, d, criterion,
                    sdratio = 1,
                    dist = c("normal", "gumbel_min", "gumbel_max", "logistic"),
                    log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(n_old < 0), "n_old must be non-negative")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(n_old > n_trials), "n_old must not exceed n_trials")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  eta <- .sdt_eta(d, criterion, stimulus, sdratio)
  # assembled on the log scale to match sdt_yn_lpmf: the probability scale
  # underflows to 0 or 1 in the tails, which would return -Inf here while Stan
  # stays finite, silently poisoning log_lik() and loo()
  out <- lchoose(n_trials, n_old) +
    times_nonzero(n_old, .sdt_log_p_old(eta, dist)) +
    times_nonzero(n_trials - n_old, .sdt_log_p_new(eta, dist))
  if (log) out else exp(out)
}


#' @rdname sdt_yn_dist
#' @export
#' @examples
#' # Generate yes/no SDT data for a design
#' dat <- expand.grid(id = 1:20, stimulus = c(0L, 1L))
#' dat$n_trials <- 100L
#' dat$n_old <- rsdt_yn(nrow(dat), dat$n_trials, dat$stimulus,
#'                      d = 1.5, criterion = 0.2)
#' head(dat)
rsdt_yn <- function(n, n_trials, stimulus, d, criterion,
                    sdratio = 1,
                    dist = c("normal", "gumbel_min", "gumbel_max", "logistic")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  eta <- .sdt_eta(d, criterion, stimulus, sdratio)
  stats::rbinom(n, n_trials, exp(.sdt_log_p_old(eta, dist)))
}


############################################################################# !
# M-AFC SDT DISTRIBUTION FUNCTIONS                                        ####
############################################################################# !

# Quadrature tables for .mafc_pc_r, mirroring the Stan tables in
# inst/stan_chunks/sdt_mafc_funs.stan: 40-point Gauss-Hermite (normal) and
# 64-point Gauss-Legendre on [0, 1] (logistic)
.mafc_gh_nodes <- c(
  -1.14533778415487379e+01, -1.04815605346742640e+01, -9.67355636693402765e+00, -8.94950454385556249e+00,
  -8.27894062365948535e+00, -7.64616376454146440e+00, -7.04173840645382576e+00, -6.45942337758375906e+00,
  -5.89480567537201416e+00, -5.34460544572008622e+00, -4.80628719209386723e+00, -4.27782615636274777e+00,
  -3.75755977616898207e+00, -3.24408873299986844e+00, -2.73620834046542960e+00, -2.23285921863486791e+00,
  -1.73309059063171489e+00, -1.23603200479915287e+00, -7.40870725285924792e-01, -2.46832896022723958e-01,
   2.46832896022727510e-01,  7.40870725285931897e-01,  1.23603200479916175e+00,  1.73309059063172377e+00,
   2.23285921863487502e+00,  2.73620834046543315e+00,  3.24408873299987022e+00,  3.75755977616898384e+00,
   4.27782615636274954e+00,  4.80628719209387523e+00,  5.34460544572008622e+00,  5.89480567537201683e+00,
   6.45942337758376706e+00,  7.04173840645382842e+00,  7.64616376454145907e+00,  8.27894062365947647e+00,
   8.94950454385555538e+00,  9.67355636693403120e+00,  1.04815605346742657e+01,  1.14533778415487308e+01
)
.mafc_gh_weights <- c(
   1.46183987386930516e-29,  4.82046794020072741e-25,  1.44860943155167746e-21,  1.12227520682703716e-18,
   3.38985344324777725e-16,  4.96808852919722085e-14,  4.03763858169491567e-12,  1.98911852602780986e-10,
   6.32589718854883025e-09,  1.36034242157482606e-07,  2.04889743608149897e-06,  2.22117714324753619e-05,
   1.77072928799239520e-04,  1.05587901690180051e-03,  4.77354488182319455e-03,  1.65378441425691192e-02,
   4.42745552022761890e-02,  9.21765791700618065e-02,  1.49921111763569481e-01,  1.91059009661991935e-01,
   1.91059009661987633e-01,  1.49921111763571979e-01,  9.21765791700600856e-02,  4.42745552022768551e-02,
   1.65378441425699553e-02,  4.77354488182340705e-03,  1.05587901690182349e-03,  1.77072928799244128e-04,
   2.22117714324759446e-05,  2.04889743608150575e-06,  1.36034242157490811e-07,  6.32589718854897914e-09,
   1.98911852602780831e-10,  4.03763858169524929e-12,  4.96808852919782859e-14,  3.38985344324820570e-16,
   1.12227520682709321e-18,  1.44860943155158925e-21,  4.82046794020079904e-25,  1.46183987386941726e-29
)
.mafc_gl_nodes <- c(
  3.47479132114081324e-04, 1.82994161402261213e-03, 4.49331426162824510e-03, 8.33187305768723352e-03,
  1.33365861050445123e-02, 1.94956001739736706e-02, 2.67943125707985619e-02, 3.52154139340299377e-02,
  4.47389314607484767e-02, 5.53422770024430966e-02, 6.70003009229536151e-02, 7.96853518737098421e-02,
  9.33673424386013417e-02, 1.08013820528329307e-01, 1.23590046369734252e-01, 1.40059074914194670e-01,
  1.57381843472883531e-01, 1.75517264372671455e-01, 1.94422322413803195e-01, 2.14052176898682944e-01,
  2.34360267990052940e-01, 2.55298427146473550e-01, 2.76816991373267984e-01, 2.98864921018004326e-01,
  3.21389920831166132e-01, 3.44338564004894487e-01, 3.67656418895616288e-01, 3.91288178129996389e-01,
  4.15177789788003682e-01, 4.39268590351939658e-01, 4.63503439106100479e-01, 4.87824853668287650e-01,
  5.12175146331712128e-01, 5.36496560893899632e-01, 5.60731409648060231e-01, 5.84822210211996207e-01,
  6.08711821870003611e-01, 6.32343581104383823e-01, 6.55661435995105624e-01, 6.78610079168834091e-01,
  7.01135078981995896e-01, 7.23183008626732016e-01, 7.44701572853526450e-01, 7.65639732009947283e-01,
  7.85947823101317056e-01, 8.05577677586196583e-01, 8.24482735627328656e-01, 8.42618156527116580e-01,
  8.59940925085805441e-01, 8.76409953630265970e-01, 8.91986179471670804e-01, 9.06632657561398769e-01,
  9.20314648126290269e-01, 9.32999699077046385e-01, 9.44657722997557014e-01, 9.55261068539251412e-01,
  9.64784586065969840e-01, 9.73205687429201438e-01, 9.80504399826026884e-01, 9.86663413894955488e-01,
  9.91668126942312989e-01, 9.95506685738372088e-01, 9.98170058385977610e-01, 9.99652520867886141e-01
)
.mafc_gl_weights <- c(
  8.91640360848292403e-04, 2.07351663028077990e-03, 3.25222898448934228e-03, 4.42337991318164214e-03,
  5.58406973006490056e-03, 6.73152394835961187e-03, 7.86301523801327153e-03, 8.97585788784879823e-03,
  1.00674115767644488e-02, 1.11350869041918748e-02, 1.21763512843553277e-02, 1.31887348575272928e-02,
  1.41698363071303297e-02, 1.51173285362008816e-02, 1.60289641774256156e-02, 1.69025809185709350e-02,
  1.77361066284417446e-02, 1.85275642701207242e-02, 1.92750765893085693e-02, 1.99768705663597619e-02,
  2.06312816213114793e-02, 2.12367575618269550e-02, 2.17918622646615483e-02, 2.22952790818779396e-02,
  2.27458139637090571e-02, 2.31423982906572012e-02, 2.34840914081049928e-02, 2.37700828574146442e-02,
  2.39996942982292662e-02, 2.41723811174017686e-02, 2.42877337207512492e-02, 2.43454785045694837e-02,
  2.43454785045695184e-02, 2.42877337207515927e-02, 2.41723811174016194e-02, 2.39996942982290164e-02,
  2.37700828574152270e-02, 2.34840914081047535e-02, 2.31423982906576141e-02, 2.27458139637086477e-02,
  2.22952790818782449e-02, 2.17918622646617877e-02, 2.12367575618269445e-02, 2.06312816213118297e-02,
  1.99768705663600533e-02, 1.92750765893081426e-02, 1.85275642701202004e-02, 1.77361066284411686e-02,
  1.69025809185707407e-02, 1.60289641774257301e-02, 1.51173285362012598e-02, 1.41698363071297347e-02,
  1.31887348575274056e-02, 1.21763512843555601e-02, 1.11350869041916285e-02, 1.00674115767651357e-02,
  8.97585788784880864e-03, 7.86301523801245968e-03, 6.73152394835926579e-03, 5.58406973006549817e-03,
  4.42337991318194831e-03, 3.25222898448917618e-03, 2.07351663028124350e-03, 8.91640360848207835e-04
)

# R-side probability correct for m-AFC, mirroring the Stan mafc_pc function.
# Taking the max of gumbel_max variates is what yields the softmax, so that is
# the branch with the closed form; gumbel_min gives the closed-form Gamma ratio.
# normal uses 40-point Gauss-Hermite quadrature (closed form Phi(d'/sqrt(2))
# at m = 2), logistic uses 64-point Gauss-Legendre on the probability scale.
# Vectorized over d and m (recycled to a common length). The rep(each =)
# factor aligns the per-observation exponent m - 1 with the column-major
# layout of the nodes-by-observations matrix from outer().
.mafc_pc_r <- function(d, m, dist = "normal") {
  if (dist == "gumbel_max") {
    return(1 / (1 + (m - 1) * exp(-d)))
  }
  if (dist == "gumbel_min") {
    return(exp(lgamma(1 + exp(-d)) + lgamma(m) - lgamma(m + exp(-d))))
  }

  n <- max(length(d), length(m))
  d <- rep_len(d, n)
  m <- rep_len(m, n)

  if (dist == "normal") {
    out <- stats::pnorm(d / sqrt(2))
    quad <- m != 2L
    if (any(quad)) {
      log_cdf <- stats::pnorm(outer(.mafc_gh_nodes, d[quad], "+"),
                              log.p = TRUE)
      log_terms <- log(.mafc_gh_weights) +
        log_cdf * rep(m[quad] - 1, each = length(.mafc_gh_nodes))
      out[quad] <- exp(matrixStats::colLogSumExps(log_terms))
    }
    return(out)
  }

  cdf_mat <- .sdt_dists[[dist]]$cdf(
    outer(.sdt_dists[[dist]]$qf(.mafc_gl_nodes), d, "+")
  )
  colSums(.mafc_gl_weights * cdf_mat^rep(m - 1, each = length(.mafc_gl_nodes)))
}


# Category probabilities from thresholds: F(thresholds) differenced into K
# interval masses. `d` is d_a, so the separation in noise units is
# d * .sdt_rms_scale(sdratio); the thresholds are NOT rescaled, they stay on the
# noise-standardized axis. sdratio is the signal/noise SD ratio on the natural
# scale, and the unequal-variance scaling of signal trials lives here alone (the
# Stan counterpart is sdt_rating_logmu_cat). Vectorized over observations:
# thresholds may be an n-by-(K-1) matrix (or a vector, recycled across rows)
# and d/sdratio/stimulus vectors. Returns an n-by-K matrix, or a length-K
# vector when all inputs describe a single observation.
.sdt_category_probs <- function(thresholds, d, sdratio, stimulus, dist) {
  thr <- rbind(thresholds)
  dimnames(thr) <- NULL
  n <- max(nrow(thr), length(d), length(sdratio), length(stimulus))
  if (nrow(thr) != n) thr <- thr[rep_len(seq_len(nrow(thr)), n), , drop = FALSE]
  stimulus <- rep_len(stimulus, n)
  sdratio <- rep_len(sdratio, n)

  shift <- rep_len(d, n) * .sdt_rms_scale(sdratio) / 2 * (2 * stimulus - 1)
  scale <- ifelse(stimulus == 1, sdratio, 1)
  cum_p <- .sdt_cdf((thr - shift) / scale, dist)

  probs <- cbind(cum_p, 1) - cbind(0, cum_p)
  probs <- pmax(probs, .Machine$double.eps)
  probs <- probs / rowSums(probs)
  if (n == 1L && !is.matrix(thresholds)) probs[1L, ] else probs
}


# Dual-process category probabilities (Yonelinas, 1994): recollection adds mass
# to the most-confident category -- old items recollected as old (Ro) load the
# top category, new items recall-rejected (Rn) load the bottom one -- on top of
# the familiarity SDT probabilities. Ro/Rn are probabilities here; the model
# entry points map inv_logit(linear) before calling, and fix them near 0 to
# recover standard SDT. `d` is the familiarity distributions' d_a: recollection
# is a separate threshold process, so the d_a scaling belongs to the familiarity
# SDT process alone and is applied by .sdt_category_probs() below.
# Vectorized over observations like .sdt_category_probs:
# thresholds may be an n-by-(K-1) matrix and the parameters vectors.
.sdt_dpsdt_category_probs <- function(thresholds, d, sdratio, stimulus,
                                      dist, Ro, Rn) {
  probs <- rbind(.sdt_category_probs(thresholds, d, sdratio, stimulus,
                                     dist))
  n <- nrow(probs)
  K <- ncol(probs)
  stimulus <- rep_len(stimulus, n)

  rec    <- ifelse(stimulus == 1, rep_len(Ro, n), rep_len(Rn, n))
  loaded <- cbind(seq_len(n), ifelse(stimulus == 1, K, 1L))
  probs <- (1 - rec) * probs
  probs[loaded] <- probs[loaded] + rec

  probs <- pmax(probs, .Machine$double.eps)
  probs <- probs / rowSums(probs)
  if (n == 1L && !is.matrix(thresholds)) probs[1L, ] else probs
}


# Meta-d' category probabilities (Maniscalco & Lau, 2012): confidence thresholds
# are read off the metacognitive sensitivity metad, then each side of the central
# criterion is rescaled so the summed "old"/"new" mass still matches what the
# type-1 sensitivity d implies. mid uses the Stan central-threshold index so the
# R-side prediction reproduces the likelihood for odd K. Both d and metad are
# d_a indices, and .sdt_rms_scale() converts both to noise-SD units: a shared
# factor leaves the M-ratio metad/d unchanged and keeps the metad = d reduction
# to standard rating SDT exact under unequal variance. Vectorized over
# observations like .sdt_category_probs.
.sdt_metad_category_probs <- function(thresholds, d, metad, stimulus,
                                      sdratio, dist) {
  thr <- rbind(thresholds)
  dimnames(thr) <- NULL
  n <- max(nrow(thr), length(d), length(metad), length(sdratio),
           length(stimulus))
  if (nrow(thr) != n) thr <- thr[rep_len(seq_len(nrow(thr)), n), , drop = FALSE]
  K <- ncol(thr) + 1L
  mid <- (K - 1L) %/% 2L + 1L
  stimulus <- rep_len(stimulus, n)
  sdratio <- rep_len(sdratio, n)

  rms <- .sdt_rms_scale(sdratio)
  d_shift <- rep_len(d, n) * rms / 2 * (2 * stimulus - 1)
  metad_shift <- rep_len(metad, n) * rms / 2 * (2 * stimulus - 1)
  scale <- ifelse(stimulus == 1, sdratio, 1)

  cum_p_metad <- .sdt_cdf((thr - metad_shift) / scale, dist)
  raw_probs <- cbind(cum_p_metad, 1) - cbind(0, cum_p_metad)

  crit <- thr[, mid]
  cdf_d <- .sdt_cdf((crit - d_shift) / scale, dist)
  cdf_metad <- .sdt_cdf((crit - metad_shift) / scale, dist)
  norm <- cbind(matrix(cdf_d / cdf_metad, n, mid),
                matrix((1 - cdf_d) / (1 - cdf_metad), n, K - mid))

  probs <- pmax(raw_probs * norm, .Machine$double.eps)
  probs <- probs / rowSums(probs)
  if (n == 1L && !is.matrix(thresholds)) probs[1L, ] else probs
}


# Assemble ordered thresholds from per-draw interval widths anchored at the
# middle threshold: inc[, j] is the width of the interval between threshold j
# and threshold j + 1. Returns an n-by-K1 matrix.
.sdt_assemble_thresholds <- function(criterion, inc, mid, K1) {
  thr <- matrix(0, length(criterion), K1)
  thr[, mid] <- criterion
  if (mid < K1) {
    thr[, (mid + 1L):K1] <- criterion +
      matrixStats::rowCumsums(inc[, mid:(K1 - 1L), drop = FALSE])
  }
  if (mid > 1L) {
    thr[, (mid - 1L):1L] <- criterion -
      matrixStats::rowCumsums(inc[, (mid - 1L):1L, drop = FALSE])
  }
  thr
}

# Build K-1 ordered thresholds from criterion plus a parameterization-specific
# canonical spread. parsimonious/equidistant use exp(spacing) steps; the log_*
# and softmax types place thresholds from positive distance/ratio deltas so the
# ordering is guaranteed. Vectorized over draws: criterion/spacing may be
# vectors and deltas an n-by-nd matrix (a vector describes a single draw).
# Returns an n-by-(K-1) matrix, or a length-(K-1) vector for a single draw.
# The middle index must match the Stan builders in sdt_rating_funs.stan
# ((K_full - 1) %/% 2 + 1) so R-side prediction reproduces the likelihood for
# odd K; identical for even K.
.sdt_make_thresholds <- function(criterion, n_ratings, threshold_type,
                                 spacing = NULL, deltas = NULL) {
  K1 <- n_ratings - 1L
  mid <- (n_ratings - 1L) %/% 2L + 1L

  n <- max(length(criterion), length(spacing),
           if (is.matrix(deltas)) nrow(deltas) else 0L)
  criterion <- rep_len(criterion, n)
  if (!is.null(spacing)) spacing <- rep_len(spacing, n)
  if (!is.null(deltas)) {
    if (!is.matrix(deltas)) deltas <- matrix(deltas, n, length(deltas),
                                             byrow = TRUE)
    if (nrow(deltas) != n) {
      deltas <- deltas[rep_len(seq_len(nrow(deltas)), n), , drop = FALSE]
    }
  }

  if (threshold_type %in% c("equidistant", "parsimonious")) {
    stopif(is.null(spacing), "spacing is required for {threshold_type} thresholds")
    canonical <- if (threshold_type == "equidistant") {
      seq_len(K1) - mid
    } else {
      log(seq_len(K1) / (n_ratings - seq_len(K1)))
    }
    thr <- criterion + exp(spacing) %o% canonical
  } else if (threshold_type == "softmax") {
    stopif(is.null(spacing), "spacing is required for softmax thresholds")
    n_deltas <- max(0L, n_ratings - 3L)
    if (n_deltas > 0L) {
      stopif(is.null(deltas), "deltas is required for softmax thresholds")
      stopif(ncol(deltas) != n_deltas,
             "deltas must have length n_ratings - 3 = {n_deltas}")
    } else {
      deltas <- matrix(0, n, 0L)
    }

    expl <- cbind(exp(deltas), 1)
    inc <- expl / rowSums(expl) * (n_ratings - 2L) * exp(spacing)
    thr <- .sdt_assemble_thresholds(criterion, inc, mid, K1)
  } else if (threshold_type == "log_ratio") {
    stopif(is.null(deltas), "deltas is required for log_ratio thresholds")
    n_deltas <- n_ratings - 2L
    stopif(ncol(deltas) != n_deltas,
           "deltas must have length n_ratings - 2 = {n_deltas}")
    stopif(n_ratings < 4L, "log_ratio thresholds require n_ratings >= 4")

    # interval mid is the anchor spread; intervals above scale by it, the
    # first interval below sets the below spread, and further intervals below
    # scale by that (Paulewicz & Blaut, 2020)
    inc <- exp(deltas)
    spread_above <- inc[, mid]
    if (mid + 1L <= K1 - 1L) {
      inc[, (mid + 1L):(K1 - 1L)] <-
        inc[, (mid + 1L):(K1 - 1L), drop = FALSE] * spread_above
    }
    if (mid > 1L) {
      spread_below <- inc[, mid - 1L] * spread_above
      inc[, mid - 1L] <- spread_below
      if (mid - 2L >= 1L) {
        inc[, 1L:(mid - 2L)] <- inc[, 1L:(mid - 2L), drop = FALSE] * spread_below
      }
    }
    thr <- .sdt_assemble_thresholds(criterion, inc, mid, K1)
  } else {
    stopif(is.null(deltas), "deltas is required for log_distance thresholds")
    n_deltas <- n_ratings - 2L
    stopif(ncol(deltas) != n_deltas,
           "deltas must have length n_ratings - 2 = {n_deltas}")

    thr <- .sdt_assemble_thresholds(criterion, exp(deltas), mid, K1)
  }

  if (n == 1L) thr[1L, ] else thr
}


#' @title Distribution functions for Confidence Rating SDT
#'
#' @description Density and random generation for confidence rating signal
#'   detection theory models. The response is a vector of counts across K
#'   ordered rating categories (multinomial likelihood).
#'
#' @name sdt_rating_dist
#'
#' @param counts Integer matrix with one row per observation and one column
#'   per rating category, ordered from "definitely noise" (1) to "definitely
#'   signal" (K), or a vector for a single observation.
#' @param stimulus Integer vector (0/1). Stimulus type: 0 = noise, 1 = signal.
#' @param d Numeric vector. Sensitivity: the balanced discriminability index
#'   \eqn{d_a}, which equals \eqn{d'} when `sdratio` is 1. The separation
#'   between the distributions in noise units is `d * sqrt((1 + sdratio^2) / 2)`.
#' @param thresholds Numeric vector of length K-1 with the ordered decision
#'   thresholds, or an n-by-(K-1) matrix with one row per observation. The
#'   thresholds are on the noise-standardized axis and are not rescaled by
#'   `sdratio`.
#' @param sdratio Numeric vector. Ratio of signal to noise standard deviations
#'   (default 1, i.e., equal variance). Must be positive. Note that this is the
#'   natural scale: the `sdratio` parameter of [sdt_rating()] is sampled on the
#'   log scale, so it corresponds to `log(sdratio)` here.
#' @param dist Character. Noise distribution: "normal" (default), "logistic",
#'   "gumbel_min", or "gumbel_max".
#' @param log Logical. If `TRUE`, returns log-density (default `FALSE`).
#' @param n Integer. Number of observations to generate. `n_trials`,
#'   `stimulus`, `thresholds`, and the model parameters are recycled to this
#'   length.
#' @param n_trials Integer vector. Number of trials per observation.
#'
#' @return `dsdt_rating` returns the (log-)density (multinomial probability).
#'   `rsdt_rating` returns an integer matrix with one row per observation and
#'   one rating-count column per category (`r1` ... `rK`).
#'
#' @references
#' Green, D. M., & Swets, J. A. (1966). \emph{Signal detection theory and
#'   psychophysics}. Wiley.
#'
#' Selker, R., van den Bergh, D., Criss, A. H., & Wagenmakers, E.-J. (2019).
#'   Parsimonious estimation of signal detection models from confidence ratings.
#'   \emph{Behavior Research Methods}, \emph{51}(5), 1953--1967.
#'   \doi{10.3758/s13428-019-01231-3}
#'
#' @keywords distribution
#' @export
#' @examples
#' # Density for a single observation (K=4)
#' dsdt_rating(counts = c(5, 15, 25, 55), stimulus = 1,
#'             d = 1.5, thresholds = c(-0.5, 0.0, 0.5))
dsdt_rating <- function(counts, stimulus, d, thresholds,
                        sdratio = 1,
                        dist = c("normal", "gumbel_min", "gumbel_max",
                                 "logistic"),
                        log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(sdratio <= 0), "sdratio must be positive")
  counts <- rbind(counts)
  dimnames(counts) <- NULL
  K <- ncol(counts)
  thr <- rbind(thresholds)
  stopif(ncol(thr) != K - 1,
         "thresholds must have length K - 1 = {K - 1}")
  stopif(any(counts < 0), "counts must be non-negative")

  n <- max(nrow(counts), length(d), length(sdratio), length(stimulus))
  if (nrow(counts) != n) {
    counts <- counts[rep_len(seq_len(nrow(counts)), n), , drop = FALSE]
  }
  stimulus <- rep_len(stimulus, n)
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")

  probs <- rbind(.sdt_category_probs(thr, rep_len(d, n),
                                     rep_len(sdratio, n), stimulus, dist))
  log_dens <- lgamma(rowSums(counts) + 1) - rowSums(lgamma(counts + 1)) +
    rowSums(counts * log(probs))
  if (log) log_dens else exp(log_dens)
}


#' @rdname sdt_rating_dist
#' @export
#' @examples
#' # Generate rating data (K=4) for 10 subjects and both stimulus types
#' dat <- expand.grid(id = 1:10, stimulus = c(0L, 1L))
#' dat <- cbind(dat, rsdt_rating(nrow(dat), 100, dat$stimulus,
#'                               d = 1.5, thresholds = c(-0.5, 0, 0.5)))
#' head(dat)
rsdt_rating <- function(n, n_trials, stimulus, d, thresholds,
                        sdratio = 1,
                        dist = c("normal", "gumbel_min", "gumbel_max",
                                 "logistic")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  n_trials <- rep_len(as.integer(n_trials), n)
  probs <- rbind(.sdt_category_probs(rbind(thresholds), rep_len(d, n),
                                     rep_len(sdratio, n),
                                     rep_len(stimulus, n), dist))

  K <- ncol(probs)
  counts <- matrix(0L, n, K, dimnames = list(NULL, paste0("r", seq_len(K))))
  for (i in seq_len(n)) {
    counts[i, ] <- as.integer(stats::rmultinom(1, n_trials[i], probs[i, ]))
  }
  counts
}


#' @title Distribution functions for dual-process SDT (DPSDT)
#'
#' @description Density and random generation for the dual-process signal
#'   detection model (Yonelinas, 1994). Extends rating SDT with recollection
#'   probabilities `Ro` (old items recollected as old) and `Rn` (new items
#'   recall-rejected) that add mass to the most-confident rating category. These
#'   are the simulation counterparts of the `dpsdt` version of [sdt_rating()];
#'   here `Ro`/`Rn` are supplied directly as probabilities in `[0, 1]`.
#'
#' @name sdt_dpsdt_dist
#'
#' @inheritParams sdt_rating_dist
#' @param Ro Numeric vector in `[0, 1]`. Recollection probability for old
#'   (signal) items.
#' @param Rn Numeric vector in `[0, 1]`. Recollection (recall-to-reject)
#'   probability for new (noise) items.
#'
#' @return `dsdt_dpsdt` returns the (log-)density (multinomial probability).
#'   `rsdt_dpsdt` returns an integer matrix with one row per observation and
#'   one rating-count column per category (`r1` ... `rK`).
#'
#' @references
#' Yonelinas, A. P. (1994). Receiver-operating characteristics in recognition
#'   memory: Evidence for a dual-process model. \emph{Journal of Experimental
#'   Psychology: Learning, Memory, and Cognition}, \emph{20}(6), 1341--1354.
#'   \doi{10.1037/0278-7393.20.6.1341}
#'
#' @keywords distribution
#' @export
#' @examples
#' # Density for a single observation (K=4) with recollection of old items
#' dsdt_dpsdt(counts = c(2, 8, 20, 70), stimulus = 1,
#'            d = 1.5, thresholds = c(-0.5, 0.0, 0.5), Ro = 0.3, Rn = 0)
dsdt_dpsdt <- function(counts, stimulus, d, thresholds, Ro, Rn,
                       sdratio = 1,
                       dist = c("normal", "gumbel_min", "gumbel_max",
                                "logistic"),
                       log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(sdratio <= 0), "sdratio must be positive")
  counts <- rbind(counts)
  dimnames(counts) <- NULL
  K <- ncol(counts)
  thr <- rbind(thresholds)
  stopif(ncol(thr) != K - 1,
         "thresholds must have length K - 1 = {K - 1}")
  stopif(any(counts < 0), "counts must be non-negative")
  stopif(any(Ro < 0 | Ro > 1), "Ro must be a probability in [0, 1]")
  stopif(any(Rn < 0 | Rn > 1), "Rn must be a probability in [0, 1]")

  n <- max(nrow(counts), length(d), length(sdratio), length(stimulus),
           length(Ro), length(Rn))
  if (nrow(counts) != n) {
    counts <- counts[rep_len(seq_len(nrow(counts)), n), , drop = FALSE]
  }
  stimulus <- rep_len(stimulus, n)
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")

  probs <- rbind(.sdt_dpsdt_category_probs(thr, rep_len(d, n),
                                           rep_len(sdratio, n), stimulus, dist,
                                           rep_len(Ro, n), rep_len(Rn, n)))
  log_dens <- lgamma(rowSums(counts) + 1) - rowSums(lgamma(counts + 1)) +
    rowSums(counts * log(probs))
  if (log) log_dens else exp(log_dens)
}


#' @rdname sdt_dpsdt_dist
#' @export
#' @examples
#' # Generate DPSDT rating data (K=4) for 10 subjects and both stimulus types
#' dat <- expand.grid(id = 1:10, stimulus = c(0L, 1L))
#' dat <- cbind(dat, rsdt_dpsdt(nrow(dat), 100, dat$stimulus, d = 1.5,
#'                              thresholds = c(-0.5, 0, 0.5),
#'                              Ro = 0.3, Rn = 0.1))
#' head(dat)
rsdt_dpsdt <- function(n, n_trials, stimulus, d, thresholds, Ro, Rn,
                       sdratio = 1,
                       dist = c("normal", "gumbel_min", "gumbel_max",
                                "logistic")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")
  stopif(any(Ro < 0 | Ro > 1), "Ro must be a probability in [0, 1]")
  stopif(any(Rn < 0 | Rn > 1), "Rn must be a probability in [0, 1]")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  n_trials <- rep_len(as.integer(n_trials), n)
  probs <- rbind(.sdt_dpsdt_category_probs(rbind(thresholds),
                                           rep_len(d, n),
                                           rep_len(sdratio, n),
                                           rep_len(stimulus, n), dist,
                                           rep_len(Ro, n), rep_len(Rn, n)))

  K <- ncol(probs)
  counts <- matrix(0L, n, K, dimnames = list(NULL, paste0("r", seq_len(K))))
  for (i in seq_len(n)) {
    counts[i, ] <- as.integer(stats::rmultinom(1, n_trials[i], probs[i, ]))
  }
  counts
}


#' @title Distribution functions for meta-d' SDT
#'
#' @description Density and random generation for the meta-d' model
#'   (Maniscalco & Lau, 2012). Confidence thresholds are placed using the
#'   metacognitive sensitivity `metad`, then rescaled so the total "old"/"new"
#'   response rates match what type-1 `d` predicts. These are the simulation
#'   counterparts of the `metad` version of [sdt_rating()].
#'
#' @name sdt_metad_dist
#'
#' @inheritParams sdt_rating_dist
#' @param metad Numeric vector. Metacognitive sensitivity (type-2 sensitivity),
#'   on the same balanced \eqn{d_a} scale as `d`, so the M-ratio `metad / d` is
#'   unaffected by `sdratio`. `metad = d` corresponds to ideal metacognition
#'   (recovers rating SDT).
#'
#' @return `dsdt_metad` returns the (log-)density (multinomial probability).
#'   `rsdt_metad` returns an integer matrix with one row per observation and
#'   one rating-count column per category (`r1` ... `rK`).
#'
#' @references
#' Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach for
#'   estimating metacognitive sensitivity from confidence ratings.
#'   \emph{Consciousness and Cognition}, \emph{21}(1), 422--430.
#'   \doi{10.1016/j.concog.2011.09.021}
#'
#' @keywords distribution
#' @export
#' @examples
#' # Density for a single observation (K=4) with imperfect metacognition
#' dsdt_metad(counts = c(5, 15, 25, 55), stimulus = 1,
#'            d = 1.5, thresholds = c(-0.5, 0.0, 0.5), metad = 1.0)
dsdt_metad <- function(counts, stimulus, d, thresholds, metad,
                       sdratio = 1,
                       dist = c("normal", "gumbel_min", "gumbel_max",
                                "logistic"),
                       log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(sdratio <= 0), "sdratio must be positive")
  counts <- rbind(counts)
  dimnames(counts) <- NULL
  K <- ncol(counts)
  thr <- rbind(thresholds)
  stopif(ncol(thr) != K - 1,
         "thresholds must have length K - 1 = {K - 1}")
  stopif(any(counts < 0), "counts must be non-negative")

  n <- max(nrow(counts), length(d), length(metad), length(sdratio),
           length(stimulus))
  if (nrow(counts) != n) {
    counts <- counts[rep_len(seq_len(nrow(counts)), n), , drop = FALSE]
  }
  stimulus <- rep_len(stimulus, n)
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")

  probs <- rbind(.sdt_metad_category_probs(thr, rep_len(d, n),
                                           rep_len(metad, n), stimulus,
                                           rep_len(sdratio, n), dist))
  log_dens <- lgamma(rowSums(counts) + 1) - rowSums(lgamma(counts + 1)) +
    rowSums(counts * log(probs))
  if (log) log_dens else exp(log_dens)
}


#' @rdname sdt_metad_dist
#' @export
#' @examples
#' # Generate meta-d' rating data (K=4) for 10 subjects and both stimulus types
#' dat <- expand.grid(id = 1:10, stimulus = c(0L, 1L))
#' dat <- cbind(dat, rsdt_metad(nrow(dat), 100, dat$stimulus, d = 1.5,
#'                              thresholds = c(-0.5, 0, 0.5), metad = 1.0))
#' head(dat)
rsdt_metad <- function(n, n_trials, stimulus, d, thresholds, metad,
                       sdratio = 1,
                       dist = c("normal", "gumbel_min", "gumbel_max",
                                "logistic")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  n_trials <- rep_len(as.integer(n_trials), n)
  probs <- rbind(.sdt_metad_category_probs(rbind(thresholds),
                                           rep_len(d, n),
                                           rep_len(metad, n),
                                           rep_len(stimulus, n),
                                           rep_len(sdratio, n), dist))

  K <- ncol(probs)
  counts <- matrix(0L, n, K, dimnames = list(NULL, paste0("r", seq_len(K))))
  for (i in seq_len(n)) {
    counts[i, ] <- as.integer(stats::rmultinom(1, n_trials[i], probs[i, ]))
  }
  counts
}


#' @title Distribution functions for m-AFC SDT
#'
#' @description Density and random generation for m-alternative forced choice
#'   signal detection theory (DeCarlo, 2012). Models accuracy in tasks where
#'   one of `m` alternatives contains the signal. Only the `d` parameter
#'   is estimated (no criterion). All arguments are recycled to the length of
#'   the longest one, so passing vectors of `d`, `m`, or `n_trials`
#'   generates (or evaluates) one observation per element.
#'
#' @name sdt_mafc_dist
#'
#' @param n_correct Integer vector. Number of correct responses.
#' @param n_trials Integer vector. Total number of trials per observation.
#' @param m Integer vector. Number of alternatives per observation. Must be
#'   at least 2.
#' @param d Numeric vector. Sensitivity: the distance between the signal and
#'   distractor distributions in SD units. m-AFC assumes a common scale for
#'   the two distributions, so this is the equal-variance case of the balanced
#'   index \eqn{d_a} that [sdt_yn()] reports, where it coincides with \eqn{d'}.
#' @inheritParams SDTdist
#' @param log Logical. If `TRUE`, returns log-density (default `FALSE`).
#' @param n Integer. Number of observations to generate. `n_trials`, `m`, and
#'   `d` are recycled to this length.
#'
#' @return `dsdt_mafc` returns the (log-)density (binomial probability).
#'   `rsdt_mafc` returns an integer vector with the number of correct
#'   responses per observation.
#'
#' @references
#' DeCarlo, L. T. (2012). On a signal detection approach to m-alternative
#'   forced choice with bias, with maximum likelihood and Bayesian approaches
#'   to estimation. \emph{Journal of Mathematical Psychology}, \emph{56}(3),
#'   196--207. \doi{10.1016/j.jmp.2012.02.004}
#'
#' @keywords distribution
#' @export
#' @examples
#' # 4-AFC density
#' dsdt_mafc(n_correct = 80, n_trials = 100, m = 4, d = 1.5)
dsdt_mafc <- function(n_correct, n_trials, m, d,
                      dist = c("normal", "gumbel_min", "gumbel_max",
                               "logistic"),
                      log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(m < 2), "m must be an integer >= 2")

  n <- max(lengths(list(n_correct, n_trials, m, d)))
  n_correct <- rep_len(n_correct, n)
  n_trials <- rep_len(n_trials, n)

  stopif(any(n_correct < 0), "n_correct must be non-negative")
  stopif(any(n_correct > n_trials), "n_correct must not exceed n_trials")

  pc <- .mafc_pc_r(rep_len(d, n), rep_len(as.integer(m), n), dist)
  stats::dbinom(n_correct, n_trials, pc, log = log)
}


#' @rdname sdt_mafc_dist
#' @export
#' @examples
#' # Generate 4-AFC data for 20 subjects with varying sensitivity
#' dat <- data.frame(id = 1:20, n_trials = 200L)
#' dat$n_correct <- rsdt_mafc(nrow(dat), dat$n_trials, m = 4,
#'                            d = rnorm(20, 1.5, 0.4))
#' head(dat)
rsdt_mafc <- function(n, n_trials, m, d,
                      dist = c("normal", "gumbel_min", "gumbel_max",
                               "logistic")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(m < 2), "m must be an integer >= 2")
  stopif(any(n_trials < 1), "n_trials must be positive")

  pc <- .mafc_pc_r(rep_len(d, n), rep_len(as.integer(m), n), dist)
  stats::rbinom(n, n_trials, pc)
}


# Gauss-Hermite rule for the probabilists' weight (the standard normal density),
# built by Golub-Welsch on the Hermite Jacobi matrix so that any node count is
# available without shipping hand-copied constants. Cached, because the
# eigendecomposition is far too slow to repeat inside a likelihood.
.gh_cache <- new.env(parent = emptyenv())

.gh_rule <- function(n) {
  key <- as.character(n)
  cached <- .gh_cache[[key]]
  if (!is.null(cached)) return(cached)
  i <- seq_len(n - 1L)
  jacobi <- matrix(0, n, n)
  jacobi[cbind(i, i + 1L)] <- sqrt(i)
  jacobi[cbind(i + 1L, i)] <- sqrt(i)
  e <- eigen(jacobi, symmetric = TRUE)
  ord <- order(e$values)
  out <- list(nodes = e$values[ord], weights = (e$vectors[1, ord])^2)
  .gh_cache[[key]] <- out
  out
}

# How many nodes the ranking quadrature needs. The integrand gets harder in both
# the set size (the CDF power concentrates the mass in a tail) and the SD ratio
# (a wider signal distribution pushes it further out), and Gauss-Hermite
# converges fast but NON-uniformly, so a single fixed count is either wasteful
# or wrong. Counts were calibrated against adaptive quadrature over
# d_a in [0.3, 3.5]: the equal-variance ladder holds max error below 1e-8, and
# the free-sdratio ladder below 1e-6 across sdratio in [0.5, 2.0]. That interval
# is chosen to match the default normal(0, 0.3) prior on log sdratio, 97.9% of
# which falls inside it -- the wider normal(0, 0.5) this replaced left one prior
# draw in six outside the range the quadrature was verified over. Beyond m = 8
# with a free sdratio even 128 nodes miss the 1e-6 target; check_data warns.
.ranking_gh_n <- function(max_m, free_sdratio) {
  if (free_sdratio) {
    counts <- c(32L, 48L, 64L, 80L, 96L, 128L)
    breaks <- c(2, 3, 4, 5, 6)
  } else {
    counts <- c(20L, 24L, 32L, 40L, 48L, 64L, 80L, 96L, 128L)
    breaks <- c(2, 3, 4, 6, 8, 10, 12, 16)
  }
  counts[findInterval(max_m, breaks, left.open = TRUE) + 1L]
}

# Rank probability P(target rank = rank_pos | set size m). Mirrors the Stan
# sdt_ranking_logp / sdt_ranking_uv_logp kernels; shared by the density,
# generator, and the sdt_ranking_logmu R companion. Vectorized over d and
# sdratio (log SD ratio) for a scalar rank_pos and m; the rep(each =) factor
# aligns per-draw d with the column-major nodes-by-draws matrix.
.ranking_prob_r <- function(d, rank_pos, m, dist = "gumbel_min",
                            sdratio = 0) {
  if (dist == "gumbel_min") {
    e_neg_g <- exp(-d)
    log_p <- -d + lgamma(m) + lgamma(rank_pos - 1 + e_neg_g) -
             lgamma(rank_pos) - lgamma(m + e_neg_g)
    exp(log_p)
  } else {
    n <- max(length(d), length(sdratio))
    sigma <- rep_len(exp(sdratio), n)
    # `d` is d_a; the separation in noise-SD units is d * the RMS scale, so the
    # equal-variance case (sigma = 1) leaves eta untouched.
    #
    # Deliberately the free-sdratio ladder regardless of the sdratio values:
    # this kernel serves log_lik/posterior_epred and the d*/r* functions, where
    # accuracy matters and speed does not, and a count inferred from the values
    # would make the result depend on how calls are batched (a vector holding
    # one exact zero would quadrature differently from that element alone).
    # configure_model() may compile Stan with the cheaper equal-variance ladder;
    # both sit inside the calibrated tolerance, so the two agree to ~1e-9.
    gh <- .gh_rule(.ranking_gh_n(m, free_sdratio = TRUE))
    delta <- rep_len(d, n) * .sdt_rms_scale(sigma)
    eta <- outer(gh$nodes, sigma) + rep(delta, each = length(gh$nodes))
    log_terms <- log(gh$weights) +
      (m - rank_pos) * stats::pnorm(eta, log.p = TRUE) +
      (rank_pos - 1) * stats::pnorm(eta, lower.tail = FALSE, log.p = TRUE)
    exp(lchoose(m - 1, rank_pos - 1) + matrixStats::colLogSumExps(log_terms))
  }
}

# All rank probabilities (ranks 1..m), normalized. Returns a length-m vector
# for scalar input and an observations-by-m matrix for vectorized input.
.ranking_all_probs_r <- function(d, m, dist = "gumbel_min",
                                 sdratio = 0) {
  n <- max(length(d), length(sdratio))
  probs <- vapply(seq_len(m), function(r) {
    .ranking_prob_r(rep_len(d, n), r, m, dist, rep_len(sdratio, n))
  }, numeric(n))
  if (n == 1) probs / sum(probs) else probs / rowSums(probs)
}


#' @title Distribution functions for Ranking SDT
#'
#' @description Density and random generation for ranking signal detection
#'   theory (Meyer-Grant et al., 2025). Models rank ordering of m items by
#'   perceived strength. Only `d` is estimated (no criterion or stimulus
#'   column). Supports Gumbel-min (closed form) and Gaussian UV-SDT
#'   (numerical integration).
#'
#' @name sdt_ranking_dist
#'
#' @param counts Integer matrix with one row per observation and one rank-count
#'   column per rank position (1 = most likely target), or a vector for a
#'   single observation. Columns beyond a row's set size `m` must be 0.
#' @param d Numeric vector. Sensitivity: the distance between the target and
#'   lure distributions. For `dist = "normal"` this is the balanced index
#'   \eqn{d_a} that [sdt_yn()] reports (in root-mean-square SD units); for
#'   `dist = "gumbel_min"` the two distributions share a scale and `d` is the
#'   \eqn{g'} of Meyer-Grant et al. (2025).
#' @param m Integer vector. Number of ranked items per observation. Must be
#'   at least 2 and no larger than the number of count columns.
#' @param sdratio Numeric vector. Ratio of signal to noise standard deviations
#'   (default 1, i.e., equal variance). Must be positive. Only used when
#'   `dist = "normal"`.
#' @param dist Character. The distribution assumed for the latent evidence:
#'   "gumbel_min" (default), the smallest extreme value distribution with
#'   cumulative distribution function \eqn{1 - \exp(-\exp(x))}, evaluated in
#'   closed form; or "normal", Gaussian UV-SDT by numerical integration.
#' @param log Logical. If `TRUE`, returns log-density (default `FALSE`).
#' @param n Integer. Number of observations to generate. `n_trials`, `m`,
#'   `d`, and `sdratio` are recycled to this length.
#' @param n_trials Integer vector. Number of ranking trials per observation.
#'
#' @return `dsdt_ranking` returns the (log-)density (multinomial probability).
#'   `rsdt_ranking` returns an integer matrix with one row per observation and
#'   one rank-count column per rank position (`rank1` ... `rank max(m)`); rows
#'   with a smaller set size have structural zeros in the surplus columns,
#'   matching the wide format [sdt_ranking()] expects.
#'
#' @references
#' Meyer-Grant, C. G., Kellen, D., Harding, S. M., & Singmann, H. (2025).
#'   \emph{Extreme-value signal detection theory for recognition memory: The
#'   parametric road not taken}. PsyArXiv preprint.
#'   \doi{10.31234/osf.io/qhrfj}
#'
#' @keywords distribution
#' @export
#' @examples
#' # Gumbel-min ranking density
#' dsdt_ranking(counts = c(40, 30, 20, 10), m = 4, d = 1.0)
dsdt_ranking <- function(counts, m, d, sdratio = 1,
                         dist = c("gumbel_min", "normal"),
                         log = FALSE) {
  dist <- match.arg(dist)
  stopif(any(sdratio <= 0), "sdratio must be positive")
  counts <- rbind(counts)
  n <- nrow(counts)
  m <- rep_len(as.integer(m), n)
  d <- rep_len(d, n)
  sdratio <- rep_len(sdratio, n)

  stopif(any(m < 2), "m must be an integer >= 2")
  stopif(any(m > ncol(counts)),
         "m must not exceed the number of count columns")
  stopif(any(counts < 0), "counts must be non-negative")
  stopif(any(counts[col(counts) > m] != 0),
         "Count columns beyond the row's set size (m) must be 0")

  log_dens <- numeric(n)
  for (m_i in unique(m)) {
    idx <- which(m == m_i)
    probs <- rbind(.ranking_all_probs_r(d[idx], m_i, dist,
                                        log(sdratio[idx])))
    cnt <- counts[idx, seq_len(m_i), drop = FALSE]
    log_dens[idx] <- lgamma(rowSums(cnt) + 1) - rowSums(lgamma(cnt + 1)) +
      rowSums(cnt * log(probs))
  }
  if (log) log_dens else exp(log_dens)
}


#' @rdname sdt_ranking_dist
#' @export
#' @examples
#' # Generate ranking data (m=4, Gumbel-min) for 10 subjects
#' dat <- data.frame(id = 1:10, set_size = 4L)
#' dat <- cbind(dat, rsdt_ranking(10, 100, m = 4, d = 1.0))
#' head(dat)
rsdt_ranking <- function(n, n_trials, m, d, sdratio = 1,
                         dist = c("gumbel_min", "normal")) {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(m < 2), "m must be an integer >= 2")
  stopif(any(sdratio <= 0), "sdratio must be positive")

  n_trials <- rep_len(as.integer(n_trials), n)
  m <- rep_len(as.integer(m), n)
  d <- rep_len(d, n)
  sdratio <- rep_len(sdratio, n)

  counts <- matrix(0L, n, max(m),
                   dimnames = list(NULL, paste0("rank", seq_len(max(m)))))
  for (m_i in unique(m)) {
    idx <- which(m == m_i)
    probs <- rbind(.ranking_all_probs_r(d[idx], m_i, dist,
                                        log(sdratio[idx])))
    for (k in seq_along(idx)) {
      counts[idx[k], seq_len(m_i)] <-
        as.integer(stats::rmultinom(1, n_trials[idx[k]], probs[k, ]))
    }
  }
  counts
}


############################################################################# !
# CONTINUOUS DUAL-PROCESS (CDP) SDT                                       ####
############################################################################# !

# 20-point Gauss-Legendre nodes/weights on [-1, 1], shared by the R-side CDP
# helpers so they reproduce the Stan quadrature exactly.
.cdp_gl20_nodes <- c(
  -9.9312859918509492e-01, -9.6397192727791379e-01,
  -9.1223442825132591e-01, -8.3911697182221882e-01,
  -7.4633190646015087e-01, -6.3605368072651512e-01,
  -5.1086700195082709e-01, -3.7370608871541956e-01,
  -2.2778585114164508e-01, -7.6526521133497324e-02,
   7.6526521133497338e-02,  2.2778585114164508e-01,
   3.7370608871541956e-01,  5.1086700195082709e-01,
   6.3605368072651512e-01,  7.4633190646015087e-01,
   8.3911697182221882e-01,  9.1223442825132591e-01,
   9.6397192727791379e-01,  9.9312859918509492e-01
)
.cdp_gl20_weights <- c(
  1.7614007139152118e-02, 4.0601429800386941e-02,
  6.2672048334109064e-02, 8.3276741576704749e-02,
  1.0193011981724044e-01, 1.1819453196151842e-01,
  1.3168863844917664e-01, 1.4209610931838205e-01,
  1.4917298647260360e-01, 1.5275338713072585e-01,
  1.5275338713072585e-01, 1.4917298647260360e-01,
  1.4209610931838205e-01, 1.3168863844917664e-01,
  1.1819453196151842e-01, 1.0193011981724044e-01,
  8.3276741576704749e-02, 6.2672048334109064e-02,
  4.0601429800386941e-02, 1.7614007139152118e-02
)

# Bivariate standard-normal CDF P(Z1 <= z1, Z2 <= z2) with correlation rho.
# Genz (2004) asin-substitution + 20-point Gauss-Legendre: dependency-free and
# matches the Stan owens_t-based cdp_Phi2 to ~1e-7 (well inside the parity
# tolerance), so R-side prediction reproduces the likelihood. Vectorized over
# recycled z1/z2/rho; infinite bounds and rho ~ 0 reduce to closed forms (the
# quadrature produces NaN there and is overwritten).
.cdp_phi2 <- function(z1, z2, rho) {
  n <- max(length(z1), length(z2), length(rho))
  z1 <- rep_len(z1, n)
  z2 <- rep_len(z2, n)
  rho <- rep_len(rho, n)

  asr <- asin(rho)
  sn <- sin(outer(asr / 2, .cdp_gl20_nodes + 1))
  vals <- exp((z1 * z2 * sn - (z1 * z1 + z2 * z2) / 2) / (1 - sn * sn))
  out <- stats::pnorm(z1) * stats::pnorm(z2) +
    as.vector(vals %*% .cdp_gl20_weights) * asr / (4 * pi)

  small <- abs(rho) < 1e-12
  if (any(small)) out[small] <- (stats::pnorm(z1) * stats::pnorm(z2))[small]
  i2 <- is.infinite(z2)
  if (any(i2)) out[i2] <- ifelse(z2[i2] < 0, 0, stats::pnorm(z1[i2]))
  i1 <- is.infinite(z1)
  if (any(i1)) out[i1] <- ifelse(z1[i1] < 0, 0, stats::pnorm(z2[i1]))
  out
}

# Confidence thresholds on the strength axis S = F + R, anchored so the old/new
# boundary (between bin n_new and n_new + 1) sits at `criterion`. Mirrors the
# Stan cdp_make_thresholds; reduces to symmetric centring when n_new == n_old.
# Vectorized over draws like .sdt_make_thresholds: criterion/spacing may be
# vectors and deltas an n-by-(K-2) matrix (a vector describes a single draw).
# Returns an n-by-(K-1) matrix, or a length-(K-1) vector for a single draw.
# For log_distance the between-threshold increments are exp(deltas) in
# threshold order (the anchor carries no delta), so the shared assembler
# applies directly with the anchor at n_new.
.cdp_make_thresholds <- function(criterion, spacing, n_new, n_old,
                                 threshold_type = "parsimonious",
                                 deltas = NULL) {
  K_full <- n_new + n_old
  K1 <- K_full - 1L
  n <- max(length(criterion), length(spacing),
           if (is.matrix(deltas)) nrow(deltas) else 0L, 1L)
  criterion <- rep_len(criterion, n)

  thr <- if (threshold_type == "log_distance") {
    stopif(is.null(deltas), "deltas is required for log_distance thresholds")
    if (!is.matrix(deltas)) {
      deltas <- matrix(deltas, n, length(deltas), byrow = TRUE)
    }
    if (nrow(deltas) != n) {
      deltas <- deltas[rep_len(seq_len(nrow(deltas)), n), , drop = FALSE]
    }
    stopif(ncol(deltas) != K_full - 2L,
           "deltas must have length n_new + n_old - 2 = {K_full - 2L}")
    .sdt_assemble_thresholds(criterion, exp(deltas), n_new, K1)
  } else {
    k <- seq_len(K1)
    canonical <- if (threshold_type == "equidistant") {
      k - n_new
    } else {
      log(k / (K_full - k)) - log(n_new / (K_full - n_new))
    }
    criterion + exp(rep_len(spacing, n)) %o% canonical
  }
  if (n == 1L) thr[1L, ] else thr
}

# Guess-region mass for one strength bin: P(R < rcrit, F < kcrit, c_lo < S < c_hi)
# with F | R normal (accounts for corr = tanh(rho)). Mirrors Stan cdp_guess_mass.
# Vectorized over observations: all arguments are length-n vectors (c_lo/c_hi
# may contain +-Inf per row); the quadrature runs on n-by-20 matrices.
.cdp_guess_mass_r <- function(mu_F, mu_R, sd_R, corr, c_lo, c_hi, rcrit, kcrit) {
  t <- 0.5 * (.cdp_gl20_nodes + 1)
  y <- t / (1 - t)
  R <- outer(rcrit, y, `-`)
  cond_sd <- sqrt(pmax(1 - corr * corr, 1e-12))
  cond_mean <- mu_F + corr * (R - mu_R) / sd_R
  f_lo <- c_lo - R
  f_hi <- pmin(c_hi - R, kcrit)
  mass_f <- pmax(stats::pnorm((f_hi - cond_mean) / cond_sd) -
                   stats::pnorm((f_lo - cond_mean) / cond_sd), 0)
  w <- 0.5 * .cdp_gl20_weights / (1 - t)^2
  pmax(as.vector((stats::dnorm(R, mu_R, sd_R) * mass_f) %*% w), 1e-20)
}

# CDP probability of a single response category, vectorized over observations.
# Mirrors Stan cdp_category_prob one-to-one (same branching, same 1e-20 floor,
# no normalization -- softmax absorbs the shared constant): for a fixed
# category the judgment type and strength bin are constants, so all n
# observations vectorize. thresholds is an n-by-(K-1) matrix (or a vector for
# a shared single draw); the parameters are recycled to n.
.sdt_cdp_category_prob <- function(cat, thresholds, dfam, drec, sigmar,
                                   rho, rcrit, kcrit, stimulus, n_new, n_old,
                                   has_guess) {
  thr <- rbind(thresholds)
  dimnames(thr) <- NULL
  n <- max(nrow(thr), length(dfam), length(drec), length(sigmar),
           length(rho), length(rcrit), length(stimulus))
  if (nrow(thr) != n) thr <- thr[rep_len(seq_len(nrow(thr)), n), , drop = FALSE]
  K_full <- n_new + n_old

  if (cat <= n_new) {
    type <- 1L
    conf <- cat
  } else {
    r <- cat - n_new
    block <- (r - 1L) %/% n_old
    type <- if (has_guess) block + 2L else block + 3L
    conf <- r - block * n_old
  }
  global_k <- if (type == 1L) conf else n_new + conf

  old <- rep_len(stimulus, n) == 1
  mu_F <- ifelse(old, rep_len(dfam, n), 0)
  mu_R <- ifelse(old, rep_len(drec, n), 0)
  sd_R <- ifelse(old, exp(rep_len(sigmar, n)), 1)
  corr <- tanh(rep_len(rho, n))
  mu_S <- mu_F + mu_R
  sigma_S <- sqrt((sd_R + corr)^2 + (1 - corr^2))

  c_lo <- if (global_k == 1L) rep(-Inf, n) else thr[, global_k - 1L]
  c_hi <- if (global_k == K_full) rep(Inf, n) else thr[, global_k]
  z_lo <- (c_lo - mu_S) / sigma_S
  z_hi <- (c_hi - mu_S) / sigma_S
  p_bin <- stats::pnorm(z_hi) - stats::pnorm(z_lo)
  if (type == 1L) return(pmax(p_bin, 1e-20))

  rho_RS <- (sd_R + corr) / sigma_S
  hcrit <- (rep_len(rcrit, n) - mu_R) / sd_R
  p_know <- .cdp_phi2(hcrit, z_hi, rho_RS) - .cdp_phi2(hcrit, z_lo, rho_RS)
  if (type == 4L) return(pmax(p_bin - p_know, 1e-20))
  if (!has_guess) return(pmax(p_know, 1e-20))

  p_guess <- .cdp_guess_mass_r(mu_F, mu_R, sd_R, corr, c_lo, c_hi,
                               rep_len(rcrit, n), rep_len(kcrit, n))
  if (type == 2L) p_guess else pmax(p_know - p_guess, 1e-20)
}

# CDP category probabilities in the canonical order
#   new(1..n_new), [guess(1..n_old)], know(1..n_old), remember(1..n_old),
# normalized to a proper pmf. Normal noise only (exact via .cdp_phi2). `rho` is
# the F-R correlation on the unconstrained scale (tanh applied internally);
# default 0 = independent CDP. Vectorized over observations like
# .sdt_category_probs: returns an n-by-K matrix, or a length-K vector when all
# inputs describe a single observation.
.sdt_cdp_category_probs <- function(thresholds, dfam, drec, sigmar,
                                    rcrit, kcrit, stimulus, n_new, n_old = NULL,
                                    dist = "normal", rho = 0) {
  if (is.null(n_old)) n_old <- n_new
  stopif(dist != "normal", "sdt_cdp currently supports only dist = 'normal'")
  has_guess <- !is.null(kcrit) && all(is.finite(kcrit))
  K_cat <- n_new + (if (has_guess) 3L else 2L) * n_old

  thr <- rbind(thresholds)
  n <- max(nrow(thr), length(dfam), length(drec), length(sigmar),
           length(rho), length(rcrit), length(stimulus))
  probs <- matrix(0, n, K_cat)
  for (cat in seq_len(K_cat)) {
    probs[, cat] <- .sdt_cdp_category_prob(cat, thr, dfam, drec, sigmar,
                                           rho, rcrit, kcrit, stimulus,
                                           n_new, n_old, has_guess)
  }
  probs <- probs / rowSums(probs)
  if (n == 1L && !is.matrix(thresholds)) probs[1L, ] else probs
}


#' @title Distribution functions for Continuous Dual-Process SDT (CDP)
#' @description Density and random generation for the continuous dual-process
#'   signal detection theory model (Wixted & Mickes, 2010). Two correlated
#'   continuous dimensions, Familiarity (F) and Recollection (R), generate the
#'   aggregate strength S = F + R that drives old/new confidence; Remember/Know
#'   judgments split "old" responses on R, and an optional Know/Guess split uses
#'   F. The response is a vector of counts across the response categories
#'   (multinomial likelihood), in the same format [sdt_cdp()] is fit to. See
#'   [sdt_cdp()] for the model and [sdt_rating()] when no R/K split is
#'   available.
#' @name sdt_cdp_dist
#' @param counts Integer matrix with one row per observation and one column per
#'   response category in the canonical order `new`, `[guess]`, `know`,
#'   `remember` (each block ordered by confidence; see [sdt_cdp()]), or a
#'   vector for a single observation. `n_new + 2 * n_old` columns (R/K) or
#'   `n_new + 3 * n_old` (R/K/G).
#' @param stimulus Integer vector (0/1). Stimulus type: 0 = new/lure,
#'   1 = old/target.
#' @param dfam,drec Numeric vectors. Familiarity and recollection
#'   sensitivities: the target means on the F and R axes, each in units of the
#'   corresponding lure SD (both lure SDs are 1). They are component means of a
#'   bivariate latent space, not the balanced \eqn{d_a} that the other SDT
#'   models report as `d` -- the old/new decision here is read off the aggregate
#'   strength S = F + R, so the model's discriminability is a derived quantity
#'   rather than either of these.
#' @param thresholds Numeric vector of `n_new + n_old - 1` ordered confidence
#'   thresholds on the aggregate F+R axis, or a matrix with one row per
#'   observation.
#' @param rcrit Numeric vector. Remember criterion on the recollection axis.
#' @param kcrit Know criterion on the familiarity axis. `NULL` (default) for
#'   the R/K model; finite values enable the R/K/G model.
#' @param sigmar Numeric vector. Log SD of the recollection target
#'   distribution (0 = SD 1).
#' @param rho Numeric vector. F-R correlation on the unconstrained scale;
#'   `tanh(rho)` is the correlation. 0 (default) = independent processes
#'   (classic CDP).
#' @param n_new Integer number of "new" confidence levels. Defaults to a
#'   symmetric split of the confidence scale; the number of "old" levels
#'   follows as `length(thresholds) + 1 - n_new`.
#' @param dist Noise distribution. Only `"normal"` is currently supported.
#' @param log Logical; if `TRUE` return the log-density (default `FALSE`).
#' @param n Integer. Number of observations to generate. `n_trials`,
#'   `stimulus`, `thresholds`, and the model parameters are recycled to this
#'   length.
#' @param n_trials Integer vector. Number of trials per observation.
#' @return `dsdt_cdp` returns the (log-)density (multinomial probability).
#'   `rsdt_cdp` returns an integer matrix with one row per observation and the
#'   canonical response count columns (`new1`, ..., `remember<K>`) that
#'   [sdt_cdp()] expects -- `cbind()` it to a design data frame for a
#'   ready-to-fit data set.
#' @references
#' Wixted, J. T., & Mickes, L. (2010). A continuous dual-process model of
#'   remember/know judgments. \emph{Psychological Review}, \emph{117}(4),
#'   1025--1054. \doi{10.1037/a0020874}
#' @keywords distribution
#' @export
#' @examples
#' # CDP density (R/K, 1 new + 3 old levels: 3 thresholds, 7 count columns)
#' dsdt_cdp(
#'   counts = c(40, 5, 12, 30, 10, 18, 60), stimulus = 1,
#'   dfam = 0.8, drec = 1.0,
#'   thresholds = c(-0.5, 0.3, 1.0),
#'   rcrit = 0.7, n_new = 1
#' )
dsdt_cdp <- function(counts, stimulus, dfam, drec, thresholds,
                     rcrit, kcrit = NULL, sigmar = 0, rho = 0,
                     n_new = NULL, dist = "normal", log = FALSE) {
  dist <- match.arg(dist)
  counts <- rbind(counts)
  dimnames(counts) <- NULL
  thr <- rbind(thresholds)
  K_full <- ncol(thr) + 1L
  if (is.null(n_new)) n_new <- K_full %/% 2L
  n_old <- K_full - n_new
  has_guess <- !is.null(kcrit) && all(is.finite(kcrit))
  expected <- n_new + (if (has_guess) 3L else 2L) * n_old
  stopif(ncol(counts) != expected, "counts must have {expected} columns")
  stopif(any(counts < 0), "counts must be non-negative")

  n <- max(nrow(counts), length(stimulus), length(dfam), length(drec),
           length(sigmar), length(rho), length(rcrit))
  if (nrow(counts) != n) {
    counts <- counts[rep_len(seq_len(nrow(counts)), n), , drop = FALSE]
  }
  stimulus <- rep_len(stimulus, n)
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")

  probs <- rbind(.sdt_cdp_category_probs(thr, rep_len(dfam, n),
                                         rep_len(drec, n),
                                         rep_len(sigmar, n), rep_len(rcrit, n),
                                         kcrit, stimulus, n_new, n_old, dist,
                                         rep_len(rho, n)))
  log_dens <- lgamma(rowSums(counts) + 1) - rowSums(lgamma(counts + 1)) +
    rowSums(counts * log(probs))
  if (log) log_dens else exp(log_dens)
}


#' @rdname sdt_cdp_dist
#' @export
#' @examples
#' # Generate CDP count data (R/K, 3 new + 3 old levels) for 10 subjects
#' dat <- expand.grid(id = 1:10, stimulus = c(0L, 1L))
#' dat <- cbind(dat, rsdt_cdp(nrow(dat), 100, dat$stimulus,
#'                            dfam = 0.8, drec = 1.0,
#'                            thresholds = c(-1.1, -0.5, 0, 0.6, 1.3),
#'                            rcrit = 0.5, n_new = 3))
#' head(dat)
rsdt_cdp <- function(n, n_trials, stimulus, dfam, drec, thresholds,
                     rcrit, kcrit = NULL, sigmar = 0, rho = 0,
                     n_new = NULL, dist = "normal") {
  dist <- match.arg(dist)
  stopif(length(n) != 1 || n < 1, "n must be a single positive integer")
  stopif(any(n_trials < 1), "n_trials must be positive")
  stopif(any(!stimulus %in% c(0L, 1L)),
         "stimulus must be 0 (noise) or 1 (signal)")

  thr <- rbind(thresholds)
  K_full <- ncol(thr) + 1L
  if (is.null(n_new)) n_new <- K_full %/% 2L
  n_old <- K_full - n_new
  has_guess <- !is.null(kcrit) && all(is.finite(kcrit))

  n_trials <- rep_len(as.integer(n_trials), n)
  probs <- rbind(.sdt_cdp_category_probs(thr, rep_len(dfam, n),
                                         rep_len(drec, n),
                                         rep_len(sigmar, n), rep_len(rcrit, n),
                                         kcrit, rep_len(stimulus, n),
                                         n_new, n_old, dist, rep_len(rho, n)))
  cols <- .sdt_cdp_response_cols(n_new, n_old, has_guess)
  counts <- matrix(0L, n, ncol(probs), dimnames = list(NULL, cols))
  for (i in seq_len(n)) {
    counts[i, ] <- as.integer(stats::rmultinom(1, n_trials[i], probs[i, ]))
  }
  counts
}
