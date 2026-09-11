############################################################################# !
# CONTINUOUS REPRODUCTION ALIASES                                        ####
############################################################################# !
# `imm_de()`, `mixture2p_de()` and `mixture3p_de()` name the continuous
# reproduction task explicitly, as `sdm_de()` does in R/model_sdm.R. They are
# thin pass-throughs to the plain constructors, kept in their own file so that
# R/model_imm.R, R/model_mixture2p.R and R/model_mixture3p.R can continue to be
# taken from upstream without a merge.

#' @rdname imm
#' @export
imm_de <- function(...) {
  call <- match.call()
  out <- imm(...)
  attr(out, "call") <- call
  out
}

#' @rdname mixture2p
#' @export
mixture2p_de <- function(...) {
  call <- match.call()
  out <- mixture2p(...)
  attr(out, "call") <- call
  out
}

#' @rdname mixture3p
#' @export
mixture3p_de <- function(...) {
  call <- match.call()
  out <- mixture3p(...)
  attr(out, "call") <- call
  out
}
