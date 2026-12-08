# Reference fits of the R package WH 3.0.0, used by the parity tests of wh-smoothing.
#
# Usage (from the root of the repository):
#   Rscript tools/make_fixtures.R <library holding WH 3.0.0>
#
# Writes
#   tests/fixtures/ref-wh-3.0.0-1d.json      fits, kernels, predictions and data frames in one dimension
#   tests/fixtures/ref-wh-3.0.0-2d.json      fits, kernels, predictions, data frames and contour levels in
#                                            two dimensions
#   src/wh_smoothing/datasets/portfolio_mort.csv
#   src/wh_smoothing/datasets/portfolio_LTC.csv
#
# Doubles are written with 17 significant digits, missing values as null.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("usage: Rscript tools/make_fixtures.R <library holding WH 3.0.0>")
library(WH, lib.loc = args[[1]])
if (packageVersion("WH", lib.loc = args[[1]]) != "3.0.0") stop("WH 3.0.0 expected in ", args[[1]])
WHns <- asNamespace("WH")

to_json <- function(x, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(jsonlite::toJSON(x, digits = I(17), na = "null", auto_unbox = TRUE, null = "null",
                              matrix = "rowmajor"), path, useBytes = TRUE)
}

# Datasets----

d1 <- portfolio_mort$d; ec1 <- portfolio_mort$ec
dir.create("src/wh_smoothing/datasets", recursive = TRUE, showWarnings = FALSE)
write.csv(data.frame(age = as.numeric(names(d1)), d = unname(d1), ec = sprintf("%.17g", unname(ec1))),
          "src/wh_smoothing/datasets/portfolio_mort.csv", row.names = FALSE, quote = FALSE)
d2 <- portfolio_LTC$d; ec2 <- portfolio_LTC$ec
write.csv(data.frame(age = rep(as.numeric(rownames(d2)), times = ncol(d2)),
                     duration = rep(as.numeric(colnames(d2)), each = nrow(d2)),
                     d = c(d2), ec = sprintf("%.17g", c(ec2))),
          "src/wh_smoothing/datasets/portfolio_LTC.csv", row.names = FALSE, quote = FALSE)

# Fits----

keep <- function(o) {
  out <- o[intersect(names(o), c("y", "y_hat", "std_y_hat", "res", "edf", "wt", "lambda", "y_pred", "std_y_pred"))]
  out <- lapply(out, function(v) unname(c(v)))
  out$diagnosis <- as.list(o$diagnosis)
  out$lambda_track <- unlist(o$lambda_track)
  out$converged <- o$convergence$converged
  out$inner_iterations <- o$convergence$inner$iterations
  if (!is.null(o$convergence$outer)) out$outer <- o$convergence$outer
  out
}
fit <- function(...) suppressWarnings(suppressMessages(WH(..., verbose = 0)))

y1 <- log(d1 / ec1); wt1 <- d1
pos1 <- as.numeric(names(d1))

# inputs of each case, stored with the fit so that the tests replay exactly the same call
cases <- list()
add <- function(name, inputs, f) cases[[name]] <<- c(list(inputs = inputs), keep(f))
ml_in <- function(d, ec, ...) list(d = unname(d), ec = unname(ec), ...)
reg_in <- function(y, wt, ...) list(y = unname(y), wt = unname(wt), ...)

for (q in 1:3) for (crit in c("REML", "AIC", "BIC", "GCV")) {
  add(sprintf("1d_ml_q%d_%s", q, crit), ml_in(d1, ec1, q = q, criterion = crit),
      fit(d1, ec1, q = q, criterion = crit))
  add(sprintf("1d_reg_q%d_%s", q, crit), reg_in(y1, wt1, q = q, criterion = crit),
      fit(y = y1, wt = wt1, q = q, criterion = crit))
}
for (q in 1:3) {
  add(sprintf("1d_ml_fixed_q%d", q), ml_in(d1, ec1, q = q, lambda = 1e2), fit(d1, ec1, q = q, lambda = 1e2))
  add(sprintf("1d_reg_fixed_q%d", q), reg_in(y1, wt1, q = q, lambda = 1e2),
      fit(y = y1, wt = wt1, q = q, lambda = 1e2))
}

# without step-halving, the PIRLS path does not depend on comparisons of penalized deviances at rounding
# level: these cases check the whole arithmetic of the maximum likelihood fit at fixed lambda
for (q in 1:3) {
  add(sprintf("1d_ml_fixed_nohalving_q%d", q), ml_in(d1, ec1, q = q, lambda = 1e2, step_halving = FALSE),
      fit(d1, ec1, q = q, lambda = 1e2, step_halving = FALSE))
}

# zero cases: no exposure at both ends (ML), zero weights at both ends (regression), regression computed
# from d and ec with zero deaths
dz <- d1; ecz <- ec1; dz[c(1:3, length(dz) - 0:2)] <- 0; ecz[c(1:3, length(ecz) - 0:2)] <- 0
add("1d_ml_zero_ends_fixed", ml_in(dz, ecz, lambda = 1e2), fit(dz, ecz, lambda = 1e2))
add("1d_ml_zero_ends_REML", ml_in(dz, ecz), fit(dz, ecz))
wtz <- wt1; wtz[c(1:3, length(wtz) - 0:2)] <- 0
yz <- y1; yz[wtz == 0] <- NA
add("1d_reg_zero_ends_fixed", reg_in(yz, wtz, lambda = 1e2), fit(y = yz, wt = wtz, lambda = 1e2))
add("1d_reg_zero_ends_REML", reg_in(yz, wtz), fit(y = yz, wt = wtz))
d0 <- d1; d0[c(5, 10, 20)] <- 0
add("1d_reg_from_d_ec_REML", ml_in(d0, ec1, reg = TRUE), fit(d0, ec1, reg = TRUE))
add("1d_ml_zero_deaths_REML", ml_in(d0, ec1), fit(d0, ec1))

# predictions and covariance (1D)
for (q in 1:3) {
  o <- fit(d1, ec1, q = q)
  p <- predict(o, newdata = 40:99)
  add(sprintf("1d_ml_pred_q%d", q), ml_in(d1, ec1, q = q, newdata = 40:99), p)
  cases[[sprintf("1d_ml_pred_q%d", q)]]$vcov_diag <- diag(vcov(p))
  cases[[sprintf("1d_ml_pred_q%d", q)]]$vcov_first_row <- vcov(p)[1, ]
}

# predictions at fixed lambda (all outputs at 1e-10: regression, and maximum likelihood without step-halving),
# on one side only, and on new positions that are not contiguous
add_pred <- function(name, inputs, o, newdata) {
  p <- predict(o, newdata = newdata)
  add(name, c(inputs, list(newdata = newdata)), p)
  cases[[name]]$vcov_diag <<- diag(vcov(p))
  cases[[name]]$vcov_first_row <<- vcov(p)[1, ]
}
for (q in 1:3) {
  add_pred(sprintf("1d_reg_pred_fixed_q%d", q), reg_in(y1, wt1, q = q, lambda = 1e2),
           fit(y = y1, wt = wt1, q = q, lambda = 1e2), 40:99)
  add_pred(sprintf("1d_ml_pred_fixed_nohalving_q%d", q), ml_in(d1, ec1, q = q, lambda = 1e2, step_halving = FALSE),
           fit(d1, ec1, q = q, lambda = 1e2, step_halving = FALSE), 40:99)
}
add_pred("1d_reg_pred_fixed_right", reg_in(y1, wt1, lambda = 1e2), fit(y = y1, wt = wt1, lambda = 1e2), 95:120)
add_pred("1d_reg_pred_fixed_sparse", reg_in(y1, wt1, q = 3, lambda = 1e2), fit(y = y1, wt = wt1, q = 3, lambda = 1e2),
         c(30, 60, 110, 47))

# output_to_df of a few fits above, with and without prediction: columns in WH's order and values
add_frame <- function(name, o) {
  df <- output_to_df(o)
  cases[[name]]$to_frame_names <<- names(df)
  cases[[name]]$to_frame <<- as.list(df)
}
add_frame("1d_ml_fixed_nohalving_q2", fit(d1, ec1, q = 2, lambda = 1e2, step_halving = FALSE))
add_frame("1d_reg_zero_ends_REML", fit(y = yz, wt = wtz))
add_frame("1d_ml_pred_q2", predict(fit(d1, ec1, q = 2), newdata = 40:99))
add_frame("1d_reg_pred_fixed_sparse", predict(fit(y = y1, wt = wt1, q = 3, lambda = 1e2), newdata = c(30, 60, 110, 47)))

# Kernels----

kernels <- list()
for (q in 1:3) {
  p <- 12
  P <- WHns$create_P_compact_cpp(p, q)
  A <- 10 * P; A[nrow(A), ] <- A[nrow(A), ] + seq_len(p) / 3
  R <- WHns$cholesky_compact_lapack(A)
  kernels[[sprintf("q%d", q)]] <- list(
    p = p, q = q, P = P, A = A, R = R,
    diag_V = WHns$diag_V_compact_cpp(R),
    band_inverse = WHns$band_inverse_compact_cpp(R),
    log_pdet_P = WHns$log_pdet_P(p, q))
}

to_json(list(wh_version = as.character(packageVersion("WH", lib.loc = args[[1]])),
             r_version = R.version.string,
             positions = pos1, cases = cases, kernels = kernels),
        "tests/fixtures/ref-wh-3.0.0-1d.json")
cat("fixtures written:", length(cases), "cases,", length(kernels), "kernel sets\n")

# Two dimensions----

# matrices are stored as column-major vectors with their dimensions; lambda_track as one row per evaluation
keep_2d <- function(o) {
  out <- keep(o)
  out$lambda_track <- if (length(o$lambda_track)) do.call(rbind, o$lambda_track) else NULL
  out$lambda <- unname(o$lambda)
  out
}
ml_in_2d <- function(d, ec, ...) list(d = unname(c(d)), ec = unname(c(ec)), dim = dim(d), ...)
reg_in_2d <- function(y, wt, ...) list(y = unname(c(y)), wt = unname(c(wt)), dim = dim(y), ...)
cases2 <- list()
add2 <- function(name, inputs, f) cases2[[name]] <<- c(list(inputs = inputs), keep_2d(f))

y2 <- log(d2 / ec2); y2[d2 == 0] <- - 20; wt2 <- d2

# selections (the calls of WH's own reference fits, and the other criteria)
for (crit in c("REML", "AIC", "BIC", "GCV")) {
  add2(sprintf("2d_ml_q22_%s", crit), ml_in_2d(d2, ec2, criterion = crit), fit(d2, ec2, criterion = crit))
  add2(sprintf("2d_reg_q22_%s", crit), reg_in_2d(y2, wt2, criterion = crit), fit(y = y2, wt = wt2, criterion = crit))
}
add2("2d_ml_q13_REML", ml_in_2d(d2, ec2, q = c(1, 3)), fit(d2, ec2, q = c(1, 3)))
add2("2d_reg_q13_REML", reg_in_2d(y2, wt2, q = c(1, 3)), fit(y = y2, wt = wt2, q = c(1, 3)))
add2("2d_ml_q31_REML", ml_in_2d(d2, ec2, q = c(3, 1)), fit(d2, ec2, q = c(3, 1)))
# the selection transposes the table when that narrows the band: (q2 + 1) n1 > (q1 + 1) n2. Every call above
# on the 30 x 15 table transposes; the transposed table does not
add2("2d_ml_q22_REML_untransposed", ml_in_2d(t(d2), t(ec2)), fit(t(d2), t(ec2)))
add2("2d_reg_q22_REML_untransposed", reg_in_2d(t(y2), t(wt2)), fit(y = t(y2), wt = t(wt2)))

# fixed smoothing parameters
lam2 <- c(1e1, 1e2)
add2("2d_ml_fixed_q22", ml_in_2d(d2, ec2, lambda = lam2), fit(d2, ec2, lambda = lam2))
add2("2d_reg_fixed_q22", reg_in_2d(y2, wt2, lambda = lam2), fit(y = y2, wt = wt2, lambda = lam2))
add2("2d_ml_fixed_q13", ml_in_2d(d2, ec2, q = c(1, 3), lambda = lam2), fit(d2, ec2, q = c(1, 3), lambda = lam2))
add2("2d_reg_fixed_q31", reg_in_2d(y2, wt2, q = c(3, 1), lambda = lam2), fit(y = y2, wt = wt2, q = c(3, 1), lambda = lam2))
add2("2d_ml_fixed_q22_single_lambda", ml_in_2d(d2, ec2, lambda = 30), fit(d2, ec2, lambda = 30))
for (q in list(c(2, 2), c(1, 3), c(3, 3))) {
  add2(sprintf("2d_ml_fixed_nohalving_q%d%d", q[[1]], q[[2]]),
       ml_in_2d(d2, ec2, q = q, lambda = lam2, step_halving = FALSE),
       fit(d2, ec2, q = q, lambda = lam2, step_halving = FALSE))
}

# empty cells: a block without exposure (ML), the same block without weight (regression)
dz2 <- d2; ecz2 <- ec2; dz2[1:6, 11:15] <- 0; ecz2[1:6, 11:15] <- 0
add2("2d_ml_empty_block_fixed", ml_in_2d(dz2, ecz2, lambda = lam2), fit(dz2, ecz2, lambda = lam2))
add2("2d_ml_empty_block_REML", ml_in_2d(dz2, ecz2), fit(dz2, ecz2))
wtz2 <- wt2; wtz2[1:6, 11:15] <- 0; yz2 <- y2; yz2[wtz2 == 0] <- NA
add2("2d_reg_empty_block_fixed", reg_in_2d(yz2, wtz2, lambda = lam2), fit(y = yz2, wt = wtz2, lambda = lam2))
add2("2d_reg_empty_block_REML", reg_in_2d(yz2, wtz2), fit(y = yz2, wt = wtz2))
# scattered empty cells, about a quarter of the table
set.seed(1)
ecs2 <- ec2; ds2 <- d2; empty <- sample(length(ecs2), round(0.25 * length(ecs2))); ecs2[empty] <- 0; ds2[empty] <- 0
add2("2d_ml_scattered_REML", ml_in_2d(ds2, ecs2), fit(ds2, ecs2))
# regression computed from d and ec, zero deaths missing
add2("2d_reg_from_d_ec_REML", ml_in_2d(d2, ec2, reg = TRUE), fit(d2, ec2, reg = TRUE))

# predictions (the calls of WH's own reference fits, then at fixed lambda), with the covariance of the predicted
# values: diagonal and first row
add_pred2 <- function(name, inputs, o, newdata) {
  p <- predict(o, newdata = newdata)
  add2(name, c(inputs, list(newdata = newdata)), p)
  V <- vcov(p)
  cases2[[name]]$vcov_diag <<- diag(V)
  cases2[[name]]$vcov_first_row <<- V[1, ]
}
nd <- list(age = 60:109, duration = 0:19)
add_pred2("2d_ml_pred", ml_in_2d(d2, ec2), fit(d2, ec2), nd)
add_pred2("2d_reg_pred", reg_in_2d(y2, wt2), fit(y = y2, wt = wt2), nd)
add_pred2("2d_reg_pred_fixed_q22", reg_in_2d(y2, wt2, lambda = lam2), fit(y = y2, wt = wt2, lambda = lam2), nd)
add_pred2("2d_ml_pred_fixed_nohalving_q22", ml_in_2d(d2, ec2, lambda = lam2, step_halving = FALSE),
          fit(d2, ec2, lambda = lam2, step_halving = FALSE), nd)
# new cells numbered along the other dimension (q_1 n_2 >= q_2 n_1), and positions that are not contiguous
add_pred2("2d_reg_pred_fixed_q31", reg_in_2d(y2, wt2, q = c(3, 1), lambda = lam2),
          fit(y = y2, wt = wt2, q = c(3, 1), lambda = lam2), nd)
add_pred2("2d_reg_pred_fixed_q13_sparse", reg_in_2d(y2, wt2, q = c(1, 3), lambda = lam2),
          fit(y = y2, wt = wt2, q = c(1, 3), lambda = lam2), list(age = c(65, 102), duration = c(17, 3)))
# a grid inside the observed one: no new cell
add_pred2("2d_reg_pred_fixed_inside", reg_in_2d(y2, wt2, lambda = lam2), fit(y = y2, wt = wt2, lambda = lam2),
          list(age = 75:80, duration = 2:3))

# output_to_df of a few fits above, with and without prediction, and the levels of the contour lines that
# plot() draws for each element (pretty() of their range in 20 steps, as contour() does)
add_frame2 <- function(name, o) {
  df <- output_to_df(o)
  cases2[[name]]$to_frame_names <<- names(df)
  cases2[[name]]$to_frame <<- as.list(df)
  cases2[[name]]$contour_levels <<- lapply(
    c(y_hat = "y_hat", std_y_hat = "std_y_hat", res = "res", edf = "edf"),
    function(w) pretty(range(df[[w]], finite = TRUE), 20))
}
add_frame2("2d_ml_q22_REML", fit(d2, ec2))
add_frame2("2d_reg_empty_block_fixed", fit(y = yz2, wt = wtz2, lambda = lam2))
add_frame2("2d_ml_pred", predict(fit(d2, ec2), newdata = nd))
add_frame2("2d_reg_pred_fixed_q13_sparse", predict(fit(y = y2, wt = wt2, q = c(1, 3), lambda = lam2),
                                                   newdata = list(age = c(65, 102), duration = c(17, 3))))
add_frame2("2d_reg_pred_fixed_inside", predict(fit(y = y2, wt = wt2, lambda = lam2),
                                               newdata = list(age = 75:80, duration = 2:3)))

# Two-dimensional kernels----

kernels2 <- list()
for (qq in list(c(1, 1), c(2, 3), c(3, 2))) {
  P1 <- WHns$create_P_compact_cpp(6, qq[[1]]); P2 <- WHns$create_P_compact_cpp(5, qq[[2]])
  kernels2[[sprintf("combine_q%d%d", qq[[1]], qq[[2]])]] <- list(
    p = c(6, 5), q = qq, combined = WHns$combine_P_compact(list(2 * P1, 3 * P2)))
}
for (n in c(15, 30, 100)) for (q in 1:3) {
  kernels2[[sprintf("eigen_n%d_q%d", n, q)]] <- list(n = n, q = q, s = WHns$eigen_dec(n, q)$s)
}

# starting values of the selection, by dimension: weights of portfolio_LTC as they are, rescaled far below and
# far above the unit scale (the interval of uniroot is then extended), and with 85 % of empty cells (ratio out
# of reach: smallest lambda of the search interval)
starts <- list()
mm <- WHns$get_model_matrices(c(30, 15), c(2, 2))
diag_P <- list(rep(mm$P[[1]][3, ], 15), rep(mm$P[[2]][3, ], each = 30))
wt_sparse <- c(d2); wt_sparse[sample(length(wt_sparse), round(0.85 * length(wt_sparse)))] <- 0
for (nm in c("as_is", "scaled_down", "scaled_up", "sparse")) {
  w <- switch(nm, as_is = c(d2), scaled_down = 1e-9 * c(d2), scaled_up = 1e15 * c(d2), sparse = wt_sparse)
  starts[[nm]] <- list(wt = w, n = c(30, 15), q = c(2, 2),
                       lambda = WHns$find_starting_lambda(w, diag_P, 0.2))
}

# data refused: weights on a single row of the table do not determine the trend left free in the second
# dimension
wt_row <- wt2 * 0; wt_row[10, ] <- wt2[10, ]
refused <- tryCatch({WH(y = y2, wt = wt_row, lambda = lam2, verbose = 0); "none"},
                    wh_singular_system = function(e) "wh_singular_system")
errors2 <- list(single_row = list(inputs = reg_in_2d(y2, wt_row, lambda = lam2), error = refused))

to_json(list(wh_version = as.character(packageVersion("WH", lib.loc = args[[1]])),
             r_version = R.version.string,
             positions = list(as.numeric(rownames(d2)), as.numeric(colnames(d2))),
             cases = cases2, kernels = kernels2, starts = starts, errors = errors2),
        "tests/fixtures/ref-wh-3.0.0-2d.json")
cat("fixtures written:", length(cases2), "2D cases,", length(kernels2), "2D kernel sets\n")
