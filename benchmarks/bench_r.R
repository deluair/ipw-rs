#!/usr/bin/env Rscript
# Independent R Reference Oracle & Benchmark for ipw-rs.
#
# Implements the exact mathematical specification in docs/MATH_SPEC.md and
# matches benchmarks/bench_python.py (same models, tolerances, covariates, and
# JSON metric keys) using ONLY base R + stats + utils + data.table.
# Zero install.packages() calls and zero jsonlite dependency.

# ---------------------------------------------------------------------------
# Path resolution & optional data.table loader
# ---------------------------------------------------------------------------

resolve_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    script_dir <- dirname(script_path)
    if (file.exists(file.path(script_dir, "data", "parity.csv"))) {
      return(normalizePath(dirname(script_dir), mustWork = FALSE))
    }
  }
  cwd <- normalizePath(getwd(), mustWork = FALSE)
  if (file.exists(file.path(cwd, "benchmarks", "data", "parity.csv"))) {
    return(cwd)
  }
  if (file.exists(file.path(cwd, "data", "parity.csv"))) {
    return(normalizePath(dirname(cwd), mustWork = FALSE))
  }
  cwd
}

RESERVED_NON_COVARIATE <- c(
  "id", "unit_id", "obs_id", "row_id",
  "tract_fips", "county_fips", "state_fips",
  "prvdr_id", "hospital_id", "cluster", "cluster_id",
  "weight", "base_weight", "sampling_weight",
  "e_true", "true_ps", "ps_true", "true_propensity",
  "y0", "y1", "tau_true", "ite", "ite_true"
)

load_csv_dataset <- function(path, outcome_col = NULL, treatment_col = NULL, cov_cols = NULL) {
  if (!file.exists(path)) {
    stop(sprintf("Input CSV not found: %s", path))
  }
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- as.data.frame(data.table::fread(path, data.table = FALSE, showProgress = FALSE))
  } else {
    df <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  cols <- names(df)
  lower_cols <- tolower(cols)

  if (is.null(outcome_col)) {
    for (cand in c("y", "outcome", "target", "hcost", "log_std_pay_per_stay")) {
      hit <- match(cand, lower_cols)
      if (!is.na(hit)) {
        outcome_col <- cols[hit]
        break
      }
    }
  }
  if (is.null(treatment_col)) {
    for (cand in c("d", "treatment", "treat", "t", "w", "a", "high_dual", "high_pov")) {
      hit <- match(cand, lower_cols)
      if (!is.na(hit)) {
        treatment_col <- cols[hit]
        break
      }
    }
  }
  if (is.null(outcome_col) || is.null(treatment_col)) {
    stop(sprintf("Could not detect outcome/treatment columns in: %s", paste(cols, collapse = ", ")))
  }

  if (is.null(cov_cols)) {
    keep <- (cols != outcome_col) & (cols != treatment_col) & (!(lower_cols %in% RESERVED_NON_COVARIATE))
    cov_cols <- cols[keep]
  }

  y <- as.double(df[[outcome_col]])
  d_raw <- as.double(df[[treatment_col]])
  if (!all(is.finite(y)) || !all(is.finite(d_raw))) {
    stop("Non-finite values in outcome or treatment column")
  }
  if (!all((d_raw == 0.0) | (d_raw == 1.0))) {
    stop("Treatment column must be binary {0, 1}")
  }

  x_list <- lapply(cov_cols, function(cn) as.double(df[[cn]]))
  x <- do.call(cbind, x_list)
  dimnames(x) <- NULL
  if (!all(is.finite(x))) {
    stop("Non-finite values in covariate matrix")
  }

  list(y = y, d = d_raw, x = x, names = unname(as.character(cov_cols)))
}

# ---------------------------------------------------------------------------
# Pure base R RFC 8259 JSON serializer (no jsonlite dependency)
# ---------------------------------------------------------------------------

json_array <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  as.list(unname(x))
}

json_escape_string <- function(s) {
  s <- as.character(s)
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  if (grepl("[\\x01-\\x1f]", s, perl = TRUE)) {
    raw_bytes <- charToRaw(s)
    pieces <- character(length(raw_bytes))
    for (i in seq_along(raw_bytes)) {
      b <- as.integer(raw_bytes[i])
      if (b < 32L) {
        pieces[i] <- sprintf("\\u%04x", b)
      } else {
        pieces[i] <- rawToChar(raw_bytes[i])
      }
    }
    s <- paste0(pieces, collapse = "")
  }
  paste0("\"", s, "\"")
}

json_format_scalar <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  if (is.logical(x)) {
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (is.na(x) || is.nan(x) || is.infinite(x)) return("null")
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (is.na(x)) return("null")
    return(json_escape_string(x))
  }
  stop(sprintf("Unsupported scalar type in JSON serializer: %s", typeof(x)))
}

to_json_lines <- function(x, indent = 0L) {
  if (is.null(x)) {
    return("null")
  }
  if (is.list(x)) {
    nms <- names(x)
    n <- length(x)
    if (is.null(nms)) {
      if (n == 0L) return("[]")
      pad_in <- strrep("  ", indent + 1L)
      pad_out <- strrep("  ", indent)
      items <- vapply(seq_len(n), function(i) {
        paste0(pad_in, to_json_lines(x[[i]], indent + 1L))
      }, character(1L))
      return(paste0("[\n", paste(items, collapse = ",\n"), "\n", pad_out, "]"))
    } else {
      if (n == 0L) return("{}")
      pad_in <- strrep("  ", indent + 1L)
      pad_out <- strrep("  ", indent)
      items <- vapply(seq_len(n), function(i) {
        k <- json_escape_string(nms[i])
        v <- to_json_lines(x[[i]], indent + 1L)
        paste0(pad_in, k, ": ", v)
      }, character(1L))
      return(paste0("{\n", paste(items, collapse = ",\n"), "\n", pad_out, "}"))
    }
  }
  if (length(x) == 1L) {
    return(json_format_scalar(x))
  }
  if (length(x) == 0L) {
    return("[]")
  }
  pad_in <- strrep("  ", indent + 1L)
  pad_out <- strrep("  ", indent)
  items <- vapply(seq_along(x), function(i) {
    paste0(pad_in, json_format_scalar(x[i]))
  }, character(1L))
  paste0("[\n", paste(items, collapse = ",\n"), "\n", pad_out, "]")
}

# ---------------------------------------------------------------------------
# Numerical & statistical helpers
# ---------------------------------------------------------------------------

sigmoid <- function(eta) {
  out <- numeric(length(eta))
  pos <- eta >= 0.0
  out[pos] <- 1.0 / (1.0 + exp(-eta[pos]))
  if (any(!pos)) {
    en <- exp(eta[!pos])
    out[!pos] <- en / (1.0 + en)
  }
  out
}

log1p_exp <- function(eta) {
  out <- numeric(length(eta))
  pos <- eta >= 0.0
  out[pos] <- eta[pos] + log1p(exp(-eta[pos]))
  if (any(!pos)) {
    out[!pos] <- log1p(exp(eta[!pos]))
  }
  out
}

log_sum_exp <- function(u) {
  u_max <- max(u)
  u_max + log(sum(exp(u - u_max)))
}

kish_ess <- function(w) {
  s <- sum(w)
  s2 <- sum(w * w)
  if (s2 <= 0.0) 0.0 else (s * s) / s2
}

inference_summary <- function(estimate, std_error, alpha = 0.05) {
  z_crit <- stats::qnorm(1.0 - 0.5 * alpha)
  if (std_error > 0.0) {
    z_stat <- estimate / std_error
    p_val <- 2.0 * stats::pnorm(-abs(z_stat))
  } else if (estimate == 0.0) {
    z_stat <- 0.0
    p_val <- 1.0
  } else {
    z_stat <- if (estimate > 0.0) Inf else -Inf
    p_val <- 0.0
  }
  list(
    estimate = as.double(estimate),
    std_error = as.double(std_error),
    z_stat = as.double(z_stat),
    p_value = as.double(p_val),
    ci_lower = as.double(estimate - z_crit * std_error),
    ci_upper = as.double(estimate + z_crit * std_error),
    alpha = as.double(alpha)
  )
}

chol_solve_sym <- function(mat, rhs) {
  sym <- 0.5 * (mat + t(mat))
  res <- tryCatch({
    r_up <- chol(sym)
    y_tmp <- forwardsolve(r_up, rhs, upper.tri = TRUE, transpose = TRUE)
    backsolve(r_up, y_tmp)
  }, error = function(e) {
    solve(sym, rhs)
  })
  as.double(res)
}

chol_inv_sym <- function(mat) {
  sym <- 0.5 * (mat + t(mat))
  inv <- tryCatch({
    chol2inv(chol(sym))
  }, error = function(e) {
    solve(sym)
  })
  0.5 * (inv + t(inv))
}

fit_ols_qr <- function(design, y) {
  g <- tryCatch({
    q_lap <- qr(design, LAPACK = TRUE)
    coef_l <- qr.coef(q_lap, y)
    if (any(!is.finite(coef_l))) {
      stop("non-finite LAPACK QR coef")
    }
    coef_l
  }, error = function(e) {
    q_lin <- qr(design, tol = 1e-12)
    coef_r <- qr.coef(q_lin, y)
    coef_r[is.na(coef_r)] <- 0.0
    coef_r
  })
  as.double(unname(g))
}

# ---------------------------------------------------------------------------
# 1. Propensity Score Logistic MLE (stats::glm.fit + analytic Newton polish)
# ---------------------------------------------------------------------------

fit_propensity_logit <- function(x, d, feature_names, include_intercept = TRUE, alpha = 0.05) {
  n <- length(d)
  nf <- as.double(n)
  design <- if (include_intercept) cbind(1.0, x) else x
  dimnames(design) <- NULL
  k <- ncol(design)
  param_names <- if (include_intercept) c("(Intercept)", feature_names) else feature_names

  ctrl <- stats::glm.control(epsilon = 1e-14, maxit = 100L, trace = FALSE)

  if (include_intercept) {
    mu <- colMeans(x)
    sd_v <- sqrt(colMeans((x - rep(mu, each = n))^2))
    need_scale <- any((abs(mu) > 0.1) | (sd_v < 0.5) | (sd_v > 2.0))
    if (need_scale) {
      sd_safe <- ifelse(sd_v > 1e-12, sd_v, 1.0)
      xs <- (x - rep(mu, each = n)) / rep(sd_safe, each = n)
      design_s <- cbind(1.0, xs)
      fit <- stats::glm.fit(x = design_s, y = d, family = stats::binomial(),
                            control = ctrl, intercept = TRUE)
      bs <- as.double(unname(fit$coefficients))
      beta <- numeric(k)
      beta[-1L] <- bs[-1L] / sd_safe
      beta[1L] <- bs[1L] - sum(mu * beta[-1L])
      n_iter <- as.integer(fit$iter)
    } else {
      fit <- stats::glm.fit(x = design, y = d, family = stats::binomial(),
                            control = ctrl, intercept = TRUE)
      beta <- as.double(unname(fit$coefficients))
      n_iter <- as.integer(fit$iter)
    }
  } else {
    fit <- stats::glm.fit(x = design, y = d, family = stats::binomial(),
                          control = ctrl, intercept = FALSE)
    beta <- as.double(unname(fit$coefficients))
    n_iter <- as.integer(fit$iter)
  }

  eta <- as.double(design %*% beta)
  probs <- sigmoid(eta)
  resid <- d - probs
  grad <- as.double(crossprod(design, resid))
  w_var <- probs * (1.0 - probs)
  fisher <- crossprod(design, w_var * design)

  if (max(abs(grad)) > 1e-11) {
    for (it in seq_len(5L)) {
      step <- chol_solve_sym(fisher, grad)
      beta <- beta + step
      eta <- as.double(design %*% beta)
      probs <- sigmoid(eta)
      resid <- d - probs
      grad <- as.double(crossprod(design, resid))
      w_var <- probs * (1.0 - probs)
      fisher <- crossprod(design, w_var * design)
      n_iter <- n_iter + 1L
      if (max(abs(grad)) <= 1e-11 && max(abs(step)) <= 1e-12) {
        break
      }
    }
  }

  cov_mle <- chol_inv_sym(fisher)
  meat <- crossprod(design, (resid * resid) * design)
  cov_hc0 <- cov_mle %*% meat %*% cov_mle
  cov_hc0 <- 0.5 * (cov_hc0 + t(cov_hc0))

  se_mle <- sqrt(pmax(diag(cov_mle), 0.0))
  se_hc0 <- sqrt(pmax(diag(cov_hc0), 0.0))
  z_stats <- beta / se_mle
  p_values <- 2.0 * stats::pnorm(-abs(z_stats))

  ll <- sum(d * eta - log1p_exp(eta))
  n1 <- as.double(sum(d == 1.0))
  n0 <- nf - n1
  p_bar <- n1 / nf
  null_ll <- n1 * log(p_bar) + n0 * log(1.0 - p_bar)
  deviance <- -2.0 * ll
  mcfadden_r2 <- 1.0 - ll / null_ll
  aic <- deviance + 2.0 * as.double(k)
  bic <- deviance + as.double(k) * log(nf)
  brier <- mean(resid * resid)

  # Exact tie-averaged Mann-Whitney U (AUC) using double arithmetic to prevent int overflow
  ranks <- rank(probs, ties.method = "average")
  auc <- (sum(ranks[d == 1.0]) - n1 * (n1 + 1.0) * 0.5) / (n1 * n0)

  params_list <- lapply(seq_len(k), function(i) {
    list(
      name = param_names[i],
      coef = as.double(beta[i]),
      se_mle = as.double(se_mle[i]),
      se_hc0 = as.double(se_hc0[i]),
      z_stat = as.double(z_stats[i]),
      p_value = as.double(p_values[i])
    )
  })

  out_json <- list(
    parameter_names = json_array(param_names),
    coefficients = json_array(beta),
    se_mle = json_array(se_mle),
    se_hc0 = json_array(se_hc0),
    z_stats = json_array(z_stats),
    p_values = json_array(p_values),
    parameters = params_list,
    log_likelihood = as.double(ll),
    null_log_likelihood = as.double(null_ll),
    deviance = as.double(deviance),
    mcfadden_r2 = as.double(mcfadden_r2),
    aic = as.double(aic),
    bic = as.double(bic),
    brier_score = as.double(brier),
    roc_auc = as.double(auc),
    iterations = as.integer(n_iter),
    grad_inf_norm = as.double(max(abs(grad)))
  )

  internal <- list(
    design = design,
    beta = beta,
    eta = eta,
    probs = probs,
    fisher = fisher,
    cov_mle = cov_mle
  )

  list(json = out_json, internal = internal)
}

# ---------------------------------------------------------------------------
# 2. Horvitz-Thompson & Hajek IPW (ATE, ATT, ATC, ATO)
# ---------------------------------------------------------------------------

ipw_weights <- function(d, e, estimand) {
  if (estimand == "ate") {
    w1 <- ifelse(d == 1.0, 1.0 / e, 0.0)
    w0 <- ifelse(d == 0.0, 1.0 / (1.0 - e), 0.0)
  } else if (estimand == "att") {
    w1 <- ifelse(d == 1.0, 1.0, 0.0)
    w0 <- ifelse(d == 0.0, e / (1.0 - e), 0.0)
  } else if (estimand == "atc") {
    w1 <- ifelse(d == 1.0, (1.0 - e) / e, 0.0)
    w0 <- ifelse(d == 0.0, 1.0, 0.0)
  } else if (estimand == "ato") {
    w1 <- ifelse(d == 1.0, 1.0 - e, 0.0)
    w0 <- ifelse(d == 0.0, e, 0.0)
  } else {
    stop(sprintf("Unknown estimand: %s", estimand))
  }
  list(w1 = w1, w0 = w0)
}

dw_deta_scalar <- function(estimand, arm, w, e) {
  if (estimand == "ate") {
    return(if (arm == 1L) -w * (1.0 - e) else w * e)
  }
  if (estimand == "att") {
    return(if (arm == 1L) numeric(length(w)) else w)
  }
  if (estimand == "atc") {
    return(if (arm == 1L) -w else numeric(length(w)))
  }
  if (estimand == "ato") {
    return(if (arm == 1L) -w * e else w * (1.0 - e))
  }
  stop(sprintf("Unknown estimand: %s", estimand))
}

estimate_ipw <- function(y, d, ps, estimand, normalization = "hajek", alpha = 0.05) {
  n <- length(y)
  nf <- as.double(n)
  design <- ps$design
  e <- ps$probs
  fisher <- ps$fisher

  wt <- ipw_weights(d, e, estimand)
  w1 <- wt$w1
  w0 <- wt$w0
  sum_w1 <- sum(w1)
  sum_w0 <- sum(w0)
  sum_w1_y <- sum(w1 * y)
  sum_w0_y <- sum(w0 * y)

  if (normalization == "hajek") {
    mu1 <- sum_w1_y / sum_w1
    mu0 <- sum_w0_y / sum_w0
    bar_w1 <- sum_w1 / nf
    bar_w0 <- sum_w0 / nf
    phi_no_ps <- w1 * (y - mu1) / bar_w1 - w0 * (y - mu0) / bar_w0
    c1 <- ifelse(d == 1.0, (y - mu1) * dw_deta_scalar(estimand, 1L, w1, e) / bar_w1, 0.0)
    c0 <- ifelse(d == 0.0, (y - mu0) * dw_deta_scalar(estimand, 0L, w0, e) / bar_w0, 0.0)
    n_h_tau_beta <- as.double(crossprod(design, c1 - c0))
  } else if (normalization == "horvitz_thompson") {
    if (estimand == "ate") {
      mu1 <- sum_w1_y / nf
      mu0 <- sum_w0_y / nf
      tau <- mu1 - mu0
      phi_no_ps <- (w1 - w0) * y - tau
      factor <- ifelse(
        d == 1.0,
        y * dw_deta_scalar("ate", 1L, w1, e),
        -y * dw_deta_scalar("ate", 0L, w0, e)
      )
      n_h_tau_beta <- as.double(crossprod(design, factor))
    } else if (estimand == "att") {
      n1 <- as.double(sum(d == 1.0))
      p_ret <- n1 / nf
      mu1 <- sum_w1_y / n1
      mu0 <- sum_w0_y / n1
      tau <- mu1 - mu0
      phi_no_ps <- (d * (y - tau) - w0 * y) / p_ret
      factor <- ifelse(d == 0.0, -(w0 * y) / p_ret, 0.0)
      n_h_tau_beta <- as.double(crossprod(design, factor))
    } else if (estimand == "atc") {
      n0 <- as.double(sum(d == 0.0))
      q_ret <- n0 / nf
      mu1 <- sum_w1_y / n0
      mu0 <- sum_w0_y / n0
      tau <- mu1 - mu0
      phi_no_ps <- (w1 * y - (1.0 - d) * (y + tau)) / q_ret
      factor <- ifelse(d == 1.0, -(w1 * y) / q_ret, 0.0)
      n_h_tau_beta <- as.double(crossprod(design, factor))
    } else if (estimand == "ato") {
      h <- e * (1.0 - e)
      sum_h <- sum(h)
      theta_h <- sum_h / nf
      mu1 <- sum_w1_y / sum_h
      mu0 <- sum_w0_y / sum_h
      tau <- mu1 - mu0
      phi_no_ps <- ((w1 - w0) * y - h * tau) / theta_h
      dh_deta <- h * (1.0 - 2.0 * e)
      factor <- (ifelse(d == 1.0, -w1 * e * y, -w0 * (1.0 - e) * y) - tau * dh_deta) / theta_h
      n_h_tau_beta <- as.double(crossprod(design, factor))
    } else {
      stop(sprintf("Unknown estimand: %s", estimand))
    }
  } else {
    stop(sprintf("Unknown normalization: %s", normalization))
  }

  tau <- mu1 - mu0
  u <- chol_solve_sym(fisher, n_h_tau_beta)
  phi_m_est <- phi_no_ps + (d - e) * as.double(design %*% u)

  se_m_est <- sqrt(sum(phi_m_est * phi_m_est) / (nf * nf))
  se_fixed <- sqrt(sum(phi_no_ps * phi_no_ps) / (nf * nf))
  inf_m <- inference_summary(tau, se_m_est, alpha)
  inf_f <- inference_summary(tau, se_fixed, alpha)

  out <- list(
    estimand = estimand,
    normalization = normalization,
    mu1 = as.double(mu1),
    mu0 = as.double(mu0),
    estimate = as.double(tau),
    se_m_est = as.double(se_m_est),
    se_fixed_weights = as.double(se_fixed),
    ci_lower = inf_m$ci_lower,
    ci_upper = inf_m$ci_upper,
    p_value = inf_m$p_value,
    inference_m_est = inf_m,
    inference_fixed = inf_f,
    ess_treated = kish_ess(w1[d == 1.0]),
    ess_control = kish_ess(w0[d == 0.0]),
    n_trimmed = 0L
  )

  list(json = out, w1 = w1, w0 = w0)
}

# ---------------------------------------------------------------------------
# 3. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW
# ---------------------------------------------------------------------------

estimate_aipw <- function(y, d, ps, estimand, normalize_weights = FALSE, alpha = 0.05, cache = NULL) {
  n <- length(y)
  nf <- as.double(n)
  design <- ps$design
  e <- ps$probs
  fisher <- ps$fisher

  wt <- ipw_weights(d, e, estimand)
  w1 <- wt$w1
  w0 <- wt$w0

  need_m1 <- estimand %in% c("ate", "atc", "ato")
  need_m0 <- estimand %in% c("ate", "att", "ato")
  t_mask <- d == 1.0
  c_mask <- d == 0.0

  gamma1 <- NULL
  gamma0 <- NULL
  m1 <- numeric(n)
  m0 <- numeric(n)

  if (need_m1) {
    if (!is.null(cache) && exists("g1", envir = cache, inherits = FALSE)) {
      gamma1 <- cache$g1
      m1 <- cache$m1
    } else {
      gamma1 <- fit_ols_qr(design[t_mask, , drop = FALSE], y[t_mask])
      m1 <- as.double(design %*% gamma1)
      if (!is.null(cache)) {
        cache$g1 <- gamma1
        cache$m1 <- m1
      }
    }
  }
  if (need_m0) {
    if (!is.null(cache) && exists("g0", envir = cache, inherits = FALSE)) {
      gamma0 <- cache$g0
      m0 <- cache$m0
    } else {
      gamma0 <- fit_ols_qr(design[c_mask, , drop = FALSE], y[c_mask])
      m0 <- as.double(design %*% gamma0)
      if (!is.null(cache)) {
        cache$g0 <- gamma0
        cache$m0 <- m0
      }
    }
  }

  r1 <- y - m1
  r0 <- y - m0
  n1 <- as.double(sum(t_mask))
  n0 <- as.double(sum(c_mask))
  p_ret <- n1 / nf
  q_ret <- n0 / nf
  h <- e * (1.0 - e)
  sum_h <- sum(h)
  theta_h <- sum_h / nf

  if (estimand == "ate") {
    if (!normalize_weights) {
      g1 <- m1 + w1 * r1
      g0 <- m0 + w0 * r0
      mu1 <- mean(g1)
      mu0 <- mean(g0)
      tau <- mu1 - mu0
      eif <- g1 - g0 - tau
      f_beta <- ifelse(t_mask, -((1.0 - e) / e) * r1, -(e / (1.0 - e)) * r0)
      f_g1 <- 1.0 - w1
      f_g0 <- -(1.0 - w0)
    } else {
      sw1 <- sum(w1)
      sw0 <- sum(w0)
      bw1 <- sw1 / nf
      bw0 <- sw0 / nf
      m1_bar <- mean(m1)
      m0_bar <- mean(m0)
      r1_bar <- sum(w1 * r1) / sw1
      r0_bar <- sum(w0 * r0) / sw0
      mu1 <- m1_bar + r1_bar
      mu0 <- m0_bar + r0_bar
      tau <- mu1 - mu0
      tau_reg <- m1_bar - m0_bar
      eif <- (m1 - m0 - tau_reg) + (w1 * (r1 - r1_bar)) / bw1 - (w0 * (r0 - r0_bar)) / bw0
      f_beta <- ifelse(
        t_mask,
        -((1.0 - e) / e) * (r1 - r1_bar) / bw1,
        -(e / (1.0 - e)) * (r0 - r0_bar) / bw0
      )
      f_g1 <- 1.0 - w1 / bw1
      f_g0 <- -(1.0 - w0 / bw0)
    }
  } else if (estimand == "att") {
    mu1 <- sum(y[t_mask]) / n1
    if (!normalize_weights) {
      mu0 <- (sum(m0[t_mask]) + sum(w0 * r0)) / n1
      tau <- mu1 - mu0
      eif <- ifelse(t_mask, (y - m0 - tau) / p_ret, -(w0 * r0) / p_ret)
      f_beta <- ifelse(c_mask, -(e / (1.0 - e)) * r0 / p_ret, 0.0)
      f_g1 <- numeric(n)
      f_g0 <- (w0 - d) / p_ret
    } else {
      sw0 <- sum(w0)
      bw0 <- sw0 / nf
      m0_t_bar <- sum(m0[t_mask]) / n1
      r0_bar <- sum(w0 * r0) / sw0
      mu0 <- m0_t_bar + r0_bar
      tau <- mu1 - mu0
      d10_bar <- mu1 - m0_t_bar
      eif <- ifelse(t_mask, (y - m0 - d10_bar) / p_ret, -(w0 * (r0 - r0_bar)) / bw0)
      f_beta <- ifelse(c_mask, -(e / (1.0 - e)) * (r0 - r0_bar) / bw0, 0.0)
      f_g1 <- numeric(n)
      f_g0 <- w0 / bw0 - d / p_ret
    }
  } else if (estimand == "atc") {
    mu0 <- sum(y[c_mask]) / n0
    if (!normalize_weights) {
      mu1 <- (sum(m1[c_mask]) + sum(w1 * r1)) / n0
      tau <- mu1 - mu0
      eif <- ifelse(t_mask, (w1 * r1) / q_ret, -(y - m1 + tau) / q_ret)
      f_beta <- ifelse(t_mask, -((1.0 - e) / e) * r1 / q_ret, 0.0)
      f_g1 <- ((1.0 - d) - w1) / q_ret
      f_g0 <- numeric(n)
    } else {
      sw1 <- sum(w1)
      bw1 <- sw1 / nf
      m1_c_bar <- sum(m1[c_mask]) / n0
      r1_bar <- sum(w1 * r1) / sw1
      mu1 <- m1_c_bar + r1_bar
      tau <- mu1 - mu0
      d01_bar <- m1_c_bar - mu0
      eif <- ifelse(t_mask, (w1 * (r1 - r1_bar)) / bw1, -(y - m1 + d01_bar) / q_ret)
      f_beta <- ifelse(t_mask, -((1.0 - e) / e) * (r1 - r1_bar) / bw1, 0.0)
      f_g1 <- (1.0 - d) / q_ret - w1 / bw1
      f_g0 <- numeric(n)
    }
  } else if (estimand == "ato") {
    dh_deta <- h * (1.0 - 2.0 * e)
    if (!normalize_weights) {
      mu1 <- (sum(h * m1) + sum(w1 * r1)) / sum_h
      mu0 <- (sum(h * m0) + sum(w0 * r0)) / sum_h
      tau <- mu1 - mu0
      eif <- (h * (m1 - m0 - tau) + w1 * r1 - w0 * r0) / theta_h
      f_beta <- (dh_deta * (m1 - m0 - tau) + ifelse(t_mask, -h * r1, -h * r0)) / theta_h
      f_g1 <- (h - w1) / theta_h
      f_g0 <- (-h + w0) / theta_h
    } else {
      sw1 <- sum(w1)
      sw0 <- sum(w0)
      bw1 <- sw1 / nf
      bw0 <- sw0 / nf
      m1_h_bar <- sum(h * m1) / sum_h
      m0_h_bar <- sum(h * m0) / sum_h
      r1_bar <- sum(w1 * r1) / sw1
      r0_bar <- sum(w0 * r0) / sw0
      mu1 <- m1_h_bar + r1_bar
      mu0 <- m0_h_bar + r0_bar
      tau <- mu1 - mu0
      tau_reg_ato <- m1_h_bar - m0_h_bar
      eif <- h * (m1 - m0 - tau_reg_ato) / theta_h +
        (w1 * (r1 - r1_bar)) / bw1 - (w0 * (r0 - r0_bar)) / bw0
      f_beta <- dh_deta * (m1 - m0 - tau_reg_ato) / theta_h +
        ifelse(t_mask, -h * (r1 - r1_bar) / bw1, -h * (r0 - r0_bar) / bw0)
      f_g1 <- h / theta_h - w1 / bw1
      f_g0 <- -h / theta_h + w0 / bw0
    }
  } else {
    stop(sprintf("Unknown estimand: %s", estimand))
  }

  se_eif <- sqrt(sum(eif * eif) / (nf * nf))
  inf_eif <- inference_summary(tau, se_eif, alpha)

  # Exact stacked M-estimation sandwich SE
  u_beta <- chol_solve_sym(fisher, as.double(crossprod(design, f_beta)))
  phi_m <- eif + (d - e) * as.double(design %*% u_beta)

  if (need_m1) {
    info1 <- crossprod(design[t_mask, , drop = FALSE])
    u1 <- chol_solve_sym(info1, as.double(crossprod(design, f_g1)))
    phi_m <- phi_m + ifelse(t_mask, r1 * as.double(design %*% u1), 0.0)
  }
  if (need_m0) {
    info0 <- crossprod(design[c_mask, , drop = FALSE])
    u0 <- chol_solve_sym(info0, as.double(crossprod(design, f_g0)))
    phi_m <- phi_m + ifelse(c_mask, r0 * as.double(design %*% u0), 0.0)
  }

  se_m_est <- sqrt(sum(phi_m * phi_m) / (nf * nf))
  inf_m <- inference_summary(tau, se_m_est, alpha)

  list(
    estimand = estimand,
    mu1 = as.double(mu1),
    mu0 = as.double(mu0),
    estimate = as.double(tau),
    se_eif = as.double(se_eif),
    se_m_est = as.double(se_m_est),
    ci_lower = inf_eif$ci_lower,
    ci_upper = inf_eif$ci_upper,
    p_value = inf_eif$p_value,
    inference_eif = inf_eif,
    inference_m_est = inf_m,
    gamma_treated = if (is.null(gamma1)) NULL else json_array(gamma1),
    gamma_control = if (is.null(gamma0)) NULL else json_array(gamma0),
    cross_fitted = FALSE,
    ess_treated = kish_ess(w1[t_mask]),
    ess_control = kish_ess(w0[c_mask])
  )
}

# ---------------------------------------------------------------------------
# 4. Hainmueller (2012) Entropy Balancing — Exact Dual Newton-Raphson
# ---------------------------------------------------------------------------

expand_moments <- function(x, order) {
  if (order == 1L) return(x)
  if (order == 2L) return(cbind(x, x * x))
  cbind(x, x * x, x * x * x)
}

independent_columns_qr <- function(a, tol = 1e-11) {
  n <- nrow(a)
  p <- ncol(a)
  if (p == 0L) return(integer(0))
  if (p == 1L) {
    return(if (sum(a * a) > 0.0) 1L else integer(0))
  }
  qr_res <- qr(a, LAPACK = TRUE)
  r_mat <- qr.R(qr_res)
  diag_abs <- abs(diag(r_mat))
  if (length(diag_abs) == 0L || diag_abs[1L] <= 0.0) return(integer(0))
  rnk <- sum(diag_abs > tol * diag_abs[1L])
  if (rnk == p) return(seq_len(p))

  # Deterministic left-to-right double classical Gram-Schmidt so lower-order
  # moments always precede duplicate higher-order powers (e.g. binary x^2 == x).
  col_norms <- sqrt(colSums(a * a))
  thresh <- tol * max(col_norms)
  selected <- integer(0)
  q_mat <- matrix(0.0, nrow = n, ncol = rnk)
  k <- 0L
  for (j in seq_len(p)) {
    v <- as.double(a[, j])
    if (k > 0L) {
      qk <- q_mat[, seq_len(k), drop = FALSE]
      v <- v - as.double(qk %*% crossprod(qk, v))
      v <- v - as.double(qk %*% crossprod(qk, v))
    }
    norm_v <- sqrt(sum(v * v))
    if (norm_v > thresh && k < rnk) {
      k <- k + 1L
      q_mat[, k] <- v / norm_v
      selected <- c(selected, j)
      if (k == rnk) break
    }
  }
  selected
}

solve_entropy_dual <- function(c_src, target_m, tol = 1e-12, max_iter = 200L, collinearity_tol = 1e-11) {
  n_s <- nrow(c_src)
  r_raw <- ncol(c_src)
  raw_means <- colMeans(c_src)
  raw_sds <- sqrt(colMeans((c_src - rep(raw_means, each = n_s))^2))

  non_const <- integer(0)
  for (j in seq_len(r_raw)) {
    if (raw_sds[j] <= 1e-14 * (1.0 + abs(raw_means[j]))) {
      diff_v <- abs(raw_means[j] - target_m[j])
      if (diff_v > max(tol, 1e-10) * (1.0 + abs(target_m[j]))) {
        stop(sprintf("Convex hull infeasible on constant column %d: diff=%.3e", j, diff_v))
      }
    } else {
      non_const <- c(non_const, j)
    }
  }

  nc_mat <- c_src[, non_const, drop = FALSE]
  nc_means <- raw_means[non_const]
  nc_sds <- raw_sds[non_const]
  centered_nc <- (nc_mat - rep(nc_means, each = n_s)) / rep(nc_sds, each = n_s)
  indep_local <- independent_columns_qr(centered_nc, collinearity_tol)
  retained <- non_const[indep_local]
  dropped <- r_raw - length(retained)

  scales <- raw_sds[retained]
  targets_ret <- target_m[retained]
  c_tilde <- (c_src[, retained, drop = FALSE] - rep(targets_ret, each = n_s)) / rep(scales, each = n_s)
  r <- ncol(c_tilde)

  log_q <- rep(-log(as.double(n_s)), n_s)
  z_tilde <- numeric(r)

  u <- log_q - as.double(c_tilde %*% z_tilde)
  l_val <- log_sum_exp(u)
  w <- exp(u - l_val)
  c_bar <- as.double(crossprod(c_tilde, w))
  g_inf <- max(abs(c_bar))

  iters <- 0L
  if (g_inf > tol) {
    for (it in seq_len(max_iter)) {
      iters <- it
      c_diff <- c_tilde - rep(c_bar, each = n_s)
      hess <- crossprod(c_diff, w * c_diff)
      hess <- 0.5 * (hess + t(hess))

      delta <- tryCatch({
        r_up <- chol(hess)
        backsolve(r_up, forwardsolve(r_up, c_bar, upper.tri = TRUE, transpose = TRUE))
      }, error = function(e) {
        tr_avg <- mean(diag(hess))
        if (!is.finite(tr_avg) || tr_avg <= 0.0) {
          stop("Entropy balancing Hessian singular")
        }
        solved <- NULL
        for (mu_fac in c(1e-10, 1e-8, 1e-6)) {
          hd <- hess
          diag(hd) <- diag(hd) + mu_fac * tr_avg
          solved <- tryCatch({
            r_up <- chol(hd)
            backsolve(r_up, forwardsolve(r_up, c_bar, upper.tri = TRUE, transpose = TRUE))
          }, error = function(e2) NULL)
          if (!is.null(solved)) break
        }
        if (is.null(solved)) {
          stop("Entropy balancing Hessian failed Cholesky factorization")
        }
        solved
      })

      dir_deriv <- -sum(c_bar * delta)
      if (!is.finite(dir_deriv) || dir_deriv >= 0.0) {
        stop("Entropy balancing non-descent direction")
      }

      step_alpha <- 1.0
      c1 <- 1e-4
      accepted <- FALSE
      near_opt <- abs(dir_deriv) <= 1e-10 * (1.0 + abs(l_val))
      for (ls_i in seq_len(45L)) {
        z_cand <- z_tilde + step_alpha * delta
        u_cand <- log_q - as.double(c_tilde %*% z_cand)
        l_cand <- log_sum_exp(u_cand)
        if (is.finite(l_cand)) {
          if (l_cand <= l_val + c1 * step_alpha * dir_deriv) {
            z_tilde <- z_cand
            u <- u_cand
            l_val <- l_cand
            w <- exp(u - l_val)
            c_bar <- as.double(crossprod(c_tilde, w))
            g_inf <- max(abs(c_bar))
            accepted <- TRUE
            break
          }
          if (near_opt && l_cand <= l_val + 1e-12 * (1.0 + abs(l_val))) {
            w_cand <- exp(u_cand - l_cand)
            c_bar_cand <- as.double(crossprod(c_tilde, w_cand))
            g_cand <- max(abs(c_bar_cand))
            if (is.finite(g_cand) && g_cand < g_inf) {
              z_tilde <- z_cand
              u <- u_cand
              l_val <- l_cand
              w <- w_cand
              c_bar <- c_bar_cand
              g_inf <- g_cand
              accepted <- TRUE
              break
            }
          }
        }
        step_alpha <- step_alpha * 0.5
      }
      if (!accepted) {
        stop("Entropy balancing line search failed")
      }
      if (g_inf <= tol) break
      if (max(abs(z_tilde)) > 500.0 || (max(w) > 1.0 - 1e-12 && g_inf > tol)) {
        stop("Entropy balancing convex hull infeasible")
      }
    }
  }

  dual_mult <- z_tilde / scales
  kl_div <- max(0.0, -sum(c_bar * z_tilde) - l_val)
  raw_imbal <- abs(as.double(crossprod(c_src, w)) - target_m)
  max_raw <- max(raw_imbal)
  w_l2 <- sqrt(sum(w * w))

  dual_json <- list(
    dual_multipliers = json_array(dual_mult),
    kl_divergence = as.double(kl_div),
    iterations = as.integer(iters),
    max_standardized_imbalance = as.double(g_inf),
    max_raw_imbalance = as.double(max_raw),
    retained_constraints = as.integer(r),
    dropped_collinear_constraints = as.integer(dropped),
    ess = kish_ess(w),
    weight_sum = as.double(sum(w)),
    weight_min = as.double(min(w)),
    weight_max = as.double(max(w)),
    weight_l2_norm = as.double(w_l2),
    weights_head = json_array(w[seq_len(min(20L, n_s))])
  )

  list(dual_json = dual_json, weights = w, retained = retained)
}

zhao_percival_projection <- function(moments_all, retained_cols, arm_mask, arm_weights, y, mu_arm) {
  c_ret_arm <- moments_all[arm_mask, retained_cols, drop = FALSE]
  design_arm <- cbind(1.0, c_ret_arm)
  y_c <- y[arm_mask] - mu_arm
  sw <- sqrt(arm_weights)
  gamma <- fit_ols_qr(design_arm * sw, y_c * sw)
  as.double(gamma[1L] + moments_all[, retained_cols, drop = FALSE] %*% gamma[-1L])
}

estimate_ebal <- function(y, d, x, estimand, moment_order = 1L, alpha = 0.05,
                          include_weights_head = TRUE) {
  n <- length(y)
  nf <- as.double(n)
  t_mask <- d == 1.0
  c_mask <- d == 0.0
  n1 <- as.double(sum(t_mask))
  n0 <- as.double(sum(c_mask))
  p_hat <- n1 / nf
  q_hat <- n0 / nf

  moments_all <- expand_moments(x, moment_order)
  w_treated <- numeric(n)
  w_control <- numeric(n)
  treated_dual <- NULL
  control_dual <- NULL

  if (estimand == "att") {
    wt_arm <- rep(1.0 / n1, as.integer(n1))
    target_m <- colMeans(moments_all[t_mask, , drop = FALSE])
    c_res <- solve_entropy_dual(moments_all[c_mask, , drop = FALSE], target_m)
    wc_arm <- c_res$weights
    control_dual <- c_res$dual_json
    w_treated[t_mask] <- wt_arm
    w_control[c_mask] <- wc_arm
    mu1 <- sum(wt_arm * y[t_mask])
    mu0 <- sum(wc_arm * y[c_mask])
    proj0 <- zhao_percival_projection(moments_all, c_res$retained, c_mask, wc_arm, y, mu0)
    phi <- ifelse(
      t_mask,
      (n1 * w_treated) * (y - mu1 - proj0) / p_hat,
      -(n1 * w_control) * (y - mu0 - proj0) / p_hat
    )
  } else if (estimand == "ate") {
    target_m <- colMeans(moments_all)
    t_res <- solve_entropy_dual(moments_all[t_mask, , drop = FALSE], target_m)
    c_res <- solve_entropy_dual(moments_all[c_mask, , drop = FALSE], target_m)
    wt_arm <- t_res$weights
    wc_arm <- c_res$weights
    treated_dual <- t_res$dual_json
    control_dual <- c_res$dual_json
    w_treated[t_mask] <- wt_arm
    w_control[c_mask] <- wc_arm
    mu1 <- sum(wt_arm * y[t_mask])
    mu0 <- sum(wc_arm * y[c_mask])
    proj1 <- zhao_percival_projection(moments_all, t_res$retained, t_mask, wt_arm, y, mu1)
    proj0 <- zhao_percival_projection(moments_all, c_res$retained, c_mask, wc_arm, y, mu0)
    phi <- (proj1 - proj0) + ifelse(
      t_mask,
      (nf * w_treated) * (y - mu1 - proj1),
      -(nf * w_control) * (y - mu0 - proj0)
    )
  } else if (estimand == "atc") {
    wc_arm <- rep(1.0 / n0, as.integer(n0))
    target_m <- colMeans(moments_all[c_mask, , drop = FALSE])
    t_res <- solve_entropy_dual(moments_all[t_mask, , drop = FALSE], target_m)
    wt_arm <- t_res$weights
    treated_dual <- t_res$dual_json
    w_treated[t_mask] <- wt_arm
    w_control[c_mask] <- wc_arm
    mu1 <- sum(wt_arm * y[t_mask])
    mu0 <- sum(wc_arm * y[c_mask])
    proj1 <- zhao_percival_projection(moments_all, t_res$retained, t_mask, wt_arm, y, mu1)
    phi <- ifelse(
      t_mask,
      (n0 * w_treated) * (y - mu1 - proj1) / q_hat,
      -(n0 * w_control) * (y - mu0 - proj1) / q_hat
    )
  } else {
    stop(sprintf("Unsupported ebal estimand: %s", estimand))
  }

  if (!include_weights_head) {
    if (!is.null(control_dual)) control_dual$weights_head <- NULL
    if (!is.null(treated_dual)) treated_dual$weights_head <- NULL
  }

  tau <- mu1 - mu0
  se_m_est <- sqrt(sum(phi * phi) / (nf * nf))
  se_fixed <- sqrt(
    sum((wt_arm * (y[t_mask] - mu1))^2) + sum((wc_arm * (y[c_mask] - mu0))^2)
  )
  inf_m <- inference_summary(tau, se_m_est, alpha)
  inf_f <- inference_summary(tau, se_fixed, alpha)

  out <- list(
    estimand = estimand,
    mu1 = as.double(mu1),
    mu0 = as.double(mu0),
    estimate = as.double(tau),
    se_m_est = as.double(se_m_est),
    se_fixed_weights = as.double(se_fixed),
    ci_lower = inf_m$ci_lower,
    ci_upper = inf_m$ci_upper,
    p_value = inf_m$p_value,
    inference_m_est = inf_m,
    inference_fixed = inf_f,
    ess_treated = kish_ess(wt_arm),
    ess_control = kish_ess(wc_arm),
    control_dual = control_dual,
    treated_dual = treated_dual
  )

  list(json = out, w_treated = w_treated, w_control = w_control)
}

# ---------------------------------------------------------------------------
# 5. Abadie & Imbens (2006 / 2011 / 2016) k-NN Matching
# ---------------------------------------------------------------------------

knn_1d_exact_k1 <- function(query_vals, cand_vals, cand_indices, tie_tol = 1e-12) {
  ord <- order(cand_vals, method = "radix")
  sv <- cand_vals[ord]
  si <- cand_indices[ord]
  m <- length(sv)
  n_q <- length(query_vals)

  pos <- findInterval(query_vals, sv)
  l_idx <- pmax(1L, pos)
  r_idx <- pmin(m, pos + 1L)
  dl <- abs(query_vals - sv[l_idx])
  dr <- abs(sv[r_idx] - query_vals)
  use_left <- (pos > 0L) & ((pos >= m) | (dl <= dr))
  best_pos <- ifelse(use_left, l_idx, r_idx)
  best_d <- ifelse(use_left, dl, dr)
  thresh <- best_d + tie_tol * pmax(best_d, 1.0)

  prev_l <- pmax(1L, best_pos - 1L)
  next_r <- pmin(m, best_pos + 1L)
  has_tie <- ((best_pos > 1L) & (abs(sv[prev_l] - query_vals) <= thresh)) |
             ((best_pos < m) & (abs(sv[next_r] - query_vals) <= thresh))

  extra <- list()
  tie_ids <- which(has_tie)
  if (length(tie_ids) > 0L) {
    for (q_i in tie_ids) {
      t_val <- query_vals[q_i]
      th <- thresh[q_i]
      lo <- max(1L, findInterval(t_val - th, sv, left.open = TRUE))
      hi <- min(m, findInterval(t_val + th, sv) + 1L)
      sl <- lo:hi
      ds <- abs(sv[sl] - t_val)
      keep <- ds <= th
      extra[[as.character(q_i)]] <- list(ids = si[sl][keep], dists = ds[keep])
    }
  }

  list(base_idx = si[best_pos], base_d = best_d, extra = extra)
}

knn_1d_exact_exclude_k2 <- function(query_vals, cand_vals, cand_indices, exclude_indices, tie_tol = 1e-12) {
  ord <- order(cand_vals, method = "radix")
  sv <- cand_vals[ord]
  si <- cand_indices[ord]
  m <- length(sv)
  n_q <- length(query_vals)
  pos <- findInterval(query_vals, sv)

  # Window [-4, +4] around sorted position (9 columns total, strictly vectorized).
  offsets <- -4L:4L
  n_win <- length(offsets)

  min1 <- rep(Inf, n_q)
  min2 <- rep(Inf, n_q)
  min3 <- rep(Inf, n_q)
  idx1 <- integer(n_q)
  idx2 <- integer(n_q)

  for (w_col in seq_len(n_win)) {
    p_col <- pos + offsets[w_col]
    valid <- (p_col >= 1L) & (p_col <= m)
    p_safe <- pmin(pmax(p_col, 1L), m)
    c_id <- si[p_safe]
    dist_c <- abs(sv[p_safe] - query_vals)
    dist_c[!valid | (c_id == exclude_indices)] <- Inf

    lt1 <- dist_c < min1
    if (any(lt1)) {
      min3[lt1] <- min2[lt1]
      min2[lt1] <- min1[lt1]
      idx2[lt1] <- idx1[lt1]
      min1[lt1] <- dist_c[lt1]
      idx1[lt1] <- c_id[lt1]
    }
    lt2 <- (!lt1) & (dist_c < min2)
    if (any(lt2)) {
      min3[lt2] <- min2[lt2]
      min2[lt2] <- dist_c[lt2]
      idx2[lt2] <- c_id[lt2]
    }
    lt3 <- (!lt1) & (!lt2) & (dist_c < min3)
    if (any(lt3)) {
      min3[lt3] <- dist_c[lt3]
    }
  }

  thresh <- min2 + tie_tol * pmax(min2, 1.0)
  left_edge_p <- pmax(1L, pos - 4L)
  right_edge_p <- pmin(m, pos + 4L)
  at_left <- (pos - 4L > 1L) & (abs(query_vals - sv[left_edge_p]) <= thresh)
  at_right <- (pos + 4L < m) & (abs(sv[right_edge_p] - query_vals) <= thresh)
  need_exact <- (min3 <= thresh) | at_left | at_right | (!is.finite(min2))

  extra <- list()
  tie_ids <- which(need_exact)
  if (length(tie_ids) > 0L) {
    for (q_i in tie_ids) {
      t_val <- query_vals[q_i]
      excl <- exclude_indices[q_i]
      if (!is.finite(min2[q_i])) {
        rad <- 20L
        repeat {
          lo2 <- max(1L, pos[q_i] - rad)
          hi2 <- min(m, pos[q_i] + rad)
          sl2 <- lo2:hi2
          ids2 <- si[sl2]
          ds2 <- abs(sv[sl2] - t_val)
          keep_v <- ids2 != excl
          if (sum(keep_v) >= 2L || (lo2 == 1L && hi2 == m)) break
          rad <- rad * 2L
        }
        ids2 <- ids2[keep_v]
        ds2 <- ds2[keep_v]
        o2 <- order(ds2)
        dk2 <- ds2[o2[2L]]
        th2 <- dk2 + tie_tol * max(dk2, 1.0)
        lo_f <- max(1L, findInterval(t_val - th2, sv, left.open = TRUE))
        hi_f <- min(m, findInterval(t_val + th2, sv) + 1L)
        sl_f <- lo_f:hi_f
        ids_f <- si[sl_f]
        ds_f <- abs(sv[sl_f] - t_val)
        keep_f <- (ids_f != excl) & (ds_f <= th2)
        extra[[as.character(q_i)]] <- list(ids = ids_f[keep_f], dists = ds_f[keep_f])
      } else {
        th <- thresh[q_i]
        lo <- max(1L, findInterval(t_val - th, sv, left.open = TRUE))
        hi <- min(m, findInterval(t_val + th, sv) + 1L)
        sl <- lo:hi
        ids <- si[sl]
        ds <- abs(sv[sl] - t_val)
        keep <- (ids != excl) & (ds <= th)
        if (sum(keep) < 2L) {
          rad <- 20L
          repeat {
            lo2 <- max(1L, pos[q_i] - rad)
            hi2 <- min(m, pos[q_i] + rad)
            sl2 <- lo2:hi2
            ids2 <- si[sl2]
            ds2 <- abs(sv[sl2] - t_val)
            keep_v <- ids2 != excl
            if (sum(keep_v) >= 2L || (lo2 == 1L && hi2 == m)) break
            rad <- rad * 2L
          }
          ids2 <- ids2[keep_v]
          ds2 <- ds2[keep_v]
          o2 <- order(ds2)
          dk2 <- ds2[o2[2L]]
          th2 <- dk2 + tie_tol * max(dk2, 1.0)
          lo_f <- max(1L, findInterval(t_val - th2, sv, left.open = TRUE))
          hi_f <- min(m, findInterval(t_val + th2, sv) + 1L)
          sl_f <- lo_f:hi_f
          ids_f <- si[sl_f]
          ds_f <- abs(sv[sl_f] - t_val)
          keep_f <- (ids_f != excl) & (ds_f <= th2)
          extra[[as.character(q_i)]] <- list(ids = ids_f[keep_f], dists = ds_f[keep_f])
        } else {
          extra[[as.character(q_i)]] <- list(ids = ids[keep], dists = ds[keep])
        }
      }
    }
  }

  list(base_mat = cbind(idx1, idx2), base_d = cbind(min1, min2), extra = extra)
}

knn_multivar_tie_exact <- function(z_q, z_c, cand_indices, k, exclude_self = FALSE, tie_tol = 1e-12) {
  n_q <- nrow(z_q)
  n_c <- nrow(z_c)
  nq <- rowSums(z_q * z_q)
  nc <- rowSums(z_c * z_c)
  d2 <- outer(nq, nc, "+") - 2.0 * tcrossprod(z_q, z_c)
  if (exclude_self) {
    diag(d2) <- Inf
  }

  out <- vector("list", n_q)
  for (r_i in seq_len(n_q)) {
    row_d2 <- d2[r_i, ]
    kth_d2 <- sort.int(row_d2, partial = k)[k]
    dk_approx <- sqrt(max(0.0, kth_d2))
    slack <- 1e-10 * (nq[r_i] + nc) + 1e-10 + 4.0 * tie_tol * max(dk_approx, 1.0)^2
    cand_cols <- which(row_d2 <= kth_d2 + slack)
    n_cand <- length(cand_cols)
    diff_m <- z_c[cand_cols, , drop = FALSE] - rep(z_q[r_i, ], each = n_cand)
    exact_d <- sqrt(rowSums(diff_m * diff_m))
    dk <- sort.int(exact_d, partial = k)[k]
    th <- dk + tie_tol * max(dk, 1.0)
    keep <- exact_d <= th
    kept_d <- exact_d[keep]
    kept_id <- cand_indices[cand_cols[keep]]
    ord <- order(kept_d, kept_id)
    out[[r_i]] <- list(dists = kept_d[ord], ids = kept_id[ord])
  }
  out
}

estimate_matching_1d_ps <- function(y, d, x, ps, estimand = "att", n_matches = 1L,
                                      variance_matches = 2L, bias_adjust = "unweighted",
                                      tie_tol = 1e-12, alpha = 0.05) {
  if (estimand != "att" || n_matches != 1L || variance_matches != 2L) {
    return(estimate_matching_general(y, d, x, ps, estimand, "ps", n_matches,
                                     variance_matches, bias_adjust, tie_tol, alpha))
  }

  n <- length(y)
  nf <- as.double(n)
  e <- ps$probs
  design <- ps$design
  t_idx <- which(d == 1.0)
  c_idx <- which(d == 0.0)
  n1 <- length(t_idx)
  n0 <- length(c_idx)
  n1f <- as.double(n1)

  opp <- knn_1d_exact_k1(e[t_idx], e[c_idx], c_idx, tie_tol = tie_tol)
  opp_base <- opp$base_idx
  opp_d_base <- opp$base_d
  opp_extra <- opp$extra

  match_counts <- numeric(n)
  match_counts_sq <- numeric(n)
  y0_hat <- numeric(n1)

  if (length(opp_extra) == 0L) {
    cnt <- as.double(tabulate(opp_base, nbins = n))
    match_counts <- cnt
    match_counts_sq <- cnt
    y0_hat <- y[opp_base]
    dist_sum <- sum(opp_d_base)
    max_dist <- max(opp_d_base)
    pair_count <- as.double(n1)
  } else {
    tie_pos <- as.integer(names(opp_extra))
    mask_no <- rep(TRUE, n1)
    mask_no[tie_pos] <- FALSE
    cnt_no <- as.double(tabulate(opp_base[mask_no], nbins = n))
    match_counts <- cnt_no
    match_counts_sq <- cnt_no
    y0_hat[mask_no] <- y[opp_base[mask_no]]
    dist_sum <- sum(opp_d_base[mask_no])
    max_dist <- if (any(mask_no)) max(opp_d_base[mask_no]) else 0.0
    pair_count <- as.double(sum(mask_no))
    for (nm in names(opp_extra)) {
      q_i <- as.integer(nm)
      ids <- opp_extra[[nm]]$ids
      ds <- opp_extra[[nm]]$dists
      mf <- as.double(length(ids))
      match_counts[ids] <- match_counts[ids] + 1.0 / mf
      match_counts_sq[ids] <- match_counts_sq[ids] + 1.0 / (mf * mf)
      y0_hat[q_i] <- mean(y[ids])
      dist_sum <- dist_sum + sum(ds)
      max_dist <- max(max_dist, max(ds))
      pair_count <- pair_count + mf
    }
  }

  tau_uncorr <- y[t_idx] - y0_hat
  est_uncorr <- mean(tau_uncorr)

  if (bias_adjust == "none") {
    tau_i <- tau_uncorr
    est_final <- est_uncorr
    bias_corr <- 0.0
  } else {
    dc <- cbind(1.0, x[c_idx, , drop = FALSE])
    if (bias_adjust == "weighted") {
      sw <- sqrt(match_counts[c_idx])
      gamma0 <- fit_ols_qr(dc * sw, y[c_idx] * sw)
    } else {
      gamma0 <- fit_ols_qr(dc, y[c_idx])
    }
    g0 <- gamma0[-1L]
    xg <- as.double(x %*% g0)
    if (length(opp_extra) == 0L) {
      y0_tilde <- y0_hat + (xg[t_idx] - xg[opp_base])
    } else {
      tie_pos <- as.integer(names(opp_extra))
      mask_no <- rep(TRUE, n1)
      mask_no[tie_pos] <- FALSE
      y0_tilde <- y0_hat
      y0_tilde[mask_no] <- y0_hat[mask_no] + (xg[t_idx[mask_no]] - xg[opp_base[mask_no]])
      for (nm in names(opp_extra)) {
        q_i <- as.integer(nm)
        ids <- opp_extra[[nm]]$ids
        y0_tilde[q_i] <- mean(y[ids] + (xg[t_idx[q_i]] - xg[ids]))
      }
    }
    tau_i <- y[t_idx] - y0_tilde
    est_final <- mean(tau_i)
    bias_corr <- est_uncorr - est_final
  }

  # Within-arm conditional outcome variances with J = 2
  cond_var <- numeric(n)
  c_nbr_res <- NULL
  for (arm in c(1L, 0L)) {
    arm_idx <- if (arm == 1L) t_idx else c_idx
    w_res <- knn_1d_exact_exclude_k2(e[arm_idx], e[arm_idx], arm_idx, arm_idx, tie_tol = tie_tol)
    if (arm == 0L) c_nbr_res <- w_res
    base_m <- w_res$base_mat
    mean_y <- 0.5 * (y[base_m[, 1L]] + y[base_m[, 2L]])
    lj <- rep(2.0, length(arm_idx))
    if (length(w_res$extra) > 0L) {
      for (nm in names(w_res$extra)) {
        q_i <- as.integer(nm)
        ids <- w_res$extra[[nm]]$ids
        mean_y[q_i] <- mean(y[ids])
        lj[q_i] <- as.double(length(ids))
      }
    }
    diff_y <- y[arm_idx] - mean_y
    cond_var[arm_idx] <- (lj / (lj + 1.0)) * diff_y * diff_y
  }

  km_c <- match_counts[c_idx]
  km2_c <- match_counts_sq[c_idx]
  var_pop <- (sum((tau_i - est_final)^2) + sum((km_c * km_c - km2_c) * cond_var[c_idx])) / (n1f * n1f)
  var_samp <- (sum(cond_var[t_idx]) + sum((km_c * km_c) * cond_var[c_idx])) / (n1f * n1f)
  se_pop <- sqrt(max(0.0, var_pop))
  se_samp <- sqrt(max(0.0, var_samp))

  # Abadie & Imbens (2016) estimated-PS SE adjustment for ATT
  cb_i <- c_nbr_res$base_mat
  c0 <- c_idx
  c1 <- cb_i[, 1L]
  c2 <- cb_i[, 2L]
  y0 <- y[c0]
  y1 <- y[c1]
  y2 <- y[c2]
  ym <- (y0 + y1 + y2) / 3.0
  dy0 <- y0 - ym
  dy1 <- y1 - ym
  dy2 <- y2 - ym
  x0 <- design[c0, , drop = FALSE]
  x1 <- design[c1, , drop = FALSE]
  x2 <- design[c2, , drop = FALSE]
  xm <- (x0 + x1 + x2) / 3.0
  local_cov_c <- (dy0 * (x0 - xm) + dy1 * (x1 - xm) + dy2 * (x2 - xm)) * 0.5
  if (length(c_nbr_res$extra) > 0L) {
    for (nm in names(c_nbr_res$extra)) {
      q_i <- as.integer(nm)
      all_ids <- c(c_idx[q_i], c_nbr_res$extra[[nm]]$ids)
      yy <- y[all_ids] - mean(y[all_ids])
      xx <- design[all_ids, , drop = FALSE]
      xx <- xx - rep(colMeans(xx), each = nrow(xx))
      local_cov_c[q_i, ] <- as.double(crossprod(xx, yy)) / as.double(length(all_ids) - 1L)
    }
  }

  p_ret <- n1f / nf
  ec <- e[c_idx]
  c2_raw <- as.double(crossprod(design[t_idx, , drop = FALSE], (tau_i - est_final) * (1.0 - e[t_idx]))) / nf
  c_e1me <- as.double(crossprod(local_cov_c, ec)) / nf
  c_e2 <- as.double(crossprod(local_cov_c, (ec * ec) / (1.0 - ec))) / nf
  c_tot <- c2_raw + c_e2
  c_tau <- c2_raw - c_e1me
  q_tot <- sum(c_tot * chol_solve_sym(ps$fisher, c_tot))
  q_tau <- sum(c_tau * chol_solve_sym(ps$fisher, c_tau))
  se_ai_2016 <- sqrt(max(0.0, var_pop - q_tot / (p_ret * p_ret) + q_tau / (p_ret * p_ret)))

  inf_pop <- inference_summary(est_final, se_pop, alpha)
  inf_samp <- inference_summary(est_final, se_samp, alpha)

  wt_out <- numeric(n)
  wc_out <- numeric(n)
  wt_out[t_idx] <- 1.0
  wc_out[c_idx] <- km_c

  out <- list(
    estimand = estimand,
    estimate = as.double(est_final),
    estimate_uncorrected = as.double(est_uncorr),
    bias_correction = as.double(bias_corr),
    se_ai_population = as.double(se_pop),
    se_ai_sample = as.double(se_samp),
    se_ai_2016_ps = as.double(se_ai_2016),
    inference_population = inf_pop,
    inference_sample = inf_samp,
    n_matched_treated = as.integer(n1),
    n_matched_control = as.integer(sum(km_c > 0.0)),
    dropped_units = 0L,
    mean_match_distance = as.double(dist_sum / pair_count),
    max_match_distance = as.double(max_dist)
  )

  list(json = out, w_treated = wt_out, w_control = wc_out)
}

estimate_matching_general <- function(y, d, x, ps, estimand, metric, n_matches = 1L,
                                      variance_matches = 2L, bias_adjust = "unweighted",
                                      tie_tol = 1e-12, alpha = 0.05) {
  n <- length(y)
  nf <- as.double(n)
  t_idx <- which(d == 1.0)
  c_idx <- which(d == 0.0)
  n1 <- length(t_idx)
  n0 <- length(c_idx)

  if (metric == "mahalanobis") {
    cov_x <- stats::cov(x)
    r_up <- chol(cov_x)
    z <- t(forwardsolve(r_up, t(x), upper.tri = TRUE, transpose = TRUE))
    is_1d <- FALSE
  } else if (metric == "ivariance") {
    sd_x <- sqrt(apply(x, 2L, stats::var))
    z <- x / rep(sd_x, each = n)
    is_1d <- FALSE
  } else if (metric == "euclidean") {
    z <- x
    is_1d <- FALSE
  } else if (metric == "ps") {
    z <- matrix(ps$probs, ncol = 1L)
    is_1d <- TRUE
  } else {
    stop(sprintf("Unknown matching metric: %s", metric))
  }

  matches <- vector("list", n)
  if (estimand %in% c("ate", "att")) {
    raw_t <- knn_multivar_tie_exact(z[t_idx, , drop = FALSE], z[c_idx, , drop = FALSE],
                                    c_idx, n_matches, exclude_self = FALSE, tie_tol = tie_tol)
    for (pos in seq_len(n1)) {
      matches[[t_idx[pos]]] <- raw_t[[pos]]
    }
  }
  if (estimand %in% c("ate", "atc")) {
    raw_c <- knn_multivar_tie_exact(z[c_idx, , drop = FALSE], z[t_idx, , drop = FALSE],
                                    t_idx, n_matches, exclude_self = FALSE, tie_tol = tie_tol)
    for (pos in seq_len(n0)) {
      matches[[c_idx[pos]]] <- raw_c[[pos]]
    }
  }

  target_units <- if (estimand == "ate") seq_len(n) else if (estimand == "att") t_idx else c_idx

  match_counts <- numeric(n)
  match_counts_sq <- numeric(n)
  tau_uncorr <- numeric(n)
  dist_sum <- 0.0
  pair_count <- 0.0
  max_dist <- 0.0

  for (u in target_units) {
    jm <- matches[[u]]
    ids <- jm$ids
    ds <- jm$dists
    mf <- as.double(length(ids))
    inv_m <- 1.0 / mf
    inv_m2 <- inv_m * inv_m
    match_counts[ids] <- match_counts[ids] + inv_m
    match_counts_sq[ids] <- match_counts_sq[ids] + inv_m2
    dist_sum <- dist_sum + sum(ds)
    pair_count <- pair_count + mf
    max_dist <- max(max_dist, max(ds))
    mean_yj <- sum(y[ids]) * inv_m
    tau_uncorr[u] <- if (d[u] == 1.0) y[u] - mean_yj else mean_yj - y[u]
  }

  est_uncorr <- mean(tau_uncorr[target_units])
  tau_i <- tau_uncorr

  if (bias_adjust == "none") {
    est_final <- est_uncorr
    bias_corr <- 0.0
  } else {
    g0 <- NULL
    g1 <- NULL
    if (estimand %in% c("ate", "att")) {
      dc <- cbind(1.0, x[c_idx, , drop = FALSE])
      if (bias_adjust == "weighted") {
        sw <- sqrt(match_counts[c_idx])
        gamma0 <- fit_ols_qr(dc * sw, y[c_idx] * sw)
      } else {
        gamma0 <- fit_ols_qr(dc, y[c_idx])
      }
      g0 <- gamma0[-1L]
    }
    if (estimand %in% c("ate", "atc")) {
      dt <- cbind(1.0, x[t_idx, , drop = FALSE])
      if (bias_adjust == "weighted") {
        sw <- sqrt(match_counts[t_idx])
        gamma1 <- fit_ols_qr(dt * sw, y[t_idx] * sw)
      } else {
        gamma1 <- fit_ols_qr(dt, y[t_idx])
      }
      g1 <- gamma1[-1L]
    }
    xg0 <- if (!is.null(g0)) as.double(x %*% g0) else NULL
    xg1 <- if (!is.null(g1)) as.double(x %*% g1) else NULL
    for (u in target_units) {
      ids <- matches[[u]]$ids
      if (d[u] == 1.0) {
        y0_t <- mean(y[ids] + (xg0[u] - xg0[ids]))
        tau_i[u] <- y[u] - y0_t
      } else {
        y1_t <- mean(y[ids] + (xg1[u] - xg1[ids]))
        tau_i[u] <- y1_t - y[u]
      }
    }
    est_final <- mean(tau_i[target_units])
    bias_corr <- est_uncorr - est_final
  }

  # Within-arm variance matches
  cond_var <- numeric(n)
  w_t <- knn_multivar_tie_exact(z[t_idx, , drop = FALSE], z[t_idx, , drop = FALSE],
                                t_idx, variance_matches, exclude_self = TRUE, tie_tol = tie_tol)
  w_c <- knn_multivar_tie_exact(z[c_idx, , drop = FALSE], z[c_idx, , drop = FALSE],
                                c_idx, variance_matches, exclude_self = TRUE, tie_tol = tie_tol)
  for (pos in seq_len(n1)) {
    u <- t_idx[pos]
    ids <- w_t[[pos]]$ids
    lj <- as.double(length(ids))
    my <- mean(y[ids])
    cond_var[u] <- (lj / (lj + 1.0)) * (y[u] - my)^2
  }
  for (pos in seq_len(n0)) {
    u <- c_idx[pos]
    ids <- w_c[[pos]]$ids
    lj <- as.double(length(ids))
    my <- mean(y[ids])
    cond_var[u] <- (lj / (lj + 1.0)) * (y[u] - my)^2
  }

  wt_out <- numeric(n)
  wc_out <- numeric(n)
  if (estimand == "ate") {
    km <- match_counts
    km2 <- match_counts_sq
    var_pop <- sum((tau_i - est_final)^2 + (km * km + 2.0 * km - km2) * cond_var) / (nf * nf)
    var_samp <- sum((1.0 + km)^2 * cond_var) / (nf * nf)
    wt_out[t_idx] <- 1.0 + km[t_idx]
    wc_out[c_idx] <- 1.0 + km[c_idx]
    n_mt <- n1
    n_mc <- n0
  } else if (estimand == "att") {
    n1f <- as.double(n1)
    km_c <- match_counts[c_idx]
    km2_c <- match_counts_sq[c_idx]
    var_pop <- (sum((tau_i[t_idx] - est_final)^2) + sum((km_c * km_c - km2_c) * cond_var[c_idx])) / (n1f * n1f)
    var_samp <- (sum(cond_var[t_idx]) + sum(km_c * km_c * cond_var[c_idx])) / (n1f * n1f)
    wt_out[t_idx] <- 1.0
    wc_out[c_idx] <- km_c
    n_mt <- n1
    n_mc <- sum(km_c > 0.0)
  } else {
    n0f <- as.double(n0)
    km_t <- match_counts[t_idx]
    km2_t <- match_counts_sq[t_idx]
    var_pop <- (sum((tau_i[c_idx] - est_final)^2) + sum((km_t * km_t - km2_t) * cond_var[t_idx])) / (n0f * n0f)
    var_samp <- (sum(cond_var[c_idx]) + sum(km_t * km_t * cond_var[t_idx])) / (n0f * n0f)
    wt_out[t_idx] <- km_t
    wc_out[c_idx] <- 1.0
    n_mt <- sum(km_t > 0.0)
    n_mc <- n0
  }

  se_pop <- sqrt(max(0.0, var_pop))
  se_samp <- sqrt(max(0.0, var_samp))

  se_ai_2016 <- NULL
  if (is_1d && !is.null(ps)) {
    design <- ps$design
    k_des <- ncol(design)
    e <- ps$probs
    j_cov_t <- min(max(variance_matches, 2L), n1 - 1L)
    j_cov_c <- min(max(variance_matches, 2L), n0 - 1L)
    t_nbrs <- knn_multivar_tie_exact(z[t_idx, , drop = FALSE], z[t_idx, , drop = FALSE],
                                     t_idx, j_cov_t, exclude_self = TRUE, tie_tol = tie_tol)
    c_nbrs <- knn_multivar_tie_exact(z[c_idx, , drop = FALSE], z[c_idx, , drop = FALSE],
                                     c_idx, j_cov_c, exclude_self = TRUE, tie_tol = tie_tol)
    local_cov <- matrix(0.0, nrow = n, ncol = k_des)
    for (pair_arm in list(list(idx = t_idx, nbrs = t_nbrs), list(idx = c_idx, nbrs = c_nbrs))) {
      a_idx <- pair_arm$idx
      a_nbrs <- pair_arm$nbrs
      for (pos in seq_along(a_idx)) {
        u <- a_idx[pos]
        ids <- c(u, a_nbrs[[pos]]$ids)
        yy <- y[ids] - mean(y[ids])
        xx <- design[ids, , drop = FALSE]
        xx <- xx - rep(colMeans(xx), each = nrow(xx))
        local_cov[u, ] <- as.double(crossprod(xx, yy)) / as.double(length(ids) - 1L)
      }
    }
    if (estimand == "ate") {
      wts <- ifelse(d == 1.0, (1.0 - e) / e, e / (1.0 - e))
      c_vec <- as.double(crossprod(local_cov, wts)) / nf
      quad <- sum(c_vec * chol_solve_sym(ps$fisher, c_vec))
      se_ai_2016 <- sqrt(max(0.0, var_pop - quad))
    } else if (estimand == "att") {
      p_ret <- as.double(n1) / nf
      ec <- e[c_idx]
      c2_raw <- as.double(crossprod(design[t_idx, , drop = FALSE], (tau_i[t_idx] - est_final) * (1.0 - e[t_idx]))) / nf
      c_e1me <- as.double(crossprod(local_cov[c_idx, , drop = FALSE], ec)) / nf
      c_e2 <- as.double(crossprod(local_cov[c_idx, , drop = FALSE], (ec * ec) / (1.0 - ec))) / nf
      c_tot <- c2_raw + c_e2
      c_tau <- c2_raw - c_e1me
      q_tot <- sum(c_tot * chol_solve_sym(ps$fisher, c_tot))
      q_tau <- sum(c_tau * chol_solve_sym(ps$fisher, c_tau))
      se_ai_2016 <- sqrt(max(0.0, var_pop - q_tot / (p_ret * p_ret) + q_tau / (p_ret * p_ret)))
    } else {
      q_ret <- as.double(n0) / nf
      et <- e[t_idx]
      om <- 1.0 - et
      c2_raw <- as.double(crossprod(design[c_idx, , drop = FALSE], (tau_i[c_idx] - est_final) * e[c_idx])) / nf
      c_e1me <- as.double(crossprod(local_cov[t_idx, , drop = FALSE], om)) / nf
      c_1me2 <- as.double(crossprod(local_cov[t_idx, , drop = FALSE], (om * om) / et)) / nf
      c_tot <- c2_raw - c_1me2
      c_tau <- c2_raw + c_e1me
      q_tot <- sum(c_tot * chol_solve_sym(ps$fisher, c_tot))
      q_tau <- sum(c_tau * chol_solve_sym(ps$fisher, c_tau))
      se_ai_2016 <- sqrt(max(0.0, var_pop - q_tot / (q_ret * q_ret) + q_tau / (q_ret * q_ret)))
    }
  }

  inf_pop <- inference_summary(est_final, se_pop, alpha)
  inf_samp <- inference_summary(est_final, se_samp, alpha)

  out <- list(
    estimand = estimand,
    estimate = as.double(est_final),
    estimate_uncorrected = as.double(est_uncorr),
    bias_correction = as.double(bias_corr),
    se_ai_population = as.double(se_pop),
    se_ai_sample = as.double(se_samp),
    se_ai_2016_ps = if (is.null(se_ai_2016)) NULL else as.double(se_ai_2016),
    inference_population = inf_pop,
    inference_sample = inf_samp,
    n_matched_treated = as.integer(n_mt),
    n_matched_control = as.integer(n_mc),
    dropped_units = 0L,
    mean_match_distance = as.double(dist_sum / pair_count),
    max_match_distance = as.double(max_dist)
  )

  list(json = out, w_treated = wt_out, w_control = wc_out)
}

# ---------------------------------------------------------------------------
# 6. Pre/Post Balance Diagnostics (SMD, Variance Ratio, Weighted KS, ESS)
# ---------------------------------------------------------------------------

weighted_mean_var <- function(values, w_norm, sum_w_sq) {
  mu <- sum(w_norm * values)
  denom <- 1.0 - sum_w_sq
  if (denom <= 1e-15) {
    return(list(mu = mu, var = 0.0))
  }
  v <- sum(w_norm * (values - mu)^2) / denom
  list(mu = mu, var = max(0.0, v))
}

ks_pre_post <- function(xt, wt_norm, xc, wc_norm) {
  n1 <- length(xt)
  n0 <- length(xc)
  x_all <- c(xt, xc)
  ord <- order(x_all, method = "radix")
  xs <- x_all[ord]
  g_t <- c(rep(1.0, n1), rep(0.0, n0))[ord]
  g_c <- 1.0 - g_t
  cdf1_pre <- cumsum(g_t) / as.double(n1)
  cdf0_pre <- cumsum(g_c) / as.double(n0)
  cdf1_post <- cumsum(c(wt_norm, numeric(n0))[ord])
  cdf0_post <- cumsum(c(numeric(n1), wc_norm)[ord])

  n_all <- length(xs)
  knot_end <- c(xs[-n_all] != xs[-1L], TRUE)
  ks_pre <- min(max(max(abs(cdf1_pre[knot_end] - cdf0_pre[knot_end])), 0.0), 1.0)
  ks_post <- min(max(max(abs(cdf1_post[knot_end] - cdf0_post[knot_end])), 0.0), 1.0)
  c(ks_pre, ks_post)
}

compute_balance <- function(x, d, feature_names, w_treated, w_control,
                            denominator = "pooled", smd_threshold = 0.10) {
  t_mask <- d == 1.0
  c_mask <- d == 0.0
  wt_raw <- w_treated[t_mask]
  wc_raw <- w_control[c_mask]
  wt_norm <- wt_raw / sum(wt_raw)
  wc_norm <- wc_raw / sum(wc_raw)
  sum_wt_sq <- sum(wt_norm * wt_norm)
  sum_wc_sq <- sum(wc_norm * wc_norm)

  p <- ncol(x)
  rows <- vector("list", p)
  abs_pre <- numeric(p)
  abs_post <- numeric(p)

  for (j in seq_len(p)) {
    xt <- x[t_mask, j]
    xc <- x[c_mask, j]
    m1_pre <- mean(xt)
    m0_pre <- mean(xc)
    v1_pre <- stats::var(xt)
    v0_pre <- stats::var(xc)
    sd1_pre <- sqrt(max(0.0, v1_pre))
    sd0_pre <- sqrt(max(0.0, v0_pre))

    wm1 <- weighted_mean_var(xt, wt_norm, sum_wt_sq)
    wm0 <- weighted_mean_var(xc, wc_norm, sum_wc_sq)

    if (denominator == "pooled") {
      denom <- sqrt(max(0.0, 0.5 * (v1_pre + v0_pre)))
    } else if (denominator == "treated") {
      denom <- sd1_pre
    } else if (denominator == "control") {
      denom <- sd0_pre
    } else {
      stop(sprintf("Unknown SMD denominator: %s", denominator))
    }

    smd_pre <- if (denom > 0.0) (m1_pre - m0_pre) / denom else if (m1_pre == m0_pre) 0.0 else NaN
    smd_post <- if (denom > 0.0) (wm1$mu - wm0$mu) / denom else if (wm1$mu == wm0$mu) 0.0 else NaN
    vr_pre <- if (v0_pre > 0.0) v1_pre / v0_pre else if (v1_pre == 0.0) 1.0 else Inf
    vr_post <- if (wm0$var > 0.0) wm1$var / wm0$var else if (wm1$var == 0.0) 1.0 else Inf
    ks_pair <- ks_pre_post(xt, wt_norm, xc, wc_norm)

    ap <- abs(smd_pre)
    ao <- abs(smd_post)
    abs_pre[j] <- ap
    abs_post[j] <- ao

    rows[[j]] <- list(
      name = feature_names[j],
      mean_treated_pre = as.double(m1_pre),
      mean_control_pre = as.double(m0_pre),
      mean_treated_post = as.double(wm1$mu),
      mean_control_post = as.double(wm0$mu),
      smd_pre = as.double(smd_pre),
      smd_post = as.double(smd_post),
      abs_smd_pre = as.double(ap),
      abs_smd_post = as.double(ao),
      variance_ratio_pre = as.double(vr_pre),
      variance_ratio_post = as.double(vr_post),
      ks_pre = as.double(ks_pair[1L]),
      ks_post = as.double(ks_pair[2L])
    )
  }

  ord <- order(abs_pre, decreasing = TRUE)
  rows <- rows[ord]
  pf <- as.double(p)

  list(
    max_abs_smd_pre = as.double(max(abs_pre)),
    max_abs_smd_post = as.double(max(abs_post)),
    mean_abs_smd_pre = as.double(sum(abs_pre) / pf),
    mean_abs_smd_post = as.double(sum(abs_post) / pf),
    share_below_0_10_pre = as.double(sum(abs_pre < smd_threshold) / pf),
    share_below_0_10_post = as.double(sum(abs_post < smd_threshold) / pf),
    ess_treated = kish_ess(wt_raw),
    ess_control = kish_ess(wc_raw),
    covariates = rows
  )
}

# ---------------------------------------------------------------------------
# Full Parity Suite & Scale Benchmark Pipeline
# ---------------------------------------------------------------------------

run_parity_suite <- function(y, d, x, names_x) {
  t0 <- proc.time()[["elapsed"]]

  ps_res <- fit_propensity_logit(x, d, names_x)
  ps_json <- ps_res$json
  ps <- ps_res$internal

  ipw_ate_ht <- estimate_ipw(y, d, ps, "ate", "horvitz_thompson")
  ipw_ate_hajek <- estimate_ipw(y, d, ps, "ate", "hajek")
  ipw_att_ht <- estimate_ipw(y, d, ps, "att", "horvitz_thompson")
  ipw_att_hajek <- estimate_ipw(y, d, ps, "att", "hajek")
  ipw_atc_hajek <- estimate_ipw(y, d, ps, "atc", "hajek")
  ipw_ato_hajek <- estimate_ipw(y, d, ps, "ato", "hajek")

  cache <- new.env(parent = emptyenv())
  aipw_ate <- estimate_aipw(y, d, ps, "ate", FALSE, cache = cache)
  aipw_ate_norm <- estimate_aipw(y, d, ps, "ate", TRUE, cache = cache)
  aipw_att <- estimate_aipw(y, d, ps, "att", FALSE, cache = cache)
  aipw_atc <- estimate_aipw(y, d, ps, "atc", FALSE, cache = cache)
  aipw_ato <- estimate_aipw(y, d, ps, "ato", FALSE, cache = cache)

  ebal_att_m1 <- estimate_ebal(y, d, x, "att", 1L, include_weights_head = TRUE)
  ebal_att_m2_out <- tryCatch({
    estimate_ebal(y, d, x, "att", 2L, include_weights_head = TRUE)$json
  }, error = function(e) {
    paste0("infeasible: ", conditionMessage(e))
  })
  ebal_ate_m1 <- estimate_ebal(y, d, x, "ate", 1L, include_weights_head = TRUE)

  m_att_mah_u <- estimate_matching_general(y, d, x, NULL, "att", "mahalanobis", 1L, 2L, "none")
  m_att_mah_bc <- estimate_matching_general(y, d, x, NULL, "att", "mahalanobis", 1L, 2L, "unweighted")
  m_ate_mah_bc <- estimate_matching_general(y, d, x, NULL, "ate", "mahalanobis", 1L, 2L, "unweighted")
  m_att_iv_bc <- estimate_matching_general(y, d, x, NULL, "att", "ivariance", 1L, 2L, "unweighted")
  m_att_ps_u <- estimate_matching_general(y, d, x, ps, "att", "ps", 1L, 2L, "none")

  bal_ipw_ate <- compute_balance(x, d, names_x, ipw_ate_hajek$w1, ipw_ate_hajek$w0, "pooled")
  bal_ato <- compute_balance(x, d, names_x, ipw_ato_hajek$w1, ipw_ato_hajek$w0, "pooled")
  bal_ebal_att <- compute_balance(x, d, names_x, ebal_att_m1$w_treated, ebal_att_m1$w_control, "treated")
  bal_match_att <- compute_balance(x, d, names_x, m_att_mah_bc$w_treated, m_att_mah_bc$w_control, "treated")

  elapsed_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  list(
    command = "parity",
    elapsed_ms = as.double(elapsed_ms),
    n_obs = as.integer(length(y)),
    n_treated = as.integer(sum(d == 1.0)),
    n_control = as.integer(sum(d == 0.0)),
    n_features = as.integer(ncol(x)),
    feature_names = json_array(names_x),
    propensity_mle = ps_json,
    ipw = list(
      ate_ht = ipw_ate_ht$json,
      ate_hajek = ipw_ate_hajek$json,
      att_ht = ipw_att_ht$json,
      att_hajek = ipw_att_hajek$json,
      atc_hajek = ipw_atc_hajek$json,
      ato_hajek = ipw_ato_hajek$json
    ),
    aipw = list(
      ate = aipw_ate,
      ate_normalized = aipw_ate_norm,
      att = aipw_att,
      atc = aipw_atc,
      ato = aipw_ato
    ),
    entropy_balancing = list(
      att_m1 = ebal_att_m1$json,
      att_m2 = ebal_att_m2_out,
      ate_m1 = ebal_ate_m1$json
    ),
    matching = list(
      att_mahalanobis_m1_uncorr = m_att_mah_u$json,
      att_mahalanobis_m1_bc = m_att_mah_bc$json,
      ate_mahalanobis_m1_bc = m_ate_mah_bc$json,
      att_ivariance_m1_bc = m_att_iv_bc$json,
      att_ps_m1_uncorr = m_att_ps_u$json
    ),
    balance = list(
      ipw_ate_hajek = bal_ipw_ate,
      ipw_ato_hajek = bal_ato,
      ebal_att_m1 = bal_ebal_att,
      matching_att_mahalanobis = bal_match_att
    )
  )
}

run_core_pipeline_r <- function(y, d, x, names_x) {
  ps_res <- fit_propensity_logit(x, d, names_x)
  ps_json <- ps_res$json
  ps <- ps_res$internal

  ipw_ate_hajek <- estimate_ipw(y, d, ps, "ate", "hajek")
  ipw_ate_ht <- estimate_ipw(y, d, ps, "ate", "horvitz_thompson")
  ipw_att_hajek <- estimate_ipw(y, d, ps, "att", "hajek")
  ipw_ato_hajek <- estimate_ipw(y, d, ps, "ato", "hajek")

  cache <- new.env(parent = emptyenv())
  aipw_ate <- estimate_aipw(y, d, ps, "ate", FALSE, cache = cache)
  aipw_att <- estimate_aipw(y, d, ps, "att", FALSE, cache = cache)
  aipw_ato <- estimate_aipw(y, d, ps, "ato", FALSE, cache = cache)

  ebal_att <- estimate_ebal(y, d, x, "att", 1L, include_weights_head = FALSE)
  ebal_ate <- estimate_ebal(y, d, x, "ate", 1L, include_weights_head = FALSE)

  match_ps_att <- estimate_matching_1d_ps(y, d, x, ps, "att", 1L, 2L, "unweighted")

  bal_ipw_ate <- compute_balance(x, d, names_x, ipw_ate_hajek$w1, ipw_ate_hajek$w0, "pooled")
  bal_ato <- compute_balance(x, d, names_x, ipw_ato_hajek$w1, ipw_ato_hajek$w0, "pooled")
  bal_ebal_att <- compute_balance(x, d, names_x, ebal_att$w_treated, ebal_att$w_control, "treated")

  list(
    ps_log_likelihood = ps_json$log_likelihood,
    ps_roc_auc = ps_json$roc_auc,
    ipw_ate_hajek = ipw_ate_hajek$json$estimate,
    ipw_ate_hajek_se = ipw_ate_hajek$json$se_m_est,
    ipw_ato_hajek = ipw_ato_hajek$json$estimate,
    ipw_ato_max_smd_post = bal_ato$max_abs_smd_post,
    aipw_ate = aipw_ate$estimate,
    aipw_ate_se_eif = aipw_ate$se_eif,
    aipw_att = aipw_att$estimate,
    ebal_att = ebal_att$json$estimate,
    ebal_att_se = ebal_att$json$se_m_est,
    ebal_att_max_smd_post = bal_ebal_att$max_abs_smd_post,
    ebal_ate = ebal_ate$json$estimate,
    match_ps_att = match_ps_att$json$estimate,
    match_ps_att_se = match_ps_att$json$se_ai_population
  )
}

# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

main <- function() {
  repo_root <- resolve_repo_root()
  parity_path <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_path <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_path <- file.path(repo_root, "benchmarks", "r_results.json")

  parity_data <- load_csv_dataset(parity_path)
  parity_metrics <- run_parity_suite(parity_data$y, parity_data$d, parity_data$x, parity_data$names)
  parity_ms <- parity_metrics$elapsed_ms

  scale_data <- load_csv_dataset(scale_path)
  scale_n <- as.integer(length(scale_data$y))
  scale_runs_ms <- numeric(0)

  # Cold warmup pass (mirrors Rust `ipw bench` & Python `bench_python.py` warm-median protocol).
  t_warm <- proc.time()[["elapsed"]]
  scale_key_estimates <- run_core_pipeline_r(scale_data$y, scale_data$d, scale_data$x, scale_data$names)
  cold_ms <- (proc.time()[["elapsed"]] - t_warm) * 1000.0

  # Run up to 3 timed warm iterations; fall back to cold pass if single run exceeds 15s.
  if (cold_ms <= 15000.0) {
    for (run_idx in 1L:3L) {
      tr0 <- proc.time()[["elapsed"]]
      scale_key_estimates <- run_core_pipeline_r(scale_data$y, scale_data$d, scale_data$x, scale_data$names)
      run_ms <- (proc.time()[["elapsed"]] - tr0) * 1000.0
      scale_runs_ms <- c(scale_runs_ms, run_ms)
      if (sum(scale_runs_ms) > 45000.0) {
        break
      }
    }
  } else {
    scale_runs_ms <- c(cold_ms)
  }
  scale_ms_median <- as.double(stats::median(scale_runs_ms))

  payload <- list(
    engine = "R",
    r_version = R.version.string,
    parity_metrics = parity_metrics,
    parity_ms = as.double(parity_ms),
    scale_ms_median = as.double(scale_ms_median),
    scale_runs_ms = json_array(scale_runs_ms),
    scale_n = scale_n,
    scale_key_estimates = scale_key_estimates
  )

  json_text <- paste0(to_json_lines(payload, 0L), "\n")
  out_dir <- dirname(out_path)
  if (!dir.exists(out_dir)) {
    dir.create(out_dir, recursive = TRUE)
  }
  writeLines(json_text, con = out_path, useBytes = TRUE, sep = "")

  cat(sprintf(
    "R benchmark complete (%s) | parity_ms=%.2f | scale_n=%d | scale_ms_median=%.2f | runs=%s | wrote %s\n",
    R.version.string,
    parity_ms,
    scale_n,
    scale_ms_median,
    paste(sprintf("%.2f", scale_runs_ms), collapse = ","),
    out_path
  ))
}

main()
