# Zero-dependency R wrapper for the pure-Rust `ipw` CLI binary (`ipw-rs`).
#
# Marshals R data.frames / data.tables to temporary CSV via `data.table::fwrite`
# (with base-R `write.csv` fallback), invokes the compiled Rust `ipw` binary
# built from `crates/ipw-cli`, and returns tidy R lists and data.frames.
#
# Usage:
#   source("wrappers/r/ipw.R")
#   res <- ipw_estimate(df, outcome = "y", treatment = "d", covariates = c("x1", "x2"))
#   print(res)

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------

.ipw_script_dir <- local({
  dir_path <- NULL
  tryCatch({
    for (i in rev(seq_len(sys.nframe()))) {
      of <- sys.frame(i)$ofile
      if (!is.null(of) && is.character(of) && nzchar(of)) {
        dir_path <- dirname(normalizePath(of, mustWork = FALSE))
        break
      }
    }
  }, error = function(e) NULL)
  if (is.null(dir_path)) {
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      dir_path <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    }
  }
  dir_path
})

ipw_find_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  exe_names <- if (is_win) c("ipw.exe", "ipw-cli.exe", "ipw", "ipw-cli") else c("ipw", "ipw-cli")

  is_exec <- function(p) {
    if (!is.character(p) || length(p) != 1L || !nzchar(p)) return(FALSE)
    if (!file.exists(p) || dir.exists(p)) return(FALSE)
    if (is_win) return(TRUE)
    file.access(p, mode = 1L) == 0L
  }

  if (!is.null(binary)) {
    p <- normalizePath(path.expand(binary), mustWork = FALSE)
    if (is_exec(p)) return(p)
    stop(sprintf("Specified ipw binary is not executable: %s", p), call. = FALSE)
  }

  for (env_key in c("IPW_BIN", "IPW_CLI_BIN")) {
    env_val <- Sys.getenv(env_key, unset = "")
    if (nzchar(env_val)) {
      p <- normalizePath(path.expand(env_val), mustWork = FALSE)
      if (is_exec(p)) return(p)
    }
  }

  target_roots <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    target_roots <- c(target_roots, path.expand(cargo_target))
  }
  if (!is.null(.ipw_script_dir)) {
    repo_root <- normalizePath(file.path(.ipw_script_dir, "..", ".."), mustWork = FALSE)
    target_roots <- c(target_roots, file.path(repo_root, "target"))
  }
  target_roots <- c(target_roots, file.path(getwd(), "target"))

  for (root in unique(target_roots)) {
    for (profile in c("release", "debug")) {
      for (name in exe_names) {
        cand <- file.path(root, profile, name)
        if (is_exec(cand)) {
          return(normalizePath(cand, mustWork = TRUE))
        }
      }
    }
  }

  for (name in c("ipw", "ipw-cli")) {
    found <- unname(Sys.which(name))
    if (nzchar(found) && is_exec(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate compiled `ipw` binary. Build it with `cargo build --release` ",
      "in the ipw-rs repository or set the IPW_BIN environment variable."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R RFC-8259 JSON parser (fallback when `jsonlite` is unavailable)
# ---------------------------------------------------------------------------

.ipw_parse_json_base <- function(text) {
  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  st <- new.env(parent = emptyenv())
  st$chars <- chars
  st$n <- length(chars)
  st$pos <- 1L

  skip_ws <- function() {
    while (st$pos <= st$n) {
      ch <- st$chars[st$pos]
      if (ch == " " || ch == "\t" || ch == "\n" || ch == "\r") {
        st$pos <- st$pos + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    st$pos <- st$pos + 1L
    out <- character(0L)
    start <- st$pos
    while (st$pos <= st$n) {
      ch <- st$chars[st$pos]
      if (ch == "\"") {
        if (st$pos > start) {
          out <- c(out, paste0(st$chars[start:(st$pos - 1L)], collapse = ""))
        }
        st$pos <- st$pos + 1L
        return(paste0(out, collapse = ""))
      }
      if (ch == "\\") {
        if (st$pos > start) {
          out <- c(out, paste0(st$chars[start:(st$pos - 1L)], collapse = ""))
        }
        st$pos <- st$pos + 1L
        if (st$pos > st$n) stop("Unterminated escape in JSON string", call. = FALSE)
        esc <- st$chars[st$pos]
        if (esc == "\"" || esc == "\\" || esc == "/") {
          out <- c(out, esc)
        } else if (esc == "b") {
          out <- c(out, "\b")
        } else if (esc == "f") {
          out <- c(out, "\f")
        } else if (esc == "n") {
          out <- c(out, "\n")
        } else if (esc == "r") {
          out <- c(out, "\r")
        } else if (esc == "t") {
          out <- c(out, "\t")
        } else if (esc == "u") {
          if (st$pos + 4L > st$n) stop("Truncated \\u escape in JSON string", call. = FALSE)
          hex <- paste0(st$chars[(st$pos + 1L):(st$pos + 4L)], collapse = "")
          out <- c(out, intToUtf8(strtoi(hex, base = 16L)))
          st$pos <- st$pos + 4L
        } else {
          out <- c(out, esc)
        }
        st$pos <- st$pos + 1L
        start <- st$pos
      } else {
        st$pos <- st$pos + 1L
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- st$pos
    if (st$pos <= st$n && st$chars[st$pos] == "-") {
      st$pos <- st$pos + 1L
    }
    while (st$pos <= st$n && grepl("^[0-9]$", st$chars[st$pos])) {
      st$pos <- st$pos + 1L
    }
    if (st$pos <= st$n && st$chars[st$pos] == ".") {
      st$pos <- st$pos + 1L
      while (st$pos <= st$n && grepl("^[0-9]$", st$chars[st$pos])) {
        st$pos <- st$pos + 1L
      }
    }
    if (st$pos <= st$n && (st$chars[st$pos] == "e" || st$chars[st$pos] == "E")) {
      st$pos <- st$pos + 1L
      if (st$pos <= st$n && (st$chars[st$pos] == "+" || st$chars[st$pos] == "-")) {
        st$pos <- st$pos + 1L
      }
      while (st$pos <= st$n && grepl("^[0-9]$", st$chars[st$pos])) {
        st$pos <- st$pos + 1L
      }
    }
    raw_num <- paste0(st$chars[start:(st$pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(raw_num))
    if (is.na(val)) stop(sprintf("Invalid JSON number: %s", raw_num), call. = FALSE)
    val
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L
    skip_ws()
    elems <- list()
    idx <- 0L
    if (st$pos <= st$n && st$chars[st$pos] == "]") {
      st$pos <- st$pos + 1L
      return(elems)
    }
    repeat {
      skip_ws()
      idx <- idx + 1L
      val <- parse_value()
      elems[idx] <- list(val)
      skip_ws()
      if (st$pos > st$n) stop("Unterminated JSON array", call. = FALSE)
      ch <- st$chars[st$pos]
      if (ch == "]") {
        st$pos <- st$pos + 1L
        break
      }
      if (ch != ",") stop(sprintf("Expected ',' or ']' in JSON array, got '%s'", ch), call. = FALSE)
      st$pos <- st$pos + 1L
    }
    if (length(elems) > 0L) {
      all_len1 <- all(vapply(elems, function(x) !is.null(x) && !is.list(x) && length(x) == 1L, logical(1L)))
      if (all_len1) {
        if (all(vapply(elems, is.numeric, logical(1L)))) {
          return(vapply(elems, as.double, double(1L)))
        }
        if (all(vapply(elems, is.character, logical(1L)))) {
          return(vapply(elems, as.character, character(1L)))
        }
        if (all(vapply(elems, is.logical, logical(1L)))) {
          return(vapply(elems, as.logical, logical(1L)))
        }
      }
    }
    elems
  }

  parse_object <- function() {
    st$pos <- st$pos + 1L
    skip_ws()
    keys <- character(0L)
    vals <- list()
    idx <- 0L
    if (st$pos <= st$n && st$chars[st$pos] == "}") {
      st$pos <- st$pos + 1L
      return(vals)
    }
    repeat {
      skip_ws()
      if (st$pos > st$n || st$chars[st$pos] != "\"") {
        stop("Expected string key in JSON object", call. = FALSE)
      }
      k <- parse_string()
      skip_ws()
      if (st$pos > st$n || st$chars[st$pos] != ":") {
        stop("Expected ':' after key in JSON object", call. = FALSE)
      }
      st$pos <- st$pos + 1L
      skip_ws()
      v <- parse_value()
      idx <- idx + 1L
      keys[idx] <- k
      vals[idx] <- list(v)
      skip_ws()
      if (st$pos > st$n) stop("Unterminated JSON object", call. = FALSE)
      ch <- st$chars[st$pos]
      if (ch == "}") {
        st$pos <- st$pos + 1L
        break
      }
      if (ch != ",") stop(sprintf("Expected ',' or '}' in JSON object, got '%s'", ch), call. = FALSE)
      st$pos <- st$pos + 1L
    }
    stats::setNames(vals, keys)
  }

  parse_value <- function() {
    skip_ws()
    if (st$pos > st$n) stop("Unexpected end of JSON input", call. = FALSE)
    ch <- st$chars[st$pos]
    if (ch == "{") return(parse_object())
    if (ch == "[") return(parse_array())
    if (ch == "\"") return(parse_string())
    if (ch == "t") {
      tok <- paste0(st$chars[st$pos:min(st$n, st$pos + 3L)], collapse = "")
      if (tok != "true") stop(sprintf("Invalid JSON token: %s", tok), call. = FALSE)
      st$pos <- st$pos + 4L
      return(TRUE)
    }
    if (ch == "f") {
      tok <- paste0(st$chars[st$pos:min(st$n, st$pos + 4L)], collapse = "")
      if (tok != "false") stop(sprintf("Invalid JSON token: %s", tok), call. = FALSE)
      st$pos <- st$pos + 5L
      return(FALSE)
    }
    if (ch == "n") {
      tok <- paste0(st$chars[st$pos:min(st$n, st$pos + 3L)], collapse = "")
      if (tok != "null") stop(sprintf("Invalid JSON token: %s", tok), call. = FALSE)
      st$pos <- st$pos + 4L
      return(NULL)
    }
    if (ch == "-" || grepl("^[0-9]$", ch)) {
      return(parse_number())
    }
    stop(sprintf("Unexpected character in JSON: '%s'", ch), call. = FALSE)
  }

  parse_value()
}

.ipw_read_json <- function(path) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(path, simplifyVector = TRUE, simplifyDataFrame = TRUE))
  }
  txt <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  .ipw_parse_json_base(txt)
}

# ---------------------------------------------------------------------------
# CSV marshaling (`data.table::fwrite`) & CLI runner
# ---------------------------------------------------------------------------

.ipw_reserved_cols <- c(
  "id", "unit_id", "obs_id", "row_id",
  "tract_fips", "county_fips", "state_fips",
  "prvdr_id", "hospital_id", "cluster", "cluster_id",
  "weight", "base_weight", "sampling_weight",
  "e_true", "true_ps", "ps_true", "true_propensity",
  "y0", "y1", "tau_true", "ite", "ite_true"
)

.ipw_prepare_csv <- function(data, outcome, treatment, covariates, weight) {
  if (is.character(data) && length(data) == 1L) {
    csv_path <- normalizePath(path.expand(data), mustWork = TRUE)
    return(list(
      csv_path = csv_path,
      is_temp = FALSE,
      outcome = outcome,
      treatment = treatment,
      covariates = covariates,
      weight = weight
    ))
  }

  if (!is.data.frame(data)) {
    data <- as.data.frame(data, check.names = FALSE, stringsAsFactors = FALSE)
  }

  cols <- names(data)
  lower_cols <- tolower(cols)

  if (is.null(outcome)) {
    for (cand in c("y", "outcome", "target", "hcost", "log_std_pay_per_stay")) {
      hit <- match(cand, lower_cols)
      if (!is.na(hit)) {
        outcome <- cols[hit]
        break
      }
    }
  }
  if (is.null(treatment)) {
    for (cand in c("d", "treatment", "treat", "t", "w", "a", "high_dual", "high_pov")) {
      hit <- match(cand, lower_cols)
      if (!is.na(hit)) {
        treatment <- cols[hit]
        break
      }
    }
  }
  if (is.null(outcome) || !(outcome %in% cols)) {
    stop("Outcome column not found; pass `outcome = \"<col>\"`.", call. = FALSE)
  }
  if (is.null(treatment) || !(treatment %in% cols)) {
    stop("Treatment column not found; pass `treatment = \"<col>\"`.", call. = FALSE)
  }

  if (is.null(covariates)) {
    skip <- c(outcome, treatment, if (!is.null(weight)) weight)
    keep <- !(cols %in% skip) & !(lower_cols %in% .ipw_reserved_cols)
    covariates <- cols[keep]
    if (length(covariates) == 0L) {
      covariates <- setdiff(cols, skip)
    }
  }
  missing_covs <- setdiff(covariates, cols)
  if (length(missing_covs) > 0L) {
    stop(sprintf("Covariate column(s) not found: %s", paste(missing_covs, collapse = ", ")), call. = FALSE)
  }
  if (length(covariates) == 0L) {
    stop("At least one covariate column is required.", call. = FALSE)
  }

  selected <- c(outcome, treatment, covariates)
  if (!is.null(weight)) {
    if (!(weight %in% cols)) {
      stop(sprintf("Weight column not found: %s", weight), call. = FALSE)
    }
    selected <- c(selected, weight)
  }

  to_dbl <- function(col) {
    if (is.factor(col)) as.double(as.character(col)) else as.double(col)
  }

  sub_df <- as.data.frame(data[, selected, drop = FALSE], check.names = FALSE)
  sub_df[[outcome]] <- to_dbl(sub_df[[outcome]])
  if (is.logical(sub_df[[treatment]])) {
    sub_df[[treatment]] <- as.integer(sub_df[[treatment]])
  } else {
    sub_df[[treatment]] <- to_dbl(sub_df[[treatment]])
  }
  for (cn in covariates) {
    sub_df[[cn]] <- to_dbl(sub_df[[cn]])
  }
  if (!is.null(weight)) {
    sub_df[[weight]] <- to_dbl(sub_df[[weight]])
  }

  csv_path <- tempfile(pattern = "ipw_r_in_", fileext = ".csv")
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(
      sub_df,
      file = csv_path,
      sep = ",",
      na = "",
      row.names = FALSE,
      col.names = TRUE,
      showProgress = FALSE
    )
  } else {
    utils::write.csv(sub_df, file = csv_path, row.names = FALSE, na = "")
  }

  list(
    csv_path = csv_path,
    is_temp = TRUE,
    outcome = outcome,
    treatment = treatment,
    covariates = covariates,
    weight = weight
  )
}

.ipw_run_cli <- function(
  subcommand,
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  drop_missing = FALSE,
  threads = NULL,
  extra_args = character(0L),
  expect_text = FALSE,
  binary = NULL
) {
  bin <- ipw_find_binary(binary)
  spec <- .ipw_prepare_csv(data, outcome, treatment, covariates, weight)
  json_path <- tempfile(pattern = "ipw_r_out_", fileext = ".json")

  on.exit({
    if (isTRUE(spec$is_temp) && file.exists(spec$csv_path)) {
      unlink(spec$csv_path, force = TRUE)
    }
    if (file.exists(json_path)) {
      unlink(json_path, force = TRUE)
    }
  }, add = TRUE)

  cli_args <- c(subcommand, "--input", shQuote(spec$csv_path))
  if (!is.null(spec$outcome)) {
    cli_args <- c(cli_args, "--outcome", shQuote(spec$outcome))
  }
  if (!is.null(spec$treatment)) {
    cli_args <- c(cli_args, "--treatment", shQuote(spec$treatment))
  }
  if (!is.null(spec$covariates)) {
    cli_args <- c(cli_args, "--covariates", shQuote(paste(spec$covariates, collapse = ",")))
  }
  if (!is.null(spec$weight)) {
    cli_args <- c(cli_args, "--weight", shQuote(spec$weight))
  }
  if (isTRUE(drop_missing)) {
    cli_args <- c(cli_args, "--drop-missing")
  }
  if (!is.null(threads)) {
    cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))
  }
  if (length(extra_args) > 0L) {
    cli_args <- c(cli_args, extra_args)
  }
  if (!isTRUE(expect_text)) {
    cli_args <- c(cli_args, "--output", shQuote(json_path), "--quiet")
  }

  bin_cmd <- if (identical(.Platform$OS.type, "windows")) bin else shQuote(bin)
  out <- suppressWarnings(system2(bin_cmd, args = cli_args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    stop(sprintf("ipw CLI failed (exit %d): %s", status, paste(out, collapse = "\n")), call. = FALSE)
  }
  if (isTRUE(expect_text)) {
    return(paste(out, collapse = "\n"))
  }
  if (!file.exists(json_path)) {
    stop("ipw CLI succeeded but did not write expected JSON output.", call. = FALSE)
  }
  .ipw_read_json(json_path)
}

# ---------------------------------------------------------------------------
# Tidy R structure builders
# ---------------------------------------------------------------------------

.ipw_num <- function(x) {
  if (is.null(x)) NA_real_ else as.double(x)
}

.ipw_tidy_ps <- function(raw) {
  coef_df <- data.frame(
    term = as.character(raw$parameter_names),
    coef = as.double(raw$coefficients),
    se_mle = as.double(raw$se_mle),
    se_hc0 = as.double(raw$se_hc0),
    z_stat = as.double(raw$z_stats),
    p_value = as.double(raw$p_values),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      coefficients = coef_df,
      coef = stats::setNames(as.double(raw$coefficients), as.character(raw$parameter_names)),
      n_obs = if (is.null(raw$n_obs)) NA_integer_ else as.integer(raw$n_obs),
      n_treated = if (is.null(raw$n_treated)) NA_integer_ else as.integer(raw$n_treated),
      n_control = if (is.null(raw$n_control)) NA_integer_ else as.integer(raw$n_control),
      log_likelihood = .ipw_num(raw$log_likelihood),
      null_log_likelihood = .ipw_num(raw$null_log_likelihood),
      deviance = .ipw_num(raw$deviance),
      mcfadden_r2 = .ipw_num(raw$mcfadden_r2),
      aic = .ipw_num(raw$aic),
      bic = .ipw_num(raw$bic),
      brier_score = .ipw_num(raw$brier_score),
      roc_auc = .ipw_num(raw$roc_auc),
      iterations = as.integer(raw$iterations),
      grad_inf_norm = .ipw_num(raw$grad_inf_norm),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_ps", "list")
  )
}

.ipw_tidy_balance <- function(raw, method = NULL, estimand = NULL) {
  covs <- raw$covariates
  if (is.data.frame(covs)) {
    cov_df <- as.data.frame(covs, stringsAsFactors = FALSE)
  } else if (is.list(covs) && length(covs) > 0L) {
    pull_chr <- function(k) vapply(covs, function(r) as.character(r[[k]]), character(1L))
    pull_num <- function(k) vapply(covs, function(r) as.double(r[[k]]), double(1L))
    cov_df <- data.frame(
      name = pull_chr("name"),
      mean_treated_pre = pull_num("mean_treated_pre"),
      mean_control_pre = pull_num("mean_control_pre"),
      mean_treated_post = pull_num("mean_treated_post"),
      mean_control_post = pull_num("mean_control_post"),
      smd_pre = pull_num("smd_pre"),
      smd_post = pull_num("smd_post"),
      abs_smd_pre = pull_num("abs_smd_pre"),
      abs_smd_post = pull_num("abs_smd_post"),
      variance_ratio_pre = pull_num("variance_ratio_pre"),
      variance_ratio_post = pull_num("variance_ratio_post"),
      ks_pre = pull_num("ks_pre"),
      ks_post = pull_num("ks_post"),
      stringsAsFactors = FALSE
    )
  } else {
    cov_df <- data.frame()
  }

  structure(
    list(
      method = as.character(if (!is.null(raw$method)) raw$method else if (!is.null(method)) method else ""),
      estimand = as.character(if (!is.null(raw$estimand)) raw$estimand else if (!is.null(estimand)) estimand else ""),
      covariates = cov_df,
      max_abs_smd_pre = .ipw_num(raw$max_abs_smd_pre),
      max_abs_smd_post = .ipw_num(raw$max_abs_smd_post),
      mean_abs_smd_pre = .ipw_num(raw$mean_abs_smd_pre),
      mean_abs_smd_post = .ipw_num(raw$mean_abs_smd_post),
      share_below_0_10_pre = .ipw_num(raw$share_below_0_10_pre),
      share_below_0_10_post = .ipw_num(raw$share_below_0_10_post),
      ess_treated = .ipw_num(raw$ess_treated),
      ess_control = .ipw_num(raw$ess_control),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_balance", "list")
  )
}

# ---------------------------------------------------------------------------
# Public R Wrapper Functions
# ---------------------------------------------------------------------------

.ipw_fmt_dbl <- function(x) {
  sprintf("%.17g", as.double(x))
}

ipw_ps <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  ridge = 0.0,
  alpha = 0.05,
  no_intercept = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c("--ridge", .ipw_fmt_dbl(ridge), "--alpha", .ipw_fmt_dbl(alpha))
  if (isTRUE(no_intercept)) extra <- c(extra, "--no-intercept")
  raw <- .ipw_run_cli(
    "ps", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )
  .ipw_tidy_ps(raw)
}

ipw_ipw <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  estimand = "ate",
  norm = "hajek",
  trim = "none",
  ridge = 0.0,
  alpha = 0.05,
  no_intercept = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c(
    "--estimand", as.character(estimand),
    "--norm", as.character(norm),
    "--trim", as.character(trim),
    "--ridge", .ipw_fmt_dbl(ridge),
    "--alpha", .ipw_fmt_dbl(alpha)
  )
  if (isTRUE(no_intercept)) extra <- c(extra, "--no-intercept")
  raw <- .ipw_run_cli(
    "ipw", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )
  summary_df <- data.frame(
    estimator = paste0("ipw_", raw$normalization),
    estimand = as.character(raw$estimand),
    estimate = .ipw_num(raw$estimate),
    std_error = .ipw_num(raw$se_m_est),
    se_fixed = .ipw_num(raw$se_fixed_weights),
    z_stat = .ipw_num(raw$inference_m_est$z_stat),
    p_value = .ipw_num(raw$p_value),
    ci_lower = .ipw_num(raw$ci_lower),
    ci_upper = .ipw_num(raw$ci_upper),
    mu1 = .ipw_num(raw$mu1),
    mu0 = .ipw_num(raw$mu0),
    ess_treated = .ipw_num(raw$ess_treated),
    ess_control = .ipw_num(raw$ess_control),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      summary = summary_df,
      estimand = as.character(raw$estimand),
      normalization = as.character(raw$normalization),
      estimate = .ipw_num(raw$estimate),
      se_m_est = .ipw_num(raw$se_m_est),
      se_fixed_weights = .ipw_num(raw$se_fixed_weights),
      z_stat = .ipw_num(raw$inference_m_est$z_stat),
      p_value = .ipw_num(raw$p_value),
      ci_lower = .ipw_num(raw$ci_lower),
      ci_upper = .ipw_num(raw$ci_upper),
      mu1 = .ipw_num(raw$mu1),
      mu0 = .ipw_num(raw$mu0),
      ess_treated = .ipw_num(raw$ess_treated),
      ess_control = .ipw_num(raw$ess_control),
      n_trimmed = as.integer(raw$n_trimmed),
      ps_roc_auc = .ipw_num(raw$ps_roc_auc),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_result", "list")
  )
}

ipw_aipw <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  estimand = "ate",
  outcome_model = "ols",
  cross_fit = NULL,
  normalize_weights = FALSE,
  dof_correction = FALSE,
  trim = "none",
  ridge = 0.0,
  alpha = 0.05,
  no_intercept = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c(
    "--estimand", as.character(estimand),
    "--outcome-model", as.character(outcome_model),
    "--trim", as.character(trim),
    "--ridge", .ipw_fmt_dbl(ridge),
    "--alpha", .ipw_fmt_dbl(alpha)
  )
  if (!is.null(cross_fit)) extra <- c(extra, "--cross-fit", as.character(as.integer(cross_fit)))
  if (isTRUE(normalize_weights)) extra <- c(extra, "--normalize-weights")
  if (isTRUE(dof_correction)) extra <- c(extra, "--dof-correction")
  if (isTRUE(no_intercept)) extra <- c(extra, "--no-intercept")
  raw <- .ipw_run_cli(
    "aipw", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )
  summary_df <- data.frame(
    estimator = "aipw",
    estimand = as.character(raw$estimand),
    estimate = .ipw_num(raw$estimate),
    std_error = .ipw_num(raw$se_eif),
    se_m_est = .ipw_num(raw$se_m_est),
    z_stat = .ipw_num(raw$inference_eif$z_stat),
    p_value = .ipw_num(raw$p_value),
    ci_lower = .ipw_num(raw$ci_lower),
    ci_upper = .ipw_num(raw$ci_upper),
    mu1 = .ipw_num(raw$mu1),
    mu0 = .ipw_num(raw$mu0),
    ess_treated = .ipw_num(raw$ess_treated),
    ess_control = .ipw_num(raw$ess_control),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      summary = summary_df,
      estimand = as.character(raw$estimand),
      estimate = .ipw_num(raw$estimate),
      se_eif = .ipw_num(raw$se_eif),
      se_m_est = .ipw_num(raw$se_m_est),
      z_stat = .ipw_num(raw$inference_eif$z_stat),
      p_value = .ipw_num(raw$p_value),
      ci_lower = .ipw_num(raw$ci_lower),
      ci_upper = .ipw_num(raw$ci_upper),
      mu1 = .ipw_num(raw$mu1),
      mu0 = .ipw_num(raw$mu0),
      gamma_treated = if (is.null(raw$gamma_treated)) NULL else as.double(raw$gamma_treated),
      gamma_control = if (is.null(raw$gamma_control)) NULL else as.double(raw$gamma_control),
      cross_fitted = isTRUE(raw$cross_fitted),
      ess_treated = .ipw_num(raw$ess_treated),
      ess_control = .ipw_num(raw$ess_control),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_result", "list")
  )
}

ipw_ebal <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  estimand = "att",
  moments = 1L,
  tol = 1e-12,
  max_iter = 200L,
  alpha = 0.05,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c(
    "--estimand", as.character(estimand),
    "--moments", as.character(as.integer(moments)),
    "--tol", .ipw_fmt_dbl(tol),
    "--max-iter", as.character(as.integer(max_iter)),
    "--alpha", .ipw_fmt_dbl(alpha)
  )
  raw <- .ipw_run_cli(
    "ebal", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )
  summary_df <- data.frame(
    estimator = "ebal",
    estimand = as.character(raw$estimand),
    estimate = .ipw_num(raw$estimate),
    std_error = .ipw_num(raw$se_m_est),
    se_fixed = .ipw_num(raw$se_fixed_weights),
    z_stat = .ipw_num(raw$inference_m_est$z_stat),
    p_value = .ipw_num(raw$p_value),
    ci_lower = .ipw_num(raw$ci_lower),
    ci_upper = .ipw_num(raw$ci_upper),
    mu1 = .ipw_num(raw$mu1),
    mu0 = .ipw_num(raw$mu0),
    ess_treated = .ipw_num(raw$ess_treated),
    ess_control = .ipw_num(raw$ess_control),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      summary = summary_df,
      estimand = as.character(raw$estimand),
      estimate = .ipw_num(raw$estimate),
      se_m_est = .ipw_num(raw$se_m_est),
      se_fixed_weights = .ipw_num(raw$se_fixed_weights),
      z_stat = .ipw_num(raw$inference_m_est$z_stat),
      p_value = .ipw_num(raw$p_value),
      ci_lower = .ipw_num(raw$ci_lower),
      ci_upper = .ipw_num(raw$ci_upper),
      mu1 = .ipw_num(raw$mu1),
      mu0 = .ipw_num(raw$mu0),
      ess_treated = .ipw_num(raw$ess_treated),
      ess_control = .ipw_num(raw$ess_control),
      control_dual = raw$control_dual,
      treated_dual = raw$treated_dual,
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_result", "list")
  )
}

ipw_match <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  estimand = "att",
  metric = "mahalanobis",
  matches = 1L,
  variance_matches = 2L,
  bias_adjust = "unweighted",
  caliper = NULL,
  ridge = 0.0,
  alpha = 0.05,
  no_intercept = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c(
    "--estimand", as.character(estimand),
    "--metric", as.character(metric),
    "--matches", as.character(as.integer(matches)),
    "--variance-matches", as.character(as.integer(variance_matches)),
    "--bias-adjust", as.character(bias_adjust),
    "--ridge", .ipw_fmt_dbl(ridge),
    "--alpha", .ipw_fmt_dbl(alpha)
  )
  if (!is.null(caliper)) extra <- c(extra, "--caliper", .ipw_fmt_dbl(caliper))
  if (isTRUE(no_intercept)) extra <- c(extra, "--no-intercept")
  raw <- .ipw_run_cli(
    "match", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )
  inf_pop <- raw$inference_population
  summary_df <- data.frame(
    estimator = paste0("match_", metric),
    estimand = as.character(raw$estimand),
    estimate = .ipw_num(raw$estimate),
    std_error = .ipw_num(raw$se_ai_population),
    se_sample = .ipw_num(raw$se_ai_sample),
    se_ps_2016 = .ipw_num(raw$se_ai_2016_ps),
    z_stat = .ipw_num(inf_pop$z_stat),
    p_value = .ipw_num(inf_pop$p_value),
    ci_lower = .ipw_num(inf_pop$ci_lower),
    ci_upper = .ipw_num(inf_pop$ci_upper),
    n_matched_treated = as.integer(raw$n_matched_treated),
    n_matched_control = as.integer(raw$n_matched_control),
    dropped_units = as.integer(raw$dropped_units),
    stringsAsFactors = FALSE
  )
  structure(
    list(
      summary = summary_df,
      estimand = as.character(raw$estimand),
      estimate = .ipw_num(raw$estimate),
      estimate_uncorrected = .ipw_num(raw$estimate_uncorrected),
      bias_correction = .ipw_num(raw$bias_correction),
      se_ai_population = .ipw_num(raw$se_ai_population),
      se_ai_sample = .ipw_num(raw$se_ai_sample),
      se_ai_2016_ps = .ipw_num(raw$se_ai_2016_ps),
      z_stat = .ipw_num(inf_pop$z_stat),
      p_value = .ipw_num(inf_pop$p_value),
      ci_lower = .ipw_num(inf_pop$ci_lower),
      ci_upper = .ipw_num(inf_pop$ci_upper),
      n_matched_treated = as.integer(raw$n_matched_treated),
      n_matched_control = as.integer(raw$n_matched_control),
      dropped_units = as.integer(raw$dropped_units),
      mean_match_distance = .ipw_num(raw$mean_match_distance),
      max_match_distance = .ipw_num(raw$max_match_distance),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_result", "list")
  )
}

ipw_balance <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  method = "ipw",
  estimand = "ate",
  trim = "none",
  love_plot = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL
) {
  extra <- c("--method", as.character(method), "--estimand", as.character(estimand))
  if (tolower(as.character(method)) == "ipw") {
    extra <- c(extra, "--trim", as.character(trim))
  }
  if (isTRUE(love_plot)) {
    extra <- c(extra, "--love-plot")
  }
  out <- .ipw_run_cli(
    "balance", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra,
    expect_text = isTRUE(love_plot), binary = binary
  )
  if (isTRUE(love_plot)) {
    return(out)
  }
  .ipw_tidy_balance(out, method = method, estimand = estimand)
}

ipw_estimate <- function(
  data,
  outcome = NULL,
  treatment = NULL,
  covariates = NULL,
  weight = NULL,
  method = c("suite", "ipw", "aipw", "ebal", "match", "ps", "balance"),
  ridge = 0.0,
  alpha = 0.05,
  no_intercept = FALSE,
  no_matching = FALSE,
  mahalanobis = FALSE,
  drop_missing = FALSE,
  threads = NULL,
  binary = NULL,
  ...
) {
  method <- match.arg(method)
  if (method == "ipw") {
    return(ipw_ipw(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, ridge = ridge, alpha = alpha, no_intercept = no_intercept,
      drop_missing = drop_missing, threads = threads, binary = binary, ...
    ))
  }
  if (method == "aipw") {
    return(ipw_aipw(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, ridge = ridge, alpha = alpha, no_intercept = no_intercept,
      drop_missing = drop_missing, threads = threads, binary = binary, ...
    ))
  }
  if (method == "ebal") {
    return(ipw_ebal(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, alpha = alpha, drop_missing = drop_missing,
      threads = threads, binary = binary, ...
    ))
  }
  if (method == "match") {
    return(ipw_match(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, ridge = ridge, alpha = alpha, no_intercept = no_intercept,
      drop_missing = drop_missing, threads = threads, binary = binary, ...
    ))
  }
  if (method == "ps") {
    return(ipw_ps(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, ridge = ridge, alpha = alpha, no_intercept = no_intercept,
      drop_missing = drop_missing, threads = threads, binary = binary
    ))
  }
  if (method == "balance") {
    return(ipw_balance(
      data, outcome = outcome, treatment = treatment, covariates = covariates,
      weight = weight, drop_missing = drop_missing, threads = threads, binary = binary, ...
    ))
  }

  extra <- c("--ridge", .ipw_fmt_dbl(ridge), "--alpha", .ipw_fmt_dbl(alpha))
  if (isTRUE(no_intercept)) extra <- c(extra, "--no-intercept")
  if (isTRUE(no_matching)) extra <- c(extra, "--no-matching")
  if (isTRUE(mahalanobis)) extra <- c(extra, "--mahalanobis")

  raw <- .ipw_run_cli(
    "estimate", data, outcome, treatment, covariates, weight,
    drop_missing = drop_missing, threads = threads, extra_args = extra, binary = binary
  )

  rows <- list()
  add_row <- function(label, estimand, est, se, ci_lo, ci_hi, pval) {
    rows[[length(rows) + 1L]] <<- data.frame(
      estimator = label,
      estimand = as.character(estimand),
      estimate = .ipw_num(est),
      std_error = .ipw_num(se),
      ci_lower = .ipw_num(ci_lo),
      ci_upper = .ipw_num(ci_hi),
      p_value = .ipw_num(pval),
      stringsAsFactors = FALSE
    )
  }

  for (nm in names(raw$ipw)) {
    item <- raw$ipw[[nm]]
    add_row(paste0("ipw.", nm), item$estimand, item$estimate, item$se_m_est, item$ci_lower, item$ci_upper, item$p_value)
  }
  for (nm in names(raw$aipw)) {
    item <- raw$aipw[[nm]]
    add_row(paste0("aipw.", nm), item$estimand, item$estimate, item$se_eif, item$ci_lower, item$ci_upper, item$p_value)
  }
  for (nm in names(raw$entropy_balancing)) {
    item <- raw$entropy_balancing[[nm]]
    add_row(paste0("ebal.", nm), item$estimand, item$estimate, item$se_m_est, item$ci_lower, item$ci_upper, item$p_value)
  }
  for (nm in names(raw$matching)) {
    item <- raw$matching[[nm]]
    inf <- item$inference_population
    add_row(paste0("match.", nm), item$estimand, item$estimate, item$se_ai_population, inf$ci_lower, inf$ci_upper, inf$p_value)
  }

  estimates_df <- if (length(rows) > 0L) do.call(rbind, rows) else data.frame()
  rownames(estimates_df) <- NULL

  ps_raw <- raw$propensity_mle
  ps_raw$n_obs <- raw$n_obs
  ps_raw$n_treated <- raw$n_treated
  ps_raw$n_control <- raw$n_control

  bal_list <- lapply(names(raw$balance), function(nm) .ipw_tidy_balance(raw$balance[[nm]], method = nm))
  names(bal_list) <- names(raw$balance)

  structure(
    list(
      estimates = estimates_df,
      propensity = .ipw_tidy_ps(ps_raw),
      balance = bal_list,
      timings_ms = unlist(raw$timings_ms, use.names = TRUE),
      n_obs = as.integer(raw$n_obs),
      n_treated = as.integer(raw$n_treated),
      n_control = as.integer(raw$n_control),
      n_features = as.integer(raw$n_features),
      feature_names = as.character(raw$feature_names),
      version = as.character(raw$version),
      threads = as.integer(raw$threads),
      elapsed_ms = .ipw_num(raw$elapsed_ms),
      raw = raw
    ),
    class = c("ipw_suite", "list")
  )
}

# ---------------------------------------------------------------------------
# S3 print methods
# ---------------------------------------------------------------------------

print.ipw_result <- function(x, ...) {
  alpha <- 0.05
  for (inf_key in c("inference_m_est", "inference_eif", "inference_population")) {
    if (!is.null(x$raw[[inf_key]]$alpha)) {
      alpha <- as.double(x$raw[[inf_key]]$alpha)
      break
    }
  }
  ci_pct <- round((1.0 - alpha) * 100.0, 2L)
  cat(sprintf(
    "ipw-rs (%s, %s): estimate = %.6f (SE = %.6f, %g%% CI [%.6f, %.6f], p = %.4g)\n",
    x$summary$estimator[1L],
    toupper(x$estimand),
    x$estimate,
    x$summary$std_error[1L],
    ci_pct,
    x$ci_lower,
    x$ci_upper,
    x$p_value
  ))
  invisible(x)
}

print.ipw_ps <- function(x, ...) {
  cat(sprintf(
    "ipw-rs Propensity Score MLE (N = %s, ROC AUC = %.4f, McFadden R2 = %.4f, logL = %.2f)\n",
    as.character(x$n_obs), x$roc_auc, x$mcfadden_r2, x$log_likelihood
  ))
  print(x$coefficients, row.names = FALSE)
  invisible(x)
}

print.ipw_balance <- function(x, ...) {
  cat(sprintf(
    "ipw-rs Balance (%s %s): Max |SMD| pre = %.4f -> post = %.4e (ESS T = %.1f, C = %.1f)\n",
    x$method, toupper(x$estimand), x$max_abs_smd_pre, x$max_abs_smd_post, x$ess_treated, x$ess_control
  ))
  if (nrow(x$covariates) > 0L) {
    print(x$covariates[, c("name", "smd_pre", "smd_post", "variance_ratio_post", "ks_post")], row.names = FALSE)
  }
  invisible(x)
}

print.ipw_suite <- function(x, ...) {
  cat(sprintf(
    "ipw-rs v%s Causal Suite (N = %d, T = %d, C = %d, p = %d, elapsed = %.2f ms)\n",
    x$version, x$n_obs, x$n_treated, x$n_control, x$n_features, x$elapsed_ms
  ))
  cat(sprintf("Propensity ROC AUC = %.4f | logL = %.2f\n\n", x$propensity$roc_auc, x$propensity$log_likelihood))
  print(x$estimates, row.names = FALSE)
  invisible(x)
}
