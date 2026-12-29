*! version 0.1.0  29dec2026
*! ipw — Zero-dependency Stata wrapper for the pure-Rust `ipw` CLI binary (`ipw-rs`)
*!
*! Exports the estimation sample to a temporary RFC-4180 CSV, invokes the compiled
*! Rust `ipw` binary (crates/ipw-cli) via `shell`, parses its JSON output in Mata,
*! and posts estimation results to `e()` (including `e(b)`, `e(V)`, `e(sample)`)
*! as well as summary scalars to `r()`.
*!
*! Syntax:
*!   ipw depvar treatvar indepvars [if] [in] [,
*!       method(ipw|aipw|ebal|match|ps|balance|estimate)
*!       estimand(ate|att|atc|ato)
*!       norm(hajek|ht) trim(none|crump|clip:a,b|drop:a,b)
*!       outcomemodel(ols|logit) crossfit(#) normalizeweights dofcorrection
*!       moments(1|2|3) tol(#) maxiter(#)
*!       metric(mahalanobis|ivariance|euclidean|ps|ps-logit)
*!       matches(#) varmatches(#) biasadjust(none|unweighted|weighted) caliper(#)
*!       balmethod(ipw|ebal|match) loveplot
*!       weight(varname) ridge(#) noconstant level(#) threads(#)
*!       nomatching mahalanobis bin(path) quietly ]

program define ipw, eclass
    version 15.0

    syntax varlist(min=3 numeric) [if] [in] [, ///
        METHOD(string)          ///
        ESTIMAND(string)        ///
        NORM(string)            ///
        TRIM(string)            ///
        OUTCOMEMODEL(string)    ///
        CROSSFIT(integer 0)     ///
        NORMALIZEweights        ///
        DOFcorrection           ///
        MOMENTS(integer 1)      ///
        TOL(real 1e-12)         ///
        MAXITER(integer 200)    ///
        METRIC(string)          ///
        MATCHES(integer 1)      ///
        VARMATCHES(integer 2)   ///
        BIASadjust(string)      ///
        CALIPER(string)         ///
        BALMethod(string)       ///
        LOVEplot                ///
        WEIGHT(varname numeric) ///
        RIDGE(real 0)           ///
        NOConstant              ///
        LEVEL(cilevel)          ///
        THREADS(integer 0)      ///
        NOMatching              ///
        MAHALanobis             ///
        BIN(string)             ///
        QUIetly                 ///
    ]

    gettoken depvar rest : varlist
    gettoken treatvar indepvars : rest
    local indepvars = strtrim("`indepvars'")

    * --- Parse method & estimand defaults ---
    if `"`method'"' == "" {
        local method "ipw"
    }
    local method = lower(strtrim(`"`method'"'))
    if !inlist("`method'", "ipw", "aipw", "ebal", "match", "ps", "balance", "estimate") {
        display as error `"invalid method(`method'): expected ipw, aipw, ebal, match, ps, balance, or estimate"'
        exit 198
    }

    if `"`estimand'"' == "" {
        if inlist("`method'", "ebal", "match") {
            local estimand "att"
        }
        else {
            local estimand "ate"
        }
    }
    local estimand = lower(strtrim(`"`estimand'"'))
    if !inlist("`estimand'", "ate", "att", "atc", "ato") {
        display as error `"invalid estimand(`estimand'): expected ate, att, atc, or ato"'
        exit 198
    }

    if `"`norm'"' == "" local norm "hajek"
    if `"`trim'"' == "" local trim "none"
    if `"`outcomemodel'"' == "" local outcomemodel "ols"
    if `"`metric'"' == "" local metric "mahalanobis"
    if `"`biasadjust'"' == "" local biasadjust "unweighted"
    if `"`balmethod'"' == "" local balmethod "ipw"

    if `"`caliper'"' != "" {
        capture confirm number `caliper'
        if _rc {
            display as error `"invalid caliper(`caliper'): expected a positive real number"'
            exit 198
        }
    }

    local alpha : display %12.8f (100 - `level') / 100
    local alpha = strtrim("`alpha'")

    * --- Mark estimation sample and validate binary treatment ---
    marksample touse
    if "`weight'" != "" {
        markout `touse' `weight'
    }

    quietly count if `touse'
    local N_obs = r(N)
    if `N_obs' == 0 {
        error 2000
    }
    quietly count if `touse' & !inlist(`treatvar', 0, 1)
    if r(N) > 0 {
        display as error "treatment variable `treatvar' must take binary values {0, 1}"
        exit 198
    }
    quietly count if `touse' & `treatvar' == 1
    local N_treated = r(N)
    quietly count if `touse' & `treatvar' == 0
    local N_control = r(N)
    if `N_treated' == 0 | `N_control' == 0 {
        display as error "both treated (1) and control (0) observations are required"
        exit 2000
    }

    * --- Locate compiled Rust binary (`ipw` / `ipw-cli`) ---
    local ado_path ""
    capture findfile ipw.ado
    if _rc == 0 {
        local ado_path `"`r(fn)'"'
    }
    local env_ipw_bin     : environment IPW_BIN
    local env_ipw_cli_bin : environment IPW_CLI_BIN
    local env_cargo_dir   : environment CARGO_TARGET_DIR
    local env_path        : environment PATH
    mata: _ipw_find_bin(`"`bin'"', `"`ado_path'"', `"`env_ipw_bin'"', `"`env_ipw_cli_bin'"', `"`env_cargo_dir'"', `"`env_path'"')
    if `"`ipw_bin_path'"' == "" {
        display as error "could not locate compiled Rust `ipw` binary."
        display as error "Build with `cargo build --release`, set IPW_BIN, or pass bin(/path/to/ipw)."
        exit 601
    }

    * --- Export estimation sample to temporary CSV at full IEEE-754 double precision ---
    tempfile tmp_csv tmp_json tmp_err tmp_rc tmp_plot
    local export_vars "`depvar' `treatvar' `indepvars'"
    if "`weight'" != "" {
        local export_vars "`export_vars' `weight'"
    }

    preserve
        quietly keep if `touse'
        quietly keep `export_vars'
        foreach v of local export_vars {
            if "`v'" == "`treatvar'" {
                quietly format `v' %12.0g
            }
            else {
                quietly format `v' %24.17g
            }
        }
        quietly export delimited using "`tmp_csv'", replace nolabel
    restore

    * --- Assemble CLI arguments ---
    local cov_csv ""
    foreach v of local indepvars {
        if "`cov_csv'" == "" local cov_csv "`v'"
        else local cov_csv "`cov_csv',`v'"
    }

    local base_cmd `""`ipw_bin_path'" `method' --input "`tmp_csv'" --outcome "`depvar'" --treatment "`treatvar'" --covariates "`cov_csv'""'
    if "`weight'" != "" {
        local base_cmd `"`base_cmd' --weight "`weight'""'
    }
    if `threads' > 0 {
        local base_cmd `"`base_cmd' --threads `threads'"'
    }

    if "`method'" == "ps" {
        local base_cmd `"`base_cmd' --ridge `ridge' --alpha `alpha'"'
        if "`noconstant'" != "" local base_cmd `"`base_cmd' --no-intercept"'
    }
    else if "`method'" == "ipw" {
        local base_cmd `"`base_cmd' --estimand `estimand' --norm `norm' --trim `trim' --ridge `ridge' --alpha `alpha'"'
        if "`noconstant'" != "" local base_cmd `"`base_cmd' --no-intercept"'
    }
    else if "`method'" == "aipw" {
        local base_cmd `"`base_cmd' --estimand `estimand' --outcome-model `outcomemodel' --trim `trim' --ridge `ridge' --alpha `alpha'"'
        if `crossfit' > 0 local base_cmd `"`base_cmd' --cross-fit `crossfit'"'
        if "`normalizeweights'" != "" local base_cmd `"`base_cmd' --normalize-weights"'
        if "`dofcorrection'" != "" local base_cmd `"`base_cmd' --dof-correction"'
        if "`noconstant'" != "" local base_cmd `"`base_cmd' --no-intercept"'
    }
    else if "`method'" == "ebal" {
        local base_cmd `"`base_cmd' --estimand `estimand' --moments `moments' --tol `tol' --max-iter `maxiter' --alpha `alpha'"'
    }
    else if "`method'" == "match" {
        local base_cmd `"`base_cmd' --estimand `estimand' --metric `metric' --matches `matches' --variance-matches `varmatches' --bias-adjust `biasadjust' --ridge `ridge' --alpha `alpha'"'
        if `"`caliper'"' != "" local base_cmd `"`base_cmd' --caliper `caliper'"'
        if "`noconstant'" != "" local base_cmd `"`base_cmd' --no-intercept"'
    }
    else if "`method'" == "balance" {
        local base_cmd `"`base_cmd' --method `balmethod' --estimand `estimand'"'
        if lower("`balmethod'") == "ipw" {
            local base_cmd `"`base_cmd' --trim `trim'"'
        }
    }
    else if "`method'" == "estimate" {
        local base_cmd `"`base_cmd' --ridge `ridge' --alpha `alpha'"'
        if "`noconstant'" != "" local base_cmd `"`base_cmd' --no-intercept"'
        if "`nomatching'" != "" local base_cmd `"`base_cmd' --no-matching"'
        if "`mahalanobis'" != "" local base_cmd `"`base_cmd' --mahalanobis"'
    }

    * --- Execute compiled Rust binary via `shell` ---
    if `"`c(os)'"' != "Windows" {
        quietly shell `base_cmd' --output "`tmp_json'" --quiet 2>"`tmp_err'" ; echo $? > "`tmp_rc'"
    }
    else {
        quietly shell `base_cmd' --output "`tmp_json'" --quiet 2>"`tmp_err'"
    }

    mata: _ipw_check_status(`"`tmp_rc'"', `"`tmp_json'"', `"`tmp_err'"', `"`c(os)'"')
    if "`ipw_cli_ok'" != "1" {
        display as error "ipw CLI execution failed:"
        if `"`ipw_cli_err'"' != "" {
            display as error `"`ipw_cli_err'"'
        }
        exit 198
    }

    * --- Parse JSON in Mata and post into e() ---
    tempname b V balmat se_mle_m se_hc0_m

    if inlist("`method'", "ipw", "aipw", "ebal", "match") {
        mata: _ipw_parse_effect(`"`tmp_json'"', "`method'", "`estimand'", "`b'", "`V'")
        ereturn post `b' `V', esample(`touse') obs(`N_obs')

        ereturn scalar N_treated   = `N_treated'
        ereturn scalar N_control   = `N_control'
        ereturn scalar estimate    = `ipw_est'
        ereturn scalar tau         = `ipw_est'
        ereturn scalar se          = `ipw_se'
        ereturn scalar z           = `ipw_z'
        ereturn scalar p           = `ipw_p'
        ereturn scalar ci_l        = `ipw_cil'
        ereturn scalar ci_u        = `ipw_ciu'
        ereturn scalar alpha       = `alpha'
        ereturn scalar level       = `level'
        ereturn scalar elapsed_ms  = `ipw_ms'

        if "`method'" == "ipw" {
            ereturn scalar mu1         = `ipw_mu1'
            ereturn scalar mu0         = `ipw_mu0'
            ereturn scalar se_m_est    = `ipw_se'
            ereturn scalar se_fixed    = `ipw_se_alt'
            ereturn scalar ess_treated = `ipw_ess_t'
            ereturn scalar ess_control = `ipw_ess_c'
            ereturn scalar n_trimmed   = `ipw_extra1'
            ereturn scalar ps_roc_auc  = `ipw_extra2'
        }
        else if "`method'" == "aipw" {
            ereturn scalar mu1          = `ipw_mu1'
            ereturn scalar mu0          = `ipw_mu0'
            ereturn scalar se_eif       = `ipw_se'
            if !missing(`ipw_se_alt') ereturn scalar se_m_est = `ipw_se_alt'
            ereturn scalar ess_treated  = `ipw_ess_t'
            ereturn scalar ess_control  = `ipw_ess_c'
            ereturn scalar cross_fitted = `ipw_extra1'
        }
        else if "`method'" == "ebal" {
            ereturn scalar mu1         = `ipw_mu1'
            ereturn scalar mu0         = `ipw_mu0'
            ereturn scalar se_m_est    = `ipw_se'
            ereturn scalar se_fixed    = `ipw_se_alt'
            ereturn scalar ess_treated = `ipw_ess_t'
            ereturn scalar ess_control = `ipw_ess_c'
            if !missing(`ipw_extra1') ereturn scalar kl_divergence     = `ipw_extra1'
            if !missing(`ipw_extra2') ereturn scalar max_std_imbalance = `ipw_extra2'
            if !missing(`ipw_extra3') ereturn scalar iterations        = `ipw_extra3'
        }
        else if "`method'" == "match" {
            ereturn scalar estimate_uncorr   = `ipw_mu1'
            ereturn scalar bias_correction   = `ipw_mu0'
            ereturn scalar se_ai_pop         = `ipw_se'
            ereturn scalar se_ai_sample      = `ipw_se_alt'
            if !missing(`ipw_extra1') ereturn scalar se_ai_2016_ps = `ipw_extra1'
            ereturn scalar n_matched_treated = `ipw_ess_t'
            ereturn scalar n_matched_control = `ipw_ess_c'
            ereturn scalar dropped_units     = `ipw_extra2'
            ereturn scalar mean_match_dist   = `ipw_extra3'
            ereturn scalar max_match_dist    = `ipw_extra4'
        }

        ereturn local cmd        "ipw"
        ereturn local method     "`method'"
        ereturn local estimand   "`estimand'"
        ereturn local depvar     "`depvar'"
        ereturn local treatvar   "`treatvar'"
        ereturn local covariates "`indepvars'"
        ereturn local bin        `"`ipw_bin_path'"'

        if "`quietly'" == "" {
            display as text ""
            display as text "ipw-rs (`method', " upper("`estimand'") ")  [pure-Rust engine]" ///
                _col(50) "Number of obs = " as result %10.0fc `N_obs'
            display as text _col(50) "Treated       = " as result %10.0fc `N_treated'
            display as text _col(50) "Control       = " as result %10.0fc `N_control'
            display as text _col(50) "Elapsed (ms)  = " as result %10.2f `ipw_ms'
            ereturn display, level(`level')
        }

        _ipw_publish_r_effect, n(`N_obs') nt(`N_treated') nc(`N_control') ///
            est(`ipw_est') se(`ipw_se') z(`ipw_z') p(`ipw_p') ///
            cil(`ipw_cil') ciu(`ipw_ciu') ms(`ipw_ms') ///
            method("`method'") estimand("`estimand'")
    }
    else if "`method'" == "ps" {
        mata: _ipw_parse_ps(`"`tmp_json'"', "`b'", "`V'", "`se_mle_m'", "`se_hc0_m'")
        ereturn post `b' `V', esample(`touse') obs(`N_obs')

        ereturn matrix se_mle = `se_mle_m'
        ereturn matrix se_hc0 = `se_hc0_m'
        ereturn scalar N_treated     = `N_treated'
        ereturn scalar N_control     = `N_control'
        ereturn scalar ll            = `ipw_ll'
        ereturn scalar ll_0          = `ipw_ll0'
        ereturn scalar deviance      = `ipw_dev'
        ereturn scalar r2_p          = `ipw_r2'
        ereturn scalar aic           = `ipw_aic'
        ereturn scalar bic           = `ipw_bic'
        ereturn scalar brier_score   = `ipw_brier'
        ereturn scalar roc_auc       = `ipw_auc'
        ereturn scalar iterations    = `ipw_iters'
        ereturn scalar grad_inf_norm = `ipw_gnorm'
        ereturn scalar elapsed_ms    = `ipw_ms'

        ereturn local cmd        "ipw"
        ereturn local method     "ps"
        ereturn local depvar     "`treatvar'"
        ereturn local covariates "`indepvars'"
        ereturn local bin        `"`ipw_bin_path'"'

        if "`quietly'" == "" {
            display as text ""
            display as text "ipw-rs Propensity Score Logistic MLE  [pure-Rust engine]"
            display as text "  N = " as result `N_obs' ///
                as text "  (Treated = " as result `N_treated' ///
                as text ", Control = " as result `N_control' as text ")"
            display as text "  Log likelihood = " as result %10.4f `ipw_ll' ///
                as text "  |  McFadden R2 = " as result %7.4f `ipw_r2' ///
                as text "  |  ROC AUC = " as result %7.4f `ipw_auc'
            ereturn display, level(`level')
        }

        _ipw_publish_r_ps, n(`N_obs') nt(`N_treated') nc(`N_control') ///
            ll(`ipw_ll') r2(`ipw_r2') auc(`ipw_auc') aic(`ipw_aic') ///
            bic(`ipw_bic') brier(`ipw_brier') ms(`ipw_ms')
    }
    else if "`method'" == "balance" {
        mata: _ipw_parse_balance(`"`tmp_json'"', "`balmat'")
        ereturn post, esample(`touse') obs(`N_obs')
        ereturn matrix balance = `balmat'

        ereturn scalar N_treated             = `N_treated'
        ereturn scalar N_control             = `N_control'
        ereturn scalar max_abs_smd_pre       = `ipw_max_pre'
        ereturn scalar max_abs_smd_post      = `ipw_max_post'
        ereturn scalar mean_abs_smd_pre      = `ipw_mean_pre'
        ereturn scalar mean_abs_smd_post     = `ipw_mean_post'
        ereturn scalar share_below_0_10_pre  = `ipw_sh_pre'
        ereturn scalar share_below_0_10_post = `ipw_sh_post'
        ereturn scalar ess_treated           = `ipw_ess_t'
        ereturn scalar ess_control           = `ipw_ess_c'
        ereturn scalar elapsed_ms            = `ipw_ms'

        ereturn local cmd        "ipw"
        ereturn local method     "balance"
        ereturn local balmethod  "`balmethod'"
        ereturn local estimand   "`estimand'"
        ereturn local depvar     "`depvar'"
        ereturn local treatvar   "`treatvar'"
        ereturn local covariates "`indepvars'"
        ereturn local bin        `"`ipw_bin_path'"'

        if "`quietly'" == "" {
            display as text ""
            display as text "ipw-rs Covariate Balance (`balmethod', " upper("`estimand'") ")  [pure-Rust engine]"
            display as text "  Max  |SMD|: pre = " as result %8.4f `ipw_max_pre' ///
                as text "  ->  post = " as result %10.4e `ipw_max_post'
            display as text "  Mean |SMD|: pre = " as result %8.4f `ipw_mean_pre' ///
                as text "  ->  post = " as result %10.4e `ipw_mean_post'
            display as text "  ESS: Treated = " as result %9.1f `ipw_ess_t' ///
                as text ", Control = " as result %9.1f `ipw_ess_c'
            if "`loveplot'" != "" {
                quietly shell `base_cmd' --love-plot >"`tmp_plot'" 2>"`tmp_err'"
                display as text ""
                type "`tmp_plot'", asis
            }
            else {
                matrix list e(balance), format(%9.4f) noheader
            }
        }

        _ipw_publish_r_balance, n(`N_obs') nt(`N_treated') nc(`N_control') ///
            maxpre(`ipw_max_pre') maxpost(`ipw_max_post') ///
            meanpre(`ipw_mean_pre') meanpost(`ipw_mean_post') ///
            esst(`ipw_ess_t') essc(`ipw_ess_c') ms(`ipw_ms')
    }
    else if "`method'" == "estimate" {
        mata: _ipw_parse_suite(`"`tmp_json'"', "`b'", "`V'")
        ereturn post `b' `V', esample(`touse') obs(`N_obs')

        ereturn scalar N_treated        = `N_treated'
        ereturn scalar N_control        = `N_control'
        ereturn scalar ps_roc_auc       = `ipw_auc'
        ereturn scalar ps_ll            = `ipw_ll'
        ereturn scalar ipw_ate          = `ipw_s_ipw_ate'
        ereturn scalar ipw_att          = `ipw_s_ipw_att'
        ereturn scalar ipw_ato          = `ipw_s_ipw_ato'
        ereturn scalar aipw_ate         = `ipw_s_aipw_ate'
        ereturn scalar aipw_att         = `ipw_s_aipw_att'
        ereturn scalar aipw_ato         = `ipw_s_aipw_ato'
        ereturn scalar ebal_att         = `ipw_s_ebal_att'
        ereturn scalar ebal_ate         = `ipw_s_ebal_ate'
        ereturn scalar bal_ato_max_smd  = `ipw_s_bal_ato'
        ereturn scalar bal_ebal_max_smd = `ipw_s_bal_ebal'
        ereturn scalar elapsed_ms       = `ipw_ms'

        ereturn local cmd        "ipw"
        ereturn local method     "estimate"
        ereturn local depvar     "`depvar'"
        ereturn local treatvar   "`treatvar'"
        ereturn local covariates "`indepvars'"
        ereturn local bin        `"`ipw_bin_path'"'

        if "`quietly'" == "" {
            display as text ""
            display as text "ipw-rs Full Causal Suite  [pure-Rust engine]" ///
                _col(50) "Number of obs = " as result %10.0fc `N_obs'
            display as text "  PS ROC AUC = " as result %7.4f `ipw_auc' ///
                as text "  |  ATO max|SMD| = " as result %9.2e `ipw_s_bal_ato' ///
                as text "  |  EBal max|SMD| = " as result %9.2e `ipw_s_bal_ebal'
            ereturn display, level(`level')
        }

        _ipw_publish_r_suite, n(`N_obs') nt(`N_treated') nc(`N_control') ///
            auc(`ipw_auc') ipwate(`ipw_s_ipw_ate') ipwato(`ipw_s_ipw_ato') ///
            aipwate(`ipw_s_aipw_ate') ebalatt(`ipw_s_ebal_att') ///
            balato(`ipw_s_bal_ato') baleb(`ipw_s_bal_ebal') ms(`ipw_ms')
    }
end

* ---------------------------------------------------------------------------
* Internal rclass helpers so callers can read either e() or r() scalars
* ---------------------------------------------------------------------------

program define _ipw_publish_r_effect, rclass
    syntax , N(string) NT(string) NC(string) EST(string) SE(string) Z(string) ///
        P(string) CIL(string) CIU(string) MS(string) METHOD(string) ESTIMAND(string)
    return scalar N          = real("`n'")
    return scalar N_treated  = real("`nt'")
    return scalar N_control  = real("`nc'")
    return scalar estimate   = real("`est'")
    return scalar tau        = real("`est'")
    return scalar se         = real("`se'")
    return scalar z          = real("`z'")
    return scalar p          = real("`p'")
    return scalar ci_l       = real("`cil'")
    return scalar ci_u       = real("`ciu'")
    return scalar elapsed_ms = real("`ms'")
    return local method      "`method'"
    return local estimand    "`estimand'"
end

program define _ipw_publish_r_ps, rclass
    syntax , N(string) NT(string) NC(string) LL(string) R2(string) AUC(string) ///
        AIC(string) BIC(string) BRIER(string) MS(string)
    return scalar N           = real("`n'")
    return scalar N_treated   = real("`nt'")
    return scalar N_control   = real("`nc'")
    return scalar ll          = real("`ll'")
    return scalar r2_p        = real("`r2'")
    return scalar roc_auc     = real("`auc'")
    return scalar aic         = real("`aic'")
    return scalar bic         = real("`bic'")
    return scalar brier_score = real("`brier'")
    return scalar elapsed_ms  = real("`ms'")
end

program define _ipw_publish_r_balance, rclass
    syntax , N(string) NT(string) NC(string) MAXPRE(string) MAXPOST(string) ///
        MEANPRE(string) MEANPOST(string) ESST(string) ESSC(string) MS(string)
    return scalar N                 = real("`n'")
    return scalar N_treated         = real("`nt'")
    return scalar N_control         = real("`nc'")
    return scalar max_abs_smd_pre   = real("`maxpre'")
    return scalar max_abs_smd_post  = real("`maxpost'")
    return scalar mean_abs_smd_pre  = real("`meanpre'")
    return scalar mean_abs_smd_post = real("`meanpost'")
    return scalar ess_treated       = real("`esst'")
    return scalar ess_control       = real("`essc'")
    return scalar elapsed_ms        = real("`ms'")
end

program define _ipw_publish_r_suite, rclass
    syntax , N(string) NT(string) NC(string) AUC(string) IPWATE(string) ///
        IPWATO(string) AIPWATE(string) EBALATT(string) BALATO(string) ///
        BALEB(string) MS(string)
    return scalar N                = real("`n'")
    return scalar N_treated        = real("`nt'")
    return scalar N_control        = real("`nc'")
    return scalar ps_roc_auc       = real("`auc'")
    return scalar ipw_ate          = real("`ipwate'")
    return scalar ipw_ato          = real("`ipwato'")
    return scalar aipw_ate         = real("`aipwate'")
    return scalar ebal_att         = real("`ebalatt'")
    return scalar bal_ato_max_smd  = real("`balato'")
    return scalar bal_ebal_max_smd = real("`baleb'")
    return scalar elapsed_ms       = real("`ms'")
end

* ---------------------------------------------------------------------------
* Mata binary locator & zero-dependency RFC-8259 JSON parser
* ---------------------------------------------------------------------------

mata:

struct _ipw_jcur {
    string scalar s
    real scalar n
    real scalar pos
}

string scalar _ipw_read_file(string scalar path)
{
    string colvector lines
    if (!fileexists(path)) return("")
    lines = cat(path)
    if (rows(lines) == 0) return("")
    return(invtokens(lines', char(10)))
}

string scalar _ipw_dirname(string scalar path)
{
    string scalar p
    real scalar i
    p = subinstr(path, "\", "/", .)
    for (i = strlen(p); i >= 1; i--) {
        if (substr(p, i, 1) == "/") {
            if (i == 1) return("/")
            return(substr(p, 1, i - 1))
        }
    }
    return(".")
}

void _ipw_find_bin(
    string scalar user_bin,
    string scalar ado_path,
    string scalar env_ipw_bin,
    string scalar env_ipw_cli_bin,
    string scalar env_cargo_dir,
    string scalar env_path
)
{
    string scalar sep, psep, repo_root, cwd, dir, cand
    string rowvector names, profiles, roots, path_dirs
    real scalar is_win, i, j, k, start, idx

    is_win = (st_global("c(os)") == "Windows")
    sep = is_win ? "\" : "/"
    psep = is_win ? ";" : ":"
    names = is_win ? ("ipw.exe", "ipw-cli.exe", "ipw", "ipw-cli") : ("ipw", "ipw-cli")
    profiles = ("release", "debug")

    if (strtrim(user_bin) != "") {
        if (fileexists(user_bin)) {
            st_local("ipw_bin_path", user_bin)
            return
        }
        st_local("ipw_bin_path", "")
        return
    }

    if (strtrim(env_ipw_bin) != "" & fileexists(env_ipw_bin)) {
        st_local("ipw_bin_path", env_ipw_bin)
        return
    }
    if (strtrim(env_ipw_cli_bin) != "" & fileexists(env_ipw_cli_bin)) {
        st_local("ipw_bin_path", env_ipw_cli_bin)
        return
    }

    roots = J(1, 0, "")
    if (strtrim(env_cargo_dir) != "") roots = (roots, env_cargo_dir)

    if (strtrim(ado_path) != "") {
        repo_root = _ipw_dirname(_ipw_dirname(_ipw_dirname(ado_path)))
        roots = (roots, repo_root + sep + "target")
    }
    cwd = pwd()
    roots = (roots, cwd + sep + "target")

    for (i = 1; i <= cols(roots); i++) {
        for (j = 1; j <= cols(profiles); j++) {
            for (k = 1; k <= cols(names); k++) {
                cand = roots[i] + sep + profiles[j] + sep + names[k]
                if (fileexists(cand)) {
                    st_local("ipw_bin_path", cand)
                    return
                }
            }
        }
    }

    if (strtrim(env_path) != "") {
        path_dirs = J(1, 0, "")
        start = 1
        for (idx = 1; idx <= strlen(env_path); idx++) {
            if (substr(env_path, idx, 1) == psep) {
                if (idx > start) path_dirs = (path_dirs, substr(env_path, start, idx - start))
                start = idx + 1
            }
        }
        if (start <= strlen(env_path)) {
            path_dirs = (path_dirs, substr(env_path, start, strlen(env_path) - start + 1))
        }
        for (i = 1; i <= cols(path_dirs); i++) {
            dir = path_dirs[i]
            for (k = 1; k <= cols(names); k++) {
                cand = dir + sep + names[k]
                if (fileexists(cand)) {
                    st_local("ipw_bin_path", cand)
                    return
                }
            }
        }
    }

    st_local("ipw_bin_path", "")
}

void _ipw_check_status(string scalar rc_path, string scalar json_path, string scalar err_path, string scalar os_name)
{
    string scalar rc_txt, err_txt
    real scalar rc_val

    err_txt = strtrim(_ipw_read_file(err_path))
    st_local("ipw_cli_err", err_txt)

    if (os_name != "Windows" & fileexists(rc_path)) {
        rc_txt = strtrim(_ipw_read_file(rc_path))
        rc_val = strtoreal(rc_txt)
        if (!missing(rc_val) & rc_val != 0) {
            st_local("ipw_cli_ok", "0")
            return
        }
    }

    if (!fileexists(json_path) | strlen(strtrim(_ipw_read_file(json_path))) == 0) {
        st_local("ipw_cli_ok", "0")
        return
    }
    st_local("ipw_cli_ok", "1")
}

void _ipw_j_skip_ws(struct _ipw_jcur scalar c)
{
    string scalar ch
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            c.pos = c.pos + 1
        }
        else {
            return
        }
    }
}

string scalar _ipw_j_parse_string(struct _ipw_jcur scalar c)
{
    string scalar out, ch, esc
    out = ""
    if (c.pos > c.n | substr(c.s, c.pos, 1) != char(34)) return("")
    c.pos = c.pos + 1
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == char(34)) {
            c.pos = c.pos + 1
            return(out)
        }
        if (ch == "\") {
            c.pos = c.pos + 1
            if (c.pos > c.n) return(out)
            esc = substr(c.s, c.pos, 1)
            if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") {
                c.pos = c.pos + 4
            }
            else out = out + esc
            c.pos = c.pos + 1
        }
        else {
            out = out + ch
            c.pos = c.pos + 1
        }
    }
    return(out)
}

void _ipw_j_skip_value(struct _ipw_jcur scalar c)
{
    string scalar ch, k
    _ipw_j_skip_ws(c)
    if (c.pos > c.n) return
    ch = substr(c.s, c.pos, 1)
    if (ch == char(34)) {
        k = _ipw_j_parse_string(c)
        return
    }
    if (ch == "{") {
        c.pos = c.pos + 1
        _ipw_j_skip_ws(c)
        if (c.pos <= c.n & substr(c.s, c.pos, 1) == "}") {
            c.pos = c.pos + 1
            return
        }
        while (c.pos <= c.n) {
            _ipw_j_skip_ws(c)
            k = _ipw_j_parse_string(c)
            _ipw_j_skip_ws(c)
            if (c.pos <= c.n & substr(c.s, c.pos, 1) == ":") c.pos = c.pos + 1
            _ipw_j_skip_value(c)
            _ipw_j_skip_ws(c)
            if (c.pos > c.n) return
            ch = substr(c.s, c.pos, 1)
            c.pos = c.pos + 1
            if (ch == "}") return
        }
        return
    }
    if (ch == "[") {
        c.pos = c.pos + 1
        _ipw_j_skip_ws(c)
        if (c.pos <= c.n & substr(c.s, c.pos, 1) == "]") {
            c.pos = c.pos + 1
            return
        }
        while (c.pos <= c.n) {
            _ipw_j_skip_value(c)
            _ipw_j_skip_ws(c)
            if (c.pos > c.n) return
            ch = substr(c.s, c.pos, 1)
            c.pos = c.pos + 1
            if (ch == "]") return
        }
        return
    }
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            return
        }
        c.pos = c.pos + 1
    }
}

real scalar _ipw_j_seek_key(struct _ipw_jcur scalar c, string scalar target)
{
    string scalar k, ch
    _ipw_j_skip_ws(c)
    if (c.pos > c.n | substr(c.s, c.pos, 1) != "{") return(0)
    c.pos = c.pos + 1
    _ipw_j_skip_ws(c)
    if (c.pos <= c.n & substr(c.s, c.pos, 1) == "}") {
        c.pos = c.pos + 1
        return(0)
    }
    while (c.pos <= c.n) {
        _ipw_j_skip_ws(c)
        k = _ipw_j_parse_string(c)
        _ipw_j_skip_ws(c)
        if (c.pos <= c.n & substr(c.s, c.pos, 1) == ":") c.pos = c.pos + 1
        _ipw_j_skip_ws(c)
        if (k == target) return(1)
        _ipw_j_skip_value(c)
        _ipw_j_skip_ws(c)
        if (c.pos > c.n) return(0)
        ch = substr(c.s, c.pos, 1)
        c.pos = c.pos + 1
        if (ch == "}") return(0)
    }
    return(0)
}

real scalar _ipw_j_seek_path(string scalar txt, string scalar path, struct _ipw_jcur scalar c)
{
    string rowvector parts
    string scalar seg
    real scalar start, idx, i

    c.s = txt
    c.n = strlen(txt)
    c.pos = 1

    parts = J(1, 0, "")
    start = 1
    for (idx = 1; idx <= strlen(path); idx++) {
        if (substr(path, idx, 1) == ".") {
            parts = (parts, substr(path, start, idx - start))
            start = idx + 1
        }
    }
    parts = (parts, substr(path, start, strlen(path) - start + 1))

    for (i = 1; i <= cols(parts); i++) {
        seg = parts[i]
        if (!_ipw_j_seek_key(c, seg)) return(0)
    }
    return(1)
}

real scalar _ipw_j_read_num_at(struct _ipw_jcur scalar c)
{
    real scalar start, v
    string scalar ch, tok
    _ipw_j_skip_ws(c)
    if (c.pos > c.n) return(.)
    start = c.pos
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == "," | ch == "}" | ch == "]" | ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            break
        }
        c.pos = c.pos + 1
    }
    tok = substr(c.s, start, c.pos - start)
    if (tok == "null" | tok == "") return(.)
    if (tok == "true") return(1)
    if (tok == "false") return(0)
    v = strtoreal(tok)
    if (missing(v) & strlen(tok) > 25 & (substr(tok, 1, 2) == "0." | substr(tok, 1, 3) == "-0.")) {
        return(0)
    }
    return(v)
}

string scalar _ipw_j_get_str(string scalar txt, string scalar path)
{
    struct _ipw_jcur scalar c
    if (!_ipw_j_seek_path(txt, path, c)) return("")
    _ipw_j_skip_ws(c)
    return(_ipw_j_parse_string(c))
}

real scalar _ipw_j_get_num(string scalar txt, string scalar path)
{
    struct _ipw_jcur scalar c
    if (!_ipw_j_seek_path(txt, path, c)) return(.)
    return(_ipw_j_read_num_at(c))
}

real rowvector _ipw_j_get_num_vec(string scalar txt, string scalar path)
{
    struct _ipw_jcur scalar c
    real rowvector out
    string scalar ch

    out = J(1, 0, .)
    if (!_ipw_j_seek_path(txt, path, c)) return(out)
    _ipw_j_skip_ws(c)
    if (c.pos > c.n | substr(c.s, c.pos, 1) != "[") return(out)
    c.pos = c.pos + 1
    _ipw_j_skip_ws(c)
    if (c.pos <= c.n & substr(c.s, c.pos, 1) == "]") return(out)
    while (c.pos <= c.n) {
        out = (out, _ipw_j_read_num_at(c))
        _ipw_j_skip_ws(c)
        if (c.pos > c.n) break
        ch = substr(c.s, c.pos, 1)
        c.pos = c.pos + 1
        if (ch == "]") break
    }
    return(out)
}

string colvector _ipw_j_get_str_vec(string scalar txt, string scalar path)
{
    struct _ipw_jcur scalar c
    string colvector out
    string scalar ch

    out = J(0, 1, "")
    if (!_ipw_j_seek_path(txt, path, c)) return(out)
    _ipw_j_skip_ws(c)
    if (c.pos > c.n | substr(c.s, c.pos, 1) != "[") return(out)
    c.pos = c.pos + 1
    _ipw_j_skip_ws(c)
    if (c.pos <= c.n & substr(c.s, c.pos, 1) == "]") return(out)
    while (c.pos <= c.n) {
        _ipw_j_skip_ws(c)
        out = (out \ _ipw_j_parse_string(c))
        _ipw_j_skip_ws(c)
        if (c.pos > c.n) break
        ch = substr(c.s, c.pos, 1)
        c.pos = c.pos + 1
        if (ch == "]") break
    }
    return(out)
}

string scalar _ipw_fmt_num(real scalar x)
{
    if (missing(x)) return(".")
    return(strtrim(strofreal(x, "%24.17g")))
}

string scalar _ipw_clean_stripe(string scalar name)
{
    string scalar s
    s = strtrim(name)
    if (s == "(Intercept)" | s == "intercept") return("_cons")
    s = subinstr(s, " ", "_", .)
    s = subinstr(s, "(", "_", .)
    s = subinstr(s, ")", "_", .)
    s = subinstr(s, ".", "_", .)
    s = subinstr(s, "-", "_", .)
    if (strlen(s) > 32) s = substr(s, 1, 32)
    return(s)
}

void _ipw_parse_effect(
    string scalar json_path,
    string scalar method,
    string scalar estimand,
    string scalar bname,
    string scalar vname
)
{
    string scalar txt
    real scalar est, se, se_alt, z, p, cil, ciu, mu1, mu0, ess_t, ess_c, ms
    real scalar ex1, ex2, ex3, ex4
    real matrix bmat, vmat
    string matrix stripe

    txt = _ipw_read_file(json_path)
    est = _ipw_j_get_num(txt, "estimate")
    ms  = _ipw_j_get_num(txt, "elapsed_ms")
    ex1 = .
    ex2 = .
    ex3 = .
    ex4 = .

    if (method == "ipw") {
        se     = _ipw_j_get_num(txt, "se_m_est")
        se_alt = _ipw_j_get_num(txt, "se_fixed_weights")
        z      = _ipw_j_get_num(txt, "inference_m_est.z_stat")
        p      = _ipw_j_get_num(txt, "p_value")
        cil    = _ipw_j_get_num(txt, "ci_lower")
        ciu    = _ipw_j_get_num(txt, "ci_upper")
        mu1    = _ipw_j_get_num(txt, "mu1")
        mu0    = _ipw_j_get_num(txt, "mu0")
        ess_t  = _ipw_j_get_num(txt, "ess_treated")
        ess_c  = _ipw_j_get_num(txt, "ess_control")
        ex1    = _ipw_j_get_num(txt, "n_trimmed")
        ex2    = _ipw_j_get_num(txt, "ps_roc_auc")
    }
    else if (method == "aipw") {
        se     = _ipw_j_get_num(txt, "se_eif")
        se_alt = _ipw_j_get_num(txt, "se_m_est")
        z      = _ipw_j_get_num(txt, "inference_eif.z_stat")
        p      = _ipw_j_get_num(txt, "p_value")
        cil    = _ipw_j_get_num(txt, "ci_lower")
        ciu    = _ipw_j_get_num(txt, "ci_upper")
        mu1    = _ipw_j_get_num(txt, "mu1")
        mu0    = _ipw_j_get_num(txt, "mu0")
        ess_t  = _ipw_j_get_num(txt, "ess_treated")
        ess_c  = _ipw_j_get_num(txt, "ess_control")
        ex1    = _ipw_j_get_num(txt, "cross_fitted")
    }
    else if (method == "ebal") {
        se     = _ipw_j_get_num(txt, "se_m_est")
        se_alt = _ipw_j_get_num(txt, "se_fixed_weights")
        z      = _ipw_j_get_num(txt, "inference_m_est.z_stat")
        p      = _ipw_j_get_num(txt, "p_value")
        cil    = _ipw_j_get_num(txt, "ci_lower")
        ciu    = _ipw_j_get_num(txt, "ci_upper")
        mu1    = _ipw_j_get_num(txt, "mu1")
        mu0    = _ipw_j_get_num(txt, "mu0")
        ess_t  = _ipw_j_get_num(txt, "ess_treated")
        ess_c  = _ipw_j_get_num(txt, "ess_control")
        ex1    = _ipw_j_get_num(txt, "control_dual.kl_divergence")
        ex2    = _ipw_j_get_num(txt, "control_dual.max_standardized_imbalance")
        ex3    = _ipw_j_get_num(txt, "control_dual.iterations")
        if (missing(ex1)) ex1 = _ipw_j_get_num(txt, "treated_dual.kl_divergence")
        if (missing(ex2)) ex2 = _ipw_j_get_num(txt, "treated_dual.max_standardized_imbalance")
        if (missing(ex3)) ex3 = _ipw_j_get_num(txt, "treated_dual.iterations")
    }
    else {
        se     = _ipw_j_get_num(txt, "se_ai_population")
        se_alt = _ipw_j_get_num(txt, "se_ai_sample")
        z      = _ipw_j_get_num(txt, "inference_population.z_stat")
        p      = _ipw_j_get_num(txt, "inference_population.p_value")
        cil    = _ipw_j_get_num(txt, "inference_population.ci_lower")
        ciu    = _ipw_j_get_num(txt, "inference_population.ci_upper")
        mu1    = _ipw_j_get_num(txt, "estimate_uncorrected")
        mu0    = _ipw_j_get_num(txt, "bias_correction")
        ess_t  = _ipw_j_get_num(txt, "n_matched_treated")
        ess_c  = _ipw_j_get_num(txt, "n_matched_control")
        ex1    = _ipw_j_get_num(txt, "se_ai_2016_ps")
        ex2    = _ipw_j_get_num(txt, "dropped_units")
        ex3    = _ipw_j_get_num(txt, "mean_match_distance")
        ex4    = _ipw_j_get_num(txt, "max_match_distance")
    }

    bmat = J(1, 1, est)
    vmat = J(1, 1, se * se)
    stripe = ("", _ipw_clean_stripe(estimand))
    st_matrix(bname, bmat)
    st_matrix(vname, vmat)
    st_matrixcolstripe(bname, stripe)
    st_matrixrowstripe(vname, stripe)
    st_matrixcolstripe(vname, stripe)

    st_local("ipw_est",    _ipw_fmt_num(est))
    st_local("ipw_se",     _ipw_fmt_num(se))
    st_local("ipw_se_alt", _ipw_fmt_num(se_alt))
    st_local("ipw_z",      _ipw_fmt_num(z))
    st_local("ipw_p",      _ipw_fmt_num(p))
    st_local("ipw_cil",    _ipw_fmt_num(cil))
    st_local("ipw_ciu",    _ipw_fmt_num(ciu))
    st_local("ipw_mu1",    _ipw_fmt_num(mu1))
    st_local("ipw_mu0",    _ipw_fmt_num(mu0))
    st_local("ipw_ess_t",  _ipw_fmt_num(ess_t))
    st_local("ipw_ess_c",  _ipw_fmt_num(ess_c))
    st_local("ipw_ms",     _ipw_fmt_num(ms))
    st_local("ipw_extra1", _ipw_fmt_num(ex1))
    st_local("ipw_extra2", _ipw_fmt_num(ex2))
    st_local("ipw_extra3", _ipw_fmt_num(ex3))
    st_local("ipw_extra4", _ipw_fmt_num(ex4))
}

void _ipw_parse_ps(
    string scalar json_path,
    string scalar bname,
    string scalar vname,
    string scalar semle_name,
    string scalar sehc0_name
)
{
    string scalar txt
    real rowvector coef, semle, sehc0
    string colvector pnames
    string matrix stripe
    real scalar k, i

    txt    = _ipw_read_file(json_path)
    pnames = _ipw_j_get_str_vec(txt, "parameter_names")
    coef   = _ipw_j_get_num_vec(txt, "coefficients")
    semle  = _ipw_j_get_num_vec(txt, "se_mle")
    sehc0  = _ipw_j_get_num_vec(txt, "se_hc0")

    k = cols(coef)
    stripe = J(k, 2, "")
    for (i = 1; i <= k; i++) {
        stripe[i, 2] = _ipw_clean_stripe(pnames[i])
    }

    st_matrix(bname, coef)
    st_matrix(vname, diag(semle :* semle))
    st_matrix(semle_name, semle)
    st_matrix(sehc0_name, sehc0)
    st_matrixcolstripe(bname, stripe)
    st_matrixrowstripe(vname, stripe)
    st_matrixcolstripe(vname, stripe)
    st_matrixcolstripe(semle_name, stripe)
    st_matrixcolstripe(sehc0_name, stripe)

    st_local("ipw_ll",    _ipw_fmt_num(_ipw_j_get_num(txt, "log_likelihood")))
    st_local("ipw_ll0",   _ipw_fmt_num(_ipw_j_get_num(txt, "null_log_likelihood")))
    st_local("ipw_dev",   _ipw_fmt_num(_ipw_j_get_num(txt, "deviance")))
    st_local("ipw_r2",    _ipw_fmt_num(_ipw_j_get_num(txt, "mcfadden_r2")))
    st_local("ipw_aic",   _ipw_fmt_num(_ipw_j_get_num(txt, "aic")))
    st_local("ipw_bic",   _ipw_fmt_num(_ipw_j_get_num(txt, "bic")))
    st_local("ipw_brier", _ipw_fmt_num(_ipw_j_get_num(txt, "brier_score")))
    st_local("ipw_auc",   _ipw_fmt_num(_ipw_j_get_num(txt, "roc_auc")))
    st_local("ipw_iters", _ipw_fmt_num(_ipw_j_get_num(txt, "iterations")))
    st_local("ipw_gnorm", _ipw_fmt_num(_ipw_j_get_num(txt, "grad_inf_norm")))
    st_local("ipw_ms",    _ipw_fmt_num(_ipw_j_get_num(txt, "elapsed_ms")))
}

void _ipw_parse_balance(string scalar json_path, string scalar matname)
{
    string scalar txt, ch, obj_txt
    struct _ipw_jcur scalar c
    real scalar obj_start, obj_end
    string colvector rnames
    real matrix M
    real rowvector row
    string matrix rstripe, cstripe

    txt = _ipw_read_file(json_path)
    st_local("ipw_max_pre",   _ipw_fmt_num(_ipw_j_get_num(txt, "max_abs_smd_pre")))
    st_local("ipw_max_post",  _ipw_fmt_num(_ipw_j_get_num(txt, "max_abs_smd_post")))
    st_local("ipw_mean_pre",  _ipw_fmt_num(_ipw_j_get_num(txt, "mean_abs_smd_pre")))
    st_local("ipw_mean_post", _ipw_fmt_num(_ipw_j_get_num(txt, "mean_abs_smd_post")))
    st_local("ipw_sh_pre",    _ipw_fmt_num(_ipw_j_get_num(txt, "share_below_0_10_pre")))
    st_local("ipw_sh_post",   _ipw_fmt_num(_ipw_j_get_num(txt, "share_below_0_10_post")))
    st_local("ipw_ess_t",     _ipw_fmt_num(_ipw_j_get_num(txt, "ess_treated")))
    st_local("ipw_ess_c",     _ipw_fmt_num(_ipw_j_get_num(txt, "ess_control")))
    st_local("ipw_ms",        _ipw_fmt_num(_ipw_j_get_num(txt, "elapsed_ms")))

    rnames = J(0, 1, "")
    M = J(0, 8, .)
    if (_ipw_j_seek_path(txt, "covariates", c)) {
        _ipw_j_skip_ws(c)
        if (c.pos <= c.n & substr(c.s, c.pos, 1) == "[") {
            c.pos = c.pos + 1
            _ipw_j_skip_ws(c)
            while (c.pos <= c.n & substr(c.s, c.pos, 1) != "]") {
                _ipw_j_skip_ws(c)
                obj_start = c.pos
                _ipw_j_skip_value(c)
                obj_end = c.pos - 1
                obj_txt = substr(c.s, obj_start, obj_end - obj_start + 1)

                rnames = (rnames \ _ipw_clean_stripe(_ipw_j_get_str(obj_txt, "name")))
                row = (
                    _ipw_j_get_num(obj_txt, "smd_pre"),
                    _ipw_j_get_num(obj_txt, "smd_post"),
                    _ipw_j_get_num(obj_txt, "abs_smd_pre"),
                    _ipw_j_get_num(obj_txt, "abs_smd_post"),
                    _ipw_j_get_num(obj_txt, "variance_ratio_pre"),
                    _ipw_j_get_num(obj_txt, "variance_ratio_post"),
                    _ipw_j_get_num(obj_txt, "ks_pre"),
                    _ipw_j_get_num(obj_txt, "ks_post")
                )
                M = (M \ row)

                _ipw_j_skip_ws(c)
                if (c.pos > c.n) break
                ch = substr(c.s, c.pos, 1)
                c.pos = c.pos + 1
                if (ch == "]") break
            }
        }
    }

    st_matrix(matname, M)
    rstripe = (J(rows(rnames), 1, ""), rnames)
    cstripe = (
        "", "smd_pre" \
        "", "smd_post" \
        "", "abs_smd_pre" \
        "", "abs_smd_post" \
        "", "vr_pre" \
        "", "vr_post" \
        "", "ks_pre" \
        "", "ks_post"
    )
    if (rows(M) > 0) {
        st_matrixrowstripe(matname, rstripe)
        st_matrixcolstripe(matname, cstripe)
    }
}

void _ipw_parse_suite(string scalar json_path, string scalar bname, string scalar vname)
{
    string scalar txt
    real rowvector bvec, sevec
    string colvector labels
    string matrix stripe
    real scalar e_val, s_val

    txt = _ipw_read_file(json_path)

    labels = (
        "ipw_ate" \
        "ipw_att" \
        "ipw_ato" \
        "aipw_ate" \
        "aipw_att" \
        "aipw_ato" \
        "ebal_att" \
        "ebal_ate"
    )
    bvec = (
        _ipw_j_get_num(txt, "ipw.ate_hajek.estimate"),
        _ipw_j_get_num(txt, "ipw.att_hajek.estimate"),
        _ipw_j_get_num(txt, "ipw.ato_hajek.estimate"),
        _ipw_j_get_num(txt, "aipw.ate.estimate"),
        _ipw_j_get_num(txt, "aipw.att.estimate"),
        _ipw_j_get_num(txt, "aipw.ato.estimate"),
        _ipw_j_get_num(txt, "entropy_balancing.att.estimate"),
        _ipw_j_get_num(txt, "entropy_balancing.ate.estimate")
    )
    sevec = (
        _ipw_j_get_num(txt, "ipw.ate_hajek.se_m_est"),
        _ipw_j_get_num(txt, "ipw.att_hajek.se_m_est"),
        _ipw_j_get_num(txt, "ipw.ato_hajek.se_m_est"),
        _ipw_j_get_num(txt, "aipw.ate.se_eif"),
        _ipw_j_get_num(txt, "aipw.att.se_eif"),
        _ipw_j_get_num(txt, "aipw.ato.se_eif"),
        _ipw_j_get_num(txt, "entropy_balancing.att.se_m_est"),
        _ipw_j_get_num(txt, "entropy_balancing.ate.se_m_est")
    )

    e_val = _ipw_j_get_num(txt, "matching.att_ps_m1_bc.estimate")
    s_val = _ipw_j_get_num(txt, "matching.att_ps_m1_bc.se_ai_population")
    if (!missing(e_val) & !missing(s_val)) {
        labels = (labels \ "match_ps_att")
        bvec   = (bvec, e_val)
        sevec  = (sevec, s_val)
    }

    e_val = _ipw_j_get_num(txt, "matching.att_mahalanobis_m1_bc.estimate")
    s_val = _ipw_j_get_num(txt, "matching.att_mahalanobis_m1_bc.se_ai_population")
    if (!missing(e_val) & !missing(s_val)) {
        labels = (labels \ "match_mahal_att")
        bvec   = (bvec, e_val)
        sevec  = (sevec, s_val)
    }

    stripe = (J(rows(labels), 1, ""), labels)
    st_matrix(bname, bvec)
    st_matrix(vname, diag(sevec :* sevec))
    st_matrixcolstripe(bname, stripe)
    st_matrixrowstripe(vname, stripe)
    st_matrixcolstripe(vname, stripe)

    st_local("ipw_auc",        _ipw_fmt_num(_ipw_j_get_num(txt, "propensity_mle.roc_auc")))
    st_local("ipw_ll",         _ipw_fmt_num(_ipw_j_get_num(txt, "propensity_mle.log_likelihood")))
    st_local("ipw_s_ipw_ate",  _ipw_fmt_num(bvec[1]))
    st_local("ipw_s_ipw_att",  _ipw_fmt_num(bvec[2]))
    st_local("ipw_s_ipw_ato",  _ipw_fmt_num(bvec[3]))
    st_local("ipw_s_aipw_ate", _ipw_fmt_num(bvec[4]))
    st_local("ipw_s_aipw_att", _ipw_fmt_num(bvec[5]))
    st_local("ipw_s_aipw_ato", _ipw_fmt_num(bvec[6]))
    st_local("ipw_s_ebal_att", _ipw_fmt_num(bvec[7]))
    st_local("ipw_s_ebal_ate", _ipw_fmt_num(bvec[8]))
    st_local("ipw_s_bal_ato",  _ipw_fmt_num(_ipw_j_get_num(txt, "balance.ipw_ato_hajek.max_abs_smd_post")))
    st_local("ipw_s_bal_ebal", _ipw_fmt_num(_ipw_j_get_num(txt, "balance.ebal_att.max_abs_smd_post")))
    st_local("ipw_ms",         _ipw_fmt_num(_ipw_j_get_num(txt, "elapsed_ms")))
}

end
