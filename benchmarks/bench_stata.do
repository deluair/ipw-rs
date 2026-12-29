*! bench_stata.do — Independent StataNow 19.5 SE Reference Oracle & Benchmark for ipw-rs
*!
*! Cross-checks ipw-rs and benchmarks/bench_python.py against StataNow 19.5 SE using
*! ONLY standard built-in Stata commands (`logit`, `roctab`, `ksmirnov`, `teffects ipw`,
*! `teffects aipw`, `teffects nnmatch`, `teffects psmatch`) and compiled Mata
*! (`mata set matastrict on`) — zero SSC or third-party Stata packages.
*!
*! Implements the exact mathematical specification in `docs/MATH_SPEC.md`:
*!   1. Logistic Propensity Score MLE (analytic Hessian + Newton-Raphson + model/HC0 SEs, AUC)
*!   2. Horvitz-Thompson & Hajek IPW (ATE, ATT, ATC, ATO overlap weights + stacked M-est SEs)
*!   3. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW (ATE, normalized ATE, ATT, ATC, ATO,
*!      with both exact EIF SEs and stacked M-estimation SEs)
*!   4. Hainmueller (2012) Entropy Balancing exact dual Newton-Raphson solver (ATT M1/M2, ATE M1,
*!      pivoted-QR collinearity pruning, convex-hull infeasibility handling, Zhao & Percival 2017 SEs)
*!   5. Abadie & Imbens (2006 / 2011 / 2016) k-NN matching (Mahalanobis, Inverse-Variance,
*!      and O(N log N) 1D Propensity Score matching with exact ties, OLS bias correction,
*!      and PATE/PATT/SATE/SATT/AI-2016 analytic variance estimators)
*!   6. Pre/Post Covariate Balance Diagnostics (fixed-denominator SMD, variance ratio,
*!      tie-exact weighted two-sample KS, Kish ESS, Love-plot sorting)
*!
*! Run from repository root:
*!   stata-se -b -q do benchmarks/bench_stata.do

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* 0. Stata Variable Detection Helper (mirrors bench_python.py schema rules)
* ---------------------------------------------------------------------------
program define ipw_detect_vars
    version 19.5
    local yvar ""
    local dvar ""
    local xvars ""

    foreach v of varlist _all {
        local vl = lower("`v'")
        if "`yvar'" == "" & inlist("`vl'", "y", "outcome", "target", "hcost", "log_std_pay_per_stay") {
            local yvar "`v'"
        }
    }
    foreach v of varlist _all {
        local vl = lower("`v'")
        if "`dvar'" == "" & inlist("`vl'", "d", "treatment", "treat", "t", "w", "a", "high_dual", "high_pov") {
            local dvar "`v'"
        }
    }
    if "`yvar'" == "" | "`dvar'" == "" {
        display as error "Could not auto-detect outcome/treatment columns"
        exit 198
    }

    local reserved "id unit_id obs_id row_id tract_fips county_fips state_fips prvdr_id hospital_id cluster cluster_id weight base_weight sampling_weight e_true true_ps ps_true true_propensity y0 y1 tau_true ite ite_true"
    foreach v of varlist _all {
        if "`v'" == "`yvar'" | "`v'" == "`dvar'" {
            continue
        }
        local vl = lower("`v'")
        local is_res = 0
        foreach r of local reserved {
            if "`vl'" == "`r'" {
                local is_res = 1
                continue, break
            }
        }
        if `is_res' == 0 {
            local xvars "`xvars' `v'"
        }
    }
    local xvars = strtrim("`xvars'")
    c_local IPW_YVAR "`yvar'"
    c_local IPW_DVAR "`dvar'"
    c_local IPW_XVARS "`xvars'"
end

* ---------------------------------------------------------------------------
* 1. Mata Numerical & Causal Econometrics Reference Suite
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

void jb_init(struct JsonBuf scalar jb)
{
    jb.cap = 4096
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
}

void jb_push(struct JsonBuf scalar jb, string scalar line)
{
    string colvector tmp
    if (jb.n >= jb.cap) {
        tmp = J(jb.cap * 2, 1, "")
        tmp[1::jb.cap] = jb.lines
        jb.lines = tmp
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar json_esc(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

string scalar json_num(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    return(strtrim(strofreal(x, "%25.17e")))
}

string scalar json_int(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%20.0f")))
}

string scalar json_bool(real scalar b)
{
    return(b != 0 ? "true" : "false")
}

string scalar json_num_array(real colvector v)
{
    string scalar out
    real scalar i, n
    n = rows(v)
    if (n == 0) {
        return("[]")
    }
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) out = out + ", "
        out = out + json_num(v[i])
    }
    return(out + "]")
}

string scalar json_str_array(string colvector v)
{
    string scalar out
    real scalar i, n
    n = rows(v)
    if (n == 0) {
        return("[]")
    }
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) out = out + ", "
        out = out + json_esc(v[i])
    }
    return(out + "]")
}

void jb_kv_raw(struct JsonBuf scalar jb, real scalar indent, string scalar key, string scalar raw_val, real scalar comma)
{
    string scalar pad, tail
    pad = indent > 0 ? (" " * (2 * indent)) : ""
    tail = comma ? "," : ""
    jb_push(jb, pad + json_esc(key) + ": " + raw_val + tail)
}

void jb_write_file(struct JsonBuf scalar jb, string scalar path)
{
    real scalar fh, i
    (void) _unlink(path)
    fh = fopen(path, "w")
    for (i = 1; i <= jb.n; i++) {
        fput(fh, jb.lines[i])
    }
    fclose(fh)
}

real scalar median_row(real rowvector x)
{
    real colvector s
    real scalar n
    n = cols(x)
    s = sort(x', 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    return(0.5 * (s[n / 2] + s[n / 2 + 1]))
}

real scalar ipw_kish_ess(real colvector w)
{
    real scalar s, s2
    s = quadsum(w)
    s2 = quadcross(w, w)
    return(s2 <= 0 ? 0.0 : (s * s) / s2)
}

// Numerically stable sigmoid and softplus log(1 + exp(eta))
void ipw_sigmoid_softplus(real colvector eta, real colvector probs, real colvector softplus)
{
    real colvector neg_mask, pos_mask, eta_pos, eta_neg, e_neg
    neg_mask = eta :< 0
    pos_mask = 1 :- neg_mask
    eta_pos = eta :* pos_mask
    eta_neg = eta :* neg_mask
    e_neg = exp(eta_neg)
    probs = pos_mask :/ (1 :+ exp(-eta_pos)) :+ neg_mask :* (e_neg :/ (1 :+ e_neg))
    softplus = pos_mask :* (eta_pos :+ ln1p(exp(-eta_pos))) :+ neg_mask :* ln1p(e_neg)
}

// Robust SPD solve via Cholesky with LU fallback; returns empty J(0,1,.) if singular
real colvector ipw_spd_solve(real matrix A, real colvector b, real scalar ok)
{
    real matrix L
    real colvector x
    L = cholesky(A)
    if (!hasmissing(L)) {
        x = solveupper(L', solvelower(L, b))
        if (!hasmissing(x)) {
            ok = 1
            return(x)
        }
    }
    x = lusolve(A, b)
    if (!hasmissing(x)) {
        ok = 1
        return(x)
    }
    ok = 0
    return(J(rows(A), 1, .))
}

real matrix ipw_spd_inv(real matrix A)
{
    real matrix L, Linv, invA
    L = cholesky(A)
    if (!hasmissing(L)) {
        Linv = solvelower(L, I(rows(A)))
        invA = Linv' * Linv
        return(0.5 * (invA + invA'))
    }
    invA = invsym(A)
    return(0.5 * (invA + invA'))
}

// Pivoted QR OLS solver matching SciPy gelsy / Rust Householder QR
// Uses economy Householder QR via qrsolve() to avoid m x m full-Q allocation at N=100k.
real colvector ipw_ols_qr(real matrix A, real colvector b)
{
    real matrix U, Vt
    real colvector x, s, sinv
    real scalar m, n, rank, tol, smax

    m = rows(A)
    n = cols(A)
    if (m >= n & n > 0) {
        rank = .
        x = qrsolve(A, b, rank, 1e-12)
        if (rank == n & !hasmissing(x)) {
            return(x)
        }
    }
    svd(A, U = ., s = ., Vt = .)
    if (rows(s) == 0) return(J(n, 1, 0))
    smax = max(s)
    if (smax == 0) return(J(n, 1, 0))
    tol = max((m, n)) * epsilon(1) * smax
    sinv = (s :> tol) :/ (s :+ (s :<= tol))
    return(Vt' * (sinv :* quadcross(U, b)))
}

// Exact O(N log N) Mann-Whitney AUC with mid-rank tie averaging
real scalar ipw_roc_auc(real colvector d, real colvector probs)
{
    real matrix M
    real colvector p_s, d_s
    real scalar n, n1, n0, i, j, rank_sum, avg_rank, cnt_t

    n = rows(d)
    n1 = quadsum(d)
    n0 = n - n1
    if (n1 <= 0 | n0 <= 0) return(.)
    M = (probs, d)
    M = sort(M, (1, 2))
    p_s = M[, 1]
    d_s = M[, 2]

    rank_sum = 0.0
    i = 1
    while (i <= n) {
        j = i
        cnt_t = d_s[i]
        while (j < n) {
            if (p_s[j + 1] == p_s[i]) {
                j = j + 1
                cnt_t = cnt_t + d_s[j]
            }
            else {
                break
            }
        }
        avg_rank = 0.5 * (i + j)
        rank_sum = rank_sum + cnt_t * avg_rank
        i = j + 1
    }
    return((rank_sum - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
}

struct InferSummary {
    real scalar estimate
    real scalar std_error
    real scalar z_stat
    real scalar p_value
    real scalar ci_lower
    real scalar ci_upper
    real scalar alpha
}

struct InferSummary scalar ipw_make_infer(real scalar est, real scalar se, real scalar alpha)
{
    struct InferSummary scalar inf
    real scalar z_crit
    z_crit = invnormal(1.0 - 0.5 * alpha)
    inf.estimate = est
    inf.std_error = se
    inf.alpha = alpha
    if (se > 0.0) {
        inf.z_stat = est / se
        inf.p_value = 2.0 * normal(-abs(inf.z_stat))
    }
    else if (est == 0.0) {
        inf.z_stat = 0.0
        inf.p_value = 1.0
    }
    else {
        inf.z_stat = .
        inf.p_value = 0.0
    }
    inf.ci_lower = est - z_crit * se
    inf.ci_upper = est + z_crit * se
    return(inf)
}

void jb_write_infer(struct JsonBuf scalar jb, real scalar indent, string scalar name, struct InferSummary scalar inf, real scalar comma)
{
    string scalar pad, tail
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    jb_push(jb, pad + json_esc(name) + ": {")
    jb_kv_raw(jb, indent + 1, "estimate", json_num(inf.estimate), 1)
    jb_kv_raw(jb, indent + 1, "std_error", json_num(inf.std_error), 1)
    jb_kv_raw(jb, indent + 1, "z_stat", json_num(inf.z_stat), 1)
    jb_kv_raw(jb, indent + 1, "p_value", json_num(inf.p_value), 1)
    jb_kv_raw(jb, indent + 1, "ci_lower", json_num(inf.ci_lower), 1)
    jb_kv_raw(jb, indent + 1, "ci_upper", json_num(inf.ci_upper), 1)
    jb_kv_raw(jb, indent + 1, "alpha", json_num(inf.alpha), 0)
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 1. Propensity Score Logistic MLE (exact Newton-Raphson with Armijo & precond)
// ---------------------------------------------------------------------------
struct PsResult {
    real matrix design
    real colvector beta
    real colvector eta
    real colvector probs
    real matrix fisher
    real matrix cov_mle
    real colvector se_mle
    real colvector se_hc0
    real colvector z_stats
    real colvector p_values
    real scalar ll
    real scalar null_ll
    real scalar deviance
    real scalar mcfadden_r2
    real scalar aic
    real scalar bic
    real scalar brier
    real scalar roc_auc
    real scalar iterations
    real scalar grad_inf_norm
    string colvector param_names
}

void ipw_solve_logit_core(real matrix design, real colvector d, real colvector beta_out, real scalar iters_out)
{
    real scalar n, k, n1, p_bar, ll, ll_cand, dir_deriv, alpha, c1, ok, accepted, it, it_ls, step_inf, grad_inf
    real colvector beta, beta_cand, eta, probs, softp, resid, grad, w_var, step
    real matrix fisher

    n = rows(design)
    k = cols(design)
    n1 = quadsum(d)
    p_bar = n1 / n
    beta = J(k, 1, 0.0)
    beta[1] = ln(p_bar / (1.0 - p_bar))

    eta = design * beta
    ipw_sigmoid_softplus(eta, probs = ., softp = .)
    ll = quadsum(d :* eta :- softp)
    resid = d :- probs
    grad = quadcross(design, resid)
    grad_inf = max(abs(grad))
    iters_out = 0

    for (it = 1; it <= 100; it++) {
        if (grad_inf <= 1e-11 & it > 1) break
        w_var = probs :* (1.0 :- probs)
        fisher = quadcross(design, w_var, design)
        step = ipw_spd_solve(fisher, grad, ok = .)
        if (!ok) {
            fisher = fisher + (1e-8 * trace(fisher) / k) * I(k)
            step = ipw_spd_solve(fisher, grad, ok = .)
        }
        dir_deriv = quadcross(grad, step)
        alpha = 1.0
        c1 = 1e-4
        accepted = 0
        for (it_ls = 1; it_ls <= 40; it_ls++) {
            beta_cand = beta + alpha * step
            eta = design * beta_cand
            ipw_sigmoid_softplus(eta, probs = ., softp = .)
            ll_cand = quadsum(d :* eta :- softp)
            if (!missing(ll_cand) & ll_cand >= ll + c1 * alpha * dir_deriv) {
                accepted = 1
                break
            }
            alpha = 0.5 * alpha
        }
        if (!accepted) {
            beta_cand = beta + alpha * step
            eta = design * beta_cand
            ipw_sigmoid_softplus(eta, probs = ., softp = .)
            ll_cand = quadsum(d :* eta :- softp)
        }
        step_inf = max(abs(beta_cand - beta))
        beta = beta_cand
        resid = d :- probs
        grad = quadcross(design, resid)
        grad_inf = max(abs(grad))
        iters_out = it
        if (step_inf <= 1e-12 & grad_inf <= 1e-11 & abs(ll_cand - ll) / (1.0 + abs(ll)) <= 1e-13) {
            ll = ll_cand
            break
        }
        ll = ll_cand
    }
    beta_out = beta
}

struct PsResult scalar ipw_fit_propensity_logit(real matrix x, real colvector d, string colvector feat_names)
{
    struct PsResult scalar res
    real scalar n, p, k, iters, need_pre, i, ok, n1, n0, p_bar
    real rowvector mu, sd, sd_safe
    real matrix design_s, xs, meat
    real colvector bs, beta, eta, probs, softp, resid, grad, w_var, step

    n = rows(x)
    p = cols(x)
    k = p + 1
    res.design = (J(n, 1, 1.0), x)
    res.param_names = "(Intercept)" \ feat_names

    mu = mean(x)
    sd = sqrt(colsum((x :- mu) :^ 2) / n)
    need_pre = (max(abs(mu)) > 0.1) | (min(sd) < 0.5) | (max(sd) > 2.0)

    if (need_pre) {
        sd_safe = sd :* (sd :> 1e-12) :+ (sd :<= 1e-12)
        xs = (x :- mu) :/ sd_safe
        design_s = (J(n, 1, 1.0), xs)
        ipw_solve_logit_core(design_s, d, bs = ., iters = .)
        beta = J(k, 1, 0.0)
        beta[2::k] = bs[2::k] :/ sd_safe'
        beta[1] = bs[1] - mu * beta[2::k]
    }
    else {
        ipw_solve_logit_core(res.design, d, beta = ., iters = .)
    }

    eta = res.design * beta
    ipw_sigmoid_softplus(eta, probs = ., softp = .)
    resid = d :- probs
    grad = quadcross(res.design, resid)
    w_var = probs :* (1.0 :- probs)
    res.fisher = quadcross(res.design, w_var, res.design)

    // Polish in original coordinate space up to 3 Newton steps if needed
    if (max(abs(grad)) > 1e-11) {
        for (i = 1; i <= 3; i++) {
            step = ipw_spd_solve(res.fisher, grad, ok = .)
            if (!ok) break
            beta = beta + step
            eta = res.design * beta
            ipw_sigmoid_softplus(eta, probs = ., softp = .)
            resid = d :- probs
            grad = quadcross(res.design, resid)
            w_var = probs :* (1.0 :- probs)
            res.fisher = quadcross(res.design, w_var, res.design)
            iters = iters + 1
            if (max(abs(grad)) <= 1e-11 & max(abs(step)) <= 1e-12) break
        }
    }

    res.beta = beta
    res.eta = eta
    res.probs = probs
    res.cov_mle = ipw_spd_inv(res.fisher)
    meat = quadcross(res.design, resid :* resid, res.design)
    res.se_mle = sqrt(diagonal(res.cov_mle) :* (diagonal(res.cov_mle) :> 0))
    res.se_hc0 = sqrt(diagonal(res.cov_mle * meat * res.cov_mle) :* (diagonal(res.cov_mle * meat * res.cov_mle) :> 0))
    res.z_stats = beta :/ res.se_mle
    res.p_values = 2.0 * normal(-abs(res.z_stats))

    res.ll = quadsum(d :* eta :- softp)
    n1 = quadsum(d)
    n0 = n - n1
    p_bar = n1 / n
    res.null_ll = n1 * ln(p_bar) + n0 * ln(1.0 - p_bar)
    res.deviance = -2.0 * res.ll
    res.mcfadden_r2 = 1.0 - res.ll / res.null_ll
    res.aic = res.deviance + 2.0 * k
    res.bic = res.deviance + k * ln(n)
    res.brier = quadcross(resid, resid) / n
    res.roc_auc = ipw_roc_auc(d, probs)
    res.iterations = iters
    res.grad_inf_norm = max(abs(grad))
    return(res)
}

void jb_write_ps(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct PsResult scalar ps, real scalar comma)
{
    string scalar pad, p2, tail, c2
    real scalar i, k
    pad = " " * (2 * indent)
    p2 = " " * (2 * (indent + 1))
    tail = comma ? "," : ""
    k = rows(ps.beta)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "parameter_names", json_str_array(ps.param_names), 1)
    jb_kv_raw(jb, indent + 1, "coefficients", json_num_array(ps.beta), 1)
    jb_kv_raw(jb, indent + 1, "se_mle", json_num_array(ps.se_mle), 1)
    jb_kv_raw(jb, indent + 1, "se_hc0", json_num_array(ps.se_hc0), 1)
    jb_kv_raw(jb, indent + 1, "z_stats", json_num_array(ps.z_stats), 1)
    jb_kv_raw(jb, indent + 1, "p_values", json_num_array(ps.p_values), 1)

    jb_push(jb, p2 + json_esc("parameters") + ": [")
    for (i = 1; i <= k; i++) {
        c2 = (i < k) ? "," : ""
        jb_push(jb, p2 + "  {")
        jb_kv_raw(jb, indent + 3, "name", json_esc(ps.param_names[i]), 1)
        jb_kv_raw(jb, indent + 3, "coef", json_num(ps.beta[i]), 1)
        jb_kv_raw(jb, indent + 3, "se_mle", json_num(ps.se_mle[i]), 1)
        jb_kv_raw(jb, indent + 3, "se_hc0", json_num(ps.se_hc0[i]), 1)
        jb_kv_raw(jb, indent + 3, "z_stat", json_num(ps.z_stats[i]), 1)
        jb_kv_raw(jb, indent + 3, "p_value", json_num(ps.p_values[i]), 0)
        jb_push(jb, p2 + "  }" + c2)
    }
    jb_push(jb, p2 + "],")

    jb_kv_raw(jb, indent + 1, "log_likelihood", json_num(ps.ll), 1)
    jb_kv_raw(jb, indent + 1, "null_log_likelihood", json_num(ps.null_ll), 1)
    jb_kv_raw(jb, indent + 1, "deviance", json_num(ps.deviance), 1)
    jb_kv_raw(jb, indent + 1, "mcfadden_r2", json_num(ps.mcfadden_r2), 1)
    jb_kv_raw(jb, indent + 1, "aic", json_num(ps.aic), 1)
    jb_kv_raw(jb, indent + 1, "bic", json_num(ps.bic), 1)
    jb_kv_raw(jb, indent + 1, "brier_score", json_num(ps.brier), 1)
    jb_kv_raw(jb, indent + 1, "roc_auc", json_num(ps.roc_auc), 1)
    jb_kv_raw(jb, indent + 1, "iterations", json_int(ps.iterations), 1)
    jb_kv_raw(jb, indent + 1, "grad_inf_norm", json_num(ps.grad_inf_norm), 0)
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 2. Horvitz-Thompson & Hajek IPW (ATE, ATT, ATC, ATO)
// ---------------------------------------------------------------------------
struct IpwResult {
    string scalar estimand
    string scalar normalization
    real scalar mu1
    real scalar mu0
    real scalar estimate
    real scalar se_m_est
    real scalar se_fixed
    real scalar ess_treated
    real scalar ess_control
    real colvector w1
    real colvector w0
}

void ipw_compute_weights(real colvector d, real colvector e, string scalar estimand, real colvector w1, real colvector w0)
{
    if (estimand == "ate") {
        w1 = d :/ e
        w0 = (1.0 :- d) :/ (1.0 :- e)
    }
    else if (estimand == "att") {
        w1 = d
        w0 = (1.0 :- d) :* (e :/ (1.0 :- e))
    }
    else if (estimand == "atc") {
        w1 = d :* ((1.0 :- e) :/ e)
        w0 = 1.0 :- d
    }
    else {
        w1 = d :* (1.0 :- e)
        w0 = (1.0 :- d) :* e
    }
}

real colvector ipw_dw_deta(string scalar estimand, real scalar arm, real colvector w, real colvector e)
{
    if (estimand == "ate") {
        return(arm == 1 ? (-w :* (1.0 :- e)) : (w :* e))
    }
    if (estimand == "att") {
        return(arm == 1 ? J(rows(w), 1, 0.0) : w)
    }
    if (estimand == "atc") {
        return(arm == 1 ? -w : J(rows(w), 1, 0.0))
    }
    return(arm == 1 ? (-w :* e) : (w :* (1.0 :- e)))
}

struct IpwResult scalar ipw_estimate_ipw(real colvector y, real colvector d, struct PsResult scalar ps, string scalar estimand, string scalar normalization)
{
    struct IpwResult scalar res
    real scalar n, sum_w1, sum_w0, sum_w1_y, sum_w0_y, bar_w1, bar_w0, n1, n0, p_ret, q_ret, sum_h, theta_h, ok
    real colvector e, w1, w0, phi_no_ps, c1, c0, n_h_tau_beta, factor, h, dh_deta, u, phi_m_est

    n = rows(y)
    e = ps.probs
    ipw_compute_weights(d, e, estimand, w1 = ., w0 = .)
    sum_w1 = quadsum(w1)
    sum_w0 = quadsum(w0)
    sum_w1_y = quadcross(w1, y)
    sum_w0_y = quadcross(w0, y)

    if (normalization == "hajek") {
        res.mu1 = sum_w1_y / sum_w1
        res.mu0 = sum_w0_y / sum_w0
        res.estimate = res.mu1 - res.mu0
        bar_w1 = sum_w1 / n
        bar_w0 = sum_w0 / n
        phi_no_ps = w1 :* (y :- res.mu1) / bar_w1 :- w0 :* (y :- res.mu0) / bar_w0
        c1 = d :* ((y :- res.mu1) :* ipw_dw_deta(estimand, 1, w1, e) / bar_w1)
        c0 = (1.0 :- d) :* ((y :- res.mu0) :* ipw_dw_deta(estimand, 0, w0, e) / bar_w0)
        n_h_tau_beta = quadcross(ps.design, c1 :- c0)
    }
    else {
        if (estimand == "ate") {
            res.mu1 = sum_w1_y / n
            res.mu0 = sum_w0_y / n
            res.estimate = res.mu1 - res.mu0
            phi_no_ps = (w1 :- w0) :* y :- res.estimate
            factor = d :* (y :* ipw_dw_deta("ate", 1, w1, e)) :- (1.0 :- d) :* (y :* ipw_dw_deta("ate", 0, w0, e))
            n_h_tau_beta = quadcross(ps.design, factor)
        }
        else if (estimand == "att") {
            n1 = quadsum(d)
            p_ret = n1 / n
            res.mu1 = sum_w1_y / n1
            res.mu0 = sum_w0_y / n1
            res.estimate = res.mu1 - res.mu0
            phi_no_ps = (d :* (y :- res.estimate) :- w0 :* y) / p_ret
            factor = (1.0 :- d) :* (-(w0 :* y) / p_ret)
            n_h_tau_beta = quadcross(ps.design, factor)
        }
        else if (estimand == "atc") {
            n0 = quadsum(1.0 :- d)
            q_ret = n0 / n
            res.mu1 = sum_w1_y / n0
            res.mu0 = sum_w0_y / n0
            res.estimate = res.mu1 - res.mu0
            phi_no_ps = (w1 :* y :- (1.0 :- d) :* (y :+ res.estimate)) / q_ret
            factor = d :* (-(w1 :* y) / q_ret)
            n_h_tau_beta = quadcross(ps.design, factor)
        }
        else {
            h = e :* (1.0 :- e)
            sum_h = quadsum(h)
            theta_h = sum_h / n
            res.mu1 = sum_w1_y / sum_h
            res.mu0 = sum_w0_y / sum_h
            res.estimate = res.mu1 - res.mu0
            phi_no_ps = ((w1 :- w0) :* y :- h :* res.estimate) / theta_h
            dh_deta = h :* (1.0 :- 2.0 :* e)
            factor = (d :* (-w1 :* e :* y) :+ (1.0 :- d) :* (-w0 :* (1.0 :- e) :* y) :- res.estimate :* dh_deta) / theta_h
            n_h_tau_beta = quadcross(ps.design, factor)
        }
    }

    u = ipw_spd_solve(ps.fisher, n_h_tau_beta, ok = .)
    phi_m_est = phi_no_ps :+ (d :- e) :* (ps.design * u)
    res.estimand = estimand
    res.normalization = normalization
    res.se_m_est = sqrt(quadcross(phi_m_est, phi_m_est) / (n * n))
    res.se_fixed = sqrt(quadcross(phi_no_ps, phi_no_ps) / (n * n))
    res.ess_treated = ipw_kish_ess(select(w1, d :== 1))
    res.ess_control = ipw_kish_ess(select(w0, d :== 0))
    res.w1 = w1
    res.w0 = w0
    return(res)
}

void jb_write_ipw(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct IpwResult scalar r, real scalar comma)
{
    string scalar pad, tail
    struct InferSummary scalar inf_m, inf_f
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    inf_m = ipw_make_infer(r.estimate, r.se_m_est, 0.05)
    inf_f = ipw_make_infer(r.estimate, r.se_fixed, 0.05)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "estimand", json_esc(r.estimand), 1)
    jb_kv_raw(jb, indent + 1, "normalization", json_esc(r.normalization), 1)
    jb_kv_raw(jb, indent + 1, "mu1", json_num(r.mu1), 1)
    jb_kv_raw(jb, indent + 1, "mu0", json_num(r.mu0), 1)
    jb_kv_raw(jb, indent + 1, "estimate", json_num(r.estimate), 1)
    jb_kv_raw(jb, indent + 1, "se_m_est", json_num(r.se_m_est), 1)
    jb_kv_raw(jb, indent + 1, "se_fixed_weights", json_num(r.se_fixed), 1)
    jb_kv_raw(jb, indent + 1, "ci_lower", json_num(inf_m.ci_lower), 1)
    jb_kv_raw(jb, indent + 1, "ci_upper", json_num(inf_m.ci_upper), 1)
    jb_kv_raw(jb, indent + 1, "p_value", json_num(inf_m.p_value), 1)
    jb_write_infer(jb, indent + 1, "inference_m_est", inf_m, 1)
    jb_write_infer(jb, indent + 1, "inference_fixed", inf_f, 1)
    jb_kv_raw(jb, indent + 1, "ess_treated", json_num(r.ess_treated), 1)
    jb_kv_raw(jb, indent + 1, "ess_control", json_num(r.ess_control), 1)
    jb_kv_raw(jb, indent + 1, "n_trimmed", "0", 0)
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 3. Robins, Rotnitzky & Zhao (1994) Doubly Robust AIPW
// ---------------------------------------------------------------------------
struct AipwCache {
    real scalar has_g1
    real scalar has_g0
    real colvector g1
    real colvector g0
    real colvector m1
    real colvector m0
}

struct AipwResult {
    string scalar estimand
    real scalar mu1
    real scalar mu0
    real scalar estimate
    real scalar se_eif
    real scalar se_m_est
    real colvector gamma1
    real colvector gamma0
    real scalar has_g1
    real scalar has_g0
    real scalar ess_treated
    real scalar ess_control
}

struct AipwResult scalar ipw_estimate_aipw(
    real colvector y,
    real colvector d,
    struct PsResult scalar ps,
    string scalar estimand,
    real scalar normalize_weights,
    struct AipwCache scalar cache
)
{
    struct AipwResult scalar res
    real scalar n, need_m1, need_m0, n1, n0, p_ret, q_ret, sum_h, theta_h, sw1, sw0, bw1, bw0, r1_bar, r0_bar, m1_bar, m0_bar, tau_reg, d10_bar, d01_bar, ok
    real colvector e, w1, w0, t_idx, c_idx, m1, m0, r1, r0, h, g1_vec, g0_vec, eif, f_beta, f_g1, f_g0, dh_deta
    real colvector u_beta, u1, u0, phi_m
    real matrix des_t, des_c, info1, info0

    n = rows(y)
    e = ps.probs
    ipw_compute_weights(d, e, estimand, w1 = ., w0 = .)
    need_m1 = (estimand == "ate" | estimand == "atc" | estimand == "ato")
    need_m0 = (estimand == "ate" | estimand == "att" | estimand == "ato")
    t_idx = selectindex(d :== 1)
    c_idx = selectindex(d :== 0)
    n1 = rows(t_idx)
    n0 = rows(c_idx)
    des_t = ps.design[t_idx, .]
    des_c = ps.design[c_idx, .]

    m1 = J(n, 1, 0.0)
    m0 = J(n, 1, 0.0)
    res.has_g1 = 0
    res.has_g0 = 0

    if (need_m1) {
        if (!cache.has_g1) {
            cache.g1 = ipw_ols_qr(des_t, y[t_idx])
            cache.m1 = ps.design * cache.g1
            cache.has_g1 = 1
        }
        res.has_g1 = 1
        res.gamma1 = cache.g1
        m1 = cache.m1
    }
    if (need_m0) {
        if (!cache.has_g0) {
            cache.g0 = ipw_ols_qr(des_c, y[c_idx])
            cache.m0 = ps.design * cache.g0
            cache.has_g0 = 1
        }
        res.has_g0 = 1
        res.gamma0 = cache.g0
        m0 = cache.m0
    }

    r1 = y :- m1
    r0 = y :- m0
    p_ret = n1 / n
    q_ret = n0 / n
    h = e :* (1.0 :- e)
    sum_h = quadsum(h)
    theta_h = sum_h / n

    if (estimand == "ate") {
        if (!normalize_weights) {
            g1_vec = m1 :+ w1 :* r1
            g0_vec = m0 :+ w0 :* r0
            res.mu1 = quadsum(g1_vec) / n
            res.mu0 = quadsum(g0_vec) / n
            res.estimate = res.mu1 - res.mu0
            eif = g1_vec :- g0_vec :- res.estimate
            f_beta = d :* (-((1.0 :- e) :/ e) :* r1) :+ (1.0 :- d) :* (-(e :/ (1.0 :- e)) :* r0)
            f_g1 = 1.0 :- w1
            f_g0 = -(1.0 :- w0)
        }
        else {
            sw1 = quadsum(w1)
            sw0 = quadsum(w0)
            bw1 = sw1 / n
            bw0 = sw0 / n
            m1_bar = quadsum(m1) / n
            m0_bar = quadsum(m0) / n
            r1_bar = quadcross(w1, r1) / sw1
            r0_bar = quadcross(w0, r0) / sw0
            res.mu1 = m1_bar + r1_bar
            res.mu0 = m0_bar + r0_bar
            res.estimate = res.mu1 - res.mu0
            tau_reg = m1_bar - m0_bar
            eif = (m1 :- m0 :- tau_reg) :+ (w1 :* (r1 :- r1_bar)) / bw1 :- (w0 :* (r0 :- r0_bar)) / bw0
            f_beta = d :* (-((1.0 :- e) :/ e) :* (r1 :- r1_bar) / bw1) :+ (1.0 :- d) :* (-(e :/ (1.0 :- e)) :* (r0 :- r0_bar) / bw0)
            f_g1 = 1.0 :- w1 / bw1
            f_g0 = -(1.0 :- w0 / bw0)
        }
    }
    else if (estimand == "att") {
        res.mu1 = quadsum(y[t_idx]) / n1
        if (!normalize_weights) {
            res.mu0 = (quadsum(m0[t_idx]) + quadcross(w0, r0)) / n1
            res.estimate = res.mu1 - res.mu0
            eif = d :* ((y :- m0 :- res.estimate) / p_ret) :+ (1.0 :- d) :* (-(w0 :* r0) / p_ret)
            f_beta = (1.0 :- d) :* (-(e :/ (1.0 :- e)) :* r0 / p_ret)
            f_g1 = J(n, 1, 0.0)
            f_g0 = (w0 :- d) / p_ret
        }
        else {
            sw0 = quadsum(w0)
            bw0 = sw0 / n
            m0_bar = quadsum(m0[t_idx]) / n1
            r0_bar = quadcross(w0, r0) / sw0
            res.mu0 = m0_bar + r0_bar
            res.estimate = res.mu1 - res.mu0
            d10_bar = res.mu1 - m0_bar
            eif = d :* ((y :- m0 :- d10_bar) / p_ret) :+ (1.0 :- d) :* (-(w0 :* (r0 :- r0_bar)) / bw0)
            f_beta = (1.0 :- d) :* (-(e :/ (1.0 :- e)) :* (r0 :- r0_bar) / bw0)
            f_g1 = J(n, 1, 0.0)
            f_g0 = w0 / bw0 :- d / p_ret
        }
    }
    else if (estimand == "atc") {
        res.mu0 = quadsum(y[c_idx]) / n0
        if (!normalize_weights) {
            res.mu1 = (quadsum(m1[c_idx]) + quadcross(w1, r1)) / n0
            res.estimate = res.mu1 - res.mu0
            eif = d :* ((w1 :* r1) / q_ret) :+ (1.0 :- d) :* (-(y :- m1 :+ res.estimate) / q_ret)
            f_beta = d :* (-((1.0 :- e) :/ e) :* r1 / q_ret)
            f_g1 = ((1.0 :- d) :- w1) / q_ret
            f_g0 = J(n, 1, 0.0)
        }
        else {
            sw1 = quadsum(w1)
            bw1 = sw1 / n
            m1_bar = quadsum(m1[c_idx]) / n0
            r1_bar = quadcross(w1, r1) / sw1
            res.mu1 = m1_bar + r1_bar
            res.estimate = res.mu1 - res.mu0
            d01_bar = m1_bar - res.mu0
            eif = d :* ((w1 :* (r1 :- r1_bar)) / bw1) :+ (1.0 :- d) :* (-(y :- m1 :+ d01_bar) / q_ret)
            f_beta = d :* (-((1.0 :- e) :/ e) :* (r1 :- r1_bar) / bw1)
            f_g1 = (1.0 :- d) / q_ret :- w1 / bw1
            f_g0 = J(n, 1, 0.0)
        }
    }
    else {
        dh_deta = h :* (1.0 :- 2.0 :* e)
        if (!normalize_weights) {
            res.mu1 = (quadcross(h, m1) + quadcross(w1, r1)) / sum_h
            res.mu0 = (quadcross(h, m0) + quadcross(w0, r0)) / sum_h
            res.estimate = res.mu1 - res.mu0
            eif = (h :* (m1 :- m0 :- res.estimate) :+ w1 :* r1 :- w0 :* r0) / theta_h
            f_beta = (dh_deta :* (m1 :- m0 :- res.estimate) :+ d :* (-h :* r1) :+ (1.0 :- d) :* (-h :* r0)) / theta_h
            f_g1 = (h :- w1) / theta_h
            f_g0 = (-h :+ w0) / theta_h
        }
        else {
            sw1 = quadsum(w1)
            sw0 = quadsum(w0)
            bw1 = sw1 / n
            bw0 = sw0 / n
            m1_bar = quadcross(h, m1) / sum_h
            m0_bar = quadcross(h, m0) / sum_h
            r1_bar = quadcross(w1, r1) / sw1
            r0_bar = quadcross(w0, r0) / sw0
            res.mu1 = m1_bar + r1_bar
            res.mu0 = m0_bar + r0_bar
            res.estimate = res.mu1 - res.mu0
            tau_reg = m1_bar - m0_bar
            eif = h :* (m1 :- m0 :- tau_reg) / theta_h :+ (w1 :* (r1 :- r1_bar)) / bw1 :- (w0 :* (r0 :- r0_bar)) / bw0
            f_beta = dh_deta :* (m1 :- m0 :- tau_reg) / theta_h :+ d :* (-h :* (r1 :- r1_bar) / bw1) :+ (1.0 :- d) :* (-h :* (r0 :- r0_bar) / bw0)
            f_g1 = h / theta_h :- w1 / bw1
            f_g0 = -h / theta_h :+ w0 / bw0
        }
    }

    res.estimand = estimand
    res.se_eif = sqrt(quadcross(eif, eif) / (n * n))

    u_beta = ipw_spd_solve(ps.fisher, quadcross(ps.design, f_beta), ok = .)
    phi_m = eif :+ (d :- e) :* (ps.design * u_beta)
    if (need_m1) {
        info1 = quadcross(des_t, des_t)
        u1 = ipw_spd_solve(info1, quadcross(ps.design, f_g1), ok = .)
        phi_m = phi_m :+ d :* (r1 :* (ps.design * u1))
    }
    if (need_m0) {
        info0 = quadcross(des_c, des_c)
        u0 = ipw_spd_solve(info0, quadcross(ps.design, f_g0), ok = .)
        phi_m = phi_m :+ (1.0 :- d) :* (r0 :* (ps.design * u0))
    }
    res.se_m_est = sqrt(quadcross(phi_m, phi_m) / (n * n))
    res.ess_treated = ipw_kish_ess(w1[t_idx])
    res.ess_control = ipw_kish_ess(w0[c_idx])
    return(res)
}

void jb_write_aipw(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct AipwResult scalar r, real scalar comma)
{
    string scalar pad, tail
    struct InferSummary scalar inf_eif, inf_m
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    inf_eif = ipw_make_infer(r.estimate, r.se_eif, 0.05)
    inf_m = ipw_make_infer(r.estimate, r.se_m_est, 0.05)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "estimand", json_esc(r.estimand), 1)
    jb_kv_raw(jb, indent + 1, "mu1", json_num(r.mu1), 1)
    jb_kv_raw(jb, indent + 1, "mu0", json_num(r.mu0), 1)
    jb_kv_raw(jb, indent + 1, "estimate", json_num(r.estimate), 1)
    jb_kv_raw(jb, indent + 1, "se_eif", json_num(r.se_eif), 1)
    jb_kv_raw(jb, indent + 1, "se_m_est", json_num(r.se_m_est), 1)
    jb_kv_raw(jb, indent + 1, "ci_lower", json_num(inf_eif.ci_lower), 1)
    jb_kv_raw(jb, indent + 1, "ci_upper", json_num(inf_eif.ci_upper), 1)
    jb_kv_raw(jb, indent + 1, "p_value", json_num(inf_eif.p_value), 1)
    jb_write_infer(jb, indent + 1, "inference_eif", inf_eif, 1)
    jb_write_infer(jb, indent + 1, "inference_m_est", inf_m, 1)
    jb_kv_raw(jb, indent + 1, "gamma_treated", r.has_g1 ? json_num_array(r.gamma1) : "null", 1)
    jb_kv_raw(jb, indent + 1, "gamma_control", r.has_g0 ? json_num_array(r.gamma0) : "null", 1)
    jb_kv_raw(jb, indent + 1, "cross_fitted", "false", 1)
    jb_kv_raw(jb, indent + 1, "ess_treated", json_num(r.ess_treated), 1)
    jb_kv_raw(jb, indent + 1, "ess_control", json_num(r.ess_control), 0)
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 4. Hainmueller (2012) Entropy Balancing — Exact Dual Newton-Raphson
// ---------------------------------------------------------------------------
real matrix ipw_expand_moments(real matrix x, real scalar order)
{
    if (order == 1) return(x)
    if (order == 2) return((x, x :* x))
    return((x, x :* x, x :* x :* x))
}

real colvector ipw_independent_columns_qr(real matrix A, real scalar tol)
{
    real scalar n, p, rank, max_norm, thresh, k, j, norm_v
    real matrix Ac, R, q_mat, qk
    real rowvector p_piv
    real colvector tau, diag_r, col_norms, selected, v

    n = rows(A)
    p = cols(A)
    if (p == 0) return(J(0, 1, 0))
    Ac = A
    _hqrdp(Ac, tau = ., R = ., p_piv = .)
    diag_r = abs(diagonal(R))
    if (rows(diag_r) == 0 | max(diag_r) <= 0.0) return(J(0, 1, 0))
    rank = quadsum(diag_r :> tol * max(diag_r))
    if (rank == p) return((1::p))

    col_norms = sqrt(colsum(A :* A))'
    max_norm = max(col_norms)
    thresh = tol * max_norm
    selected = J(rank, 1, 0)
    q_mat = J(n, rank, 0.0)
    k = 0
    for (j = 1; j <= p; j++) {
        v = A[, j]
        if (k > 0) {
            qk = q_mat[, 1::k]
            v = v :- qk * quadcross(qk, v)
            v = v :- qk * quadcross(qk, v)
        }
        norm_v = sqrt(quadcross(v, v))
        if (norm_v > thresh & k < rank) {
            k = k + 1
            q_mat[, k] = v / norm_v
            selected[k] = j
            if (k == rank) break
        }
    }
    if (k < rank) {
        return(k > 0 ? selected[1::k] : J(0, 1, 0))
    }
    return(selected)
}

real scalar ipw_logsumexp(real colvector u)
{
    real scalar u_max
    u_max = max(u)
    return(u_max + ln(quadsum(exp(u :- u_max))))
}

struct DualResult {
    real scalar feasible
    string scalar err_msg
    real colvector dual_multipliers
    real scalar kl_div
    real scalar iterations
    real scalar max_std_imbal
    real scalar max_raw_imbal
    real scalar retained_constraints
    real scalar dropped_collinear
    real scalar ess
    real scalar weight_sum
    real scalar weight_min
    real scalar weight_max
    real scalar weight_l2
    real colvector weights
    real colvector retained_cols
}

struct DualResult scalar ipw_solve_entropy_dual(real matrix c_src, real rowvector target_m, real scalar tol, real scalar max_iter, real scalar collin_tol)
{
    struct DualResult scalar dr
    real scalar n_s, r_raw, j, diff, r, l_val, g_inf, iters, it, dir_deriv, alpha, c1, accepted, it_ls, l_cand, near_opt, g_cand
    real rowvector raw_means, raw_sds, scales, targets_ret, c_bar, c_bar_cand
    real colvector non_const, indep_local, retained, log_q, z_tilde, u, w, w_cand, delta, z_cand, u_cand
    real matrix centered_nc, c_tilde, c_diff, hess, L

    n_s = rows(c_src)
    r_raw = cols(c_src)
    raw_means = mean(c_src)
    raw_sds = sqrt(colsum((c_src :- raw_means) :^ 2) / n_s)

    non_const = J(0, 1, 0)
    for (j = 1; j <= r_raw; j++) {
        if (raw_sds[j] <= 1e-14 * (1.0 + abs(raw_means[j]))) {
            diff = abs(raw_means[j] - target_m[j])
            if (diff > max((tol, 1e-10)) * (1.0 + abs(target_m[j]))) {
                dr.feasible = 0
                dr.err_msg = sprintf("Convex hull infeasible on constant column %g", j)
                return(dr)
            }
        }
        else {
            non_const = non_const \ j
        }
    }

    centered_nc = (c_src[, non_const] :- raw_means[non_const]) :/ raw_sds[non_const]
    indep_local = ipw_independent_columns_qr(centered_nc, collin_tol)
    retained = non_const[indep_local]
    r = rows(retained)
    dr.dropped_collinear = r_raw - r
    dr.retained_constraints = r
    dr.retained_cols = retained

    scales = raw_sds[retained]
    targets_ret = target_m[retained]
    c_tilde = (c_src[, retained] :- targets_ret) :/ scales

    log_q = J(n_s, 1, -ln(n_s))
    z_tilde = J(r, 1, 0.0)
    u = log_q :- c_tilde * z_tilde
    l_val = ipw_logsumexp(u)
    w = exp(u :- l_val)
    c_bar = quadcross(w, c_tilde)
    g_inf = max(abs(c_bar))

    iters = 0
    if (g_inf > tol) {
        for (it = 1; it <= max_iter; it++) {
            iters = it
            c_diff = c_tilde :- c_bar
            hess = quadcross(c_diff, w, c_diff)
            hess = 0.5 * (hess + hess')
            L = cholesky(hess)
            if (hasmissing(L)) {
                dr.feasible = 0
                dr.err_msg = "Dual Hessian not positive definite (convex hull boundary)"
                return(dr)
            }
            delta = solveupper(L', solvelower(L, c_bar'))
            if (hasmissing(delta)) {
                dr.feasible = 0
                dr.err_msg = "Dual Newton solve failed"
                return(dr)
            }
            dir_deriv = -quadcross(c_bar', delta)
            if (missing(dir_deriv) | dir_deriv >= 0.0) {
                dr.feasible = 0
                dr.err_msg = "Entropy balancing non-descent direction"
                return(dr)
            }

            alpha = 1.0
            c1 = 1e-4
            accepted = 0
            near_opt = (abs(dir_deriv) <= 1e-10 * (1.0 + abs(l_val)))
            for (it_ls = 1; it_ls <= 45; it_ls++) {
                z_cand = z_tilde + alpha * delta
                u_cand = log_q :- c_tilde * z_cand
                l_cand = ipw_logsumexp(u_cand)
                if (!missing(l_cand)) {
                    if (l_cand <= l_val + c1 * alpha * dir_deriv) {
                        z_tilde = z_cand
                        u = u_cand
                        l_val = l_cand
                        w = exp(u :- l_val)
                        c_bar = quadcross(w, c_tilde)
                        g_inf = max(abs(c_bar))
                        accepted = 1
                        break
                    }
                    if (near_opt & l_cand <= l_val + 1e-12 * (1.0 + abs(l_val))) {
                        w_cand = exp(u_cand :- l_cand)
                        c_bar_cand = quadcross(w_cand, c_tilde)
                        g_cand = max(abs(c_bar_cand))
                        if (!missing(g_cand) & g_cand < g_inf) {
                            z_tilde = z_cand
                            u = u_cand
                            l_val = l_cand
                            w = w_cand
                            c_bar = c_bar_cand
                            g_inf = g_cand
                            accepted = 1
                            break
                        }
                    }
                }
                alpha = 0.5 * alpha
            }
            if (!accepted) {
                dr.feasible = 0
                dr.err_msg = "Entropy balancing line search failed"
                return(dr)
            }
            if (g_inf <= tol) break
            if (max(abs(z_tilde)) > 500.0 | (max(w) > 1.0 - 1e-12 & g_inf > tol)) {
                dr.feasible = 0
                dr.err_msg = "Convex hull infeasible (dual multiplier divergence)"
                return(dr)
            }
        }
    }

    dr.feasible = 1
    dr.err_msg = ""
    dr.dual_multipliers = z_tilde :/ scales'
    dr.kl_div = max((0.0, -quadcross(c_bar', z_tilde) - l_val))
    dr.iterations = iters
    dr.max_std_imbal = g_inf
    dr.max_raw_imbal = max(abs(quadcross(w, c_src) :- target_m))
    dr.ess = ipw_kish_ess(w)
    dr.weight_sum = quadsum(w)
    dr.weight_min = min(w)
    dr.weight_max = max(w)
    dr.weight_l2 = sqrt(quadcross(w, w))
    dr.weights = w
    return(dr)
}

real colvector ipw_zhao_percival_proj(
    real matrix moments_all,
    real colvector retained_cols,
    real colvector arm_idx,
    real colvector arm_weights,
    real colvector y,
    real scalar mu_arm
)
{
    real matrix c_ret_arm, design_arm
    real colvector y_c, sw, gamma
    c_ret_arm = moments_all[arm_idx, retained_cols]
    design_arm = (J(rows(arm_idx), 1, 1.0), c_ret_arm)
    y_c = y[arm_idx] :- mu_arm
    sw = sqrt(arm_weights)
    gamma = ipw_ols_qr(design_arm :* sw, y_c :* sw)
    return(gamma[1] :+ moments_all[, retained_cols] * gamma[2::rows(gamma)])
}

struct EbalResult {
    string scalar estimand
    real scalar feasible
    string scalar err_msg
    real scalar mu1
    real scalar mu0
    real scalar estimate
    real scalar se_m_est
    real scalar se_fixed
    real scalar ess_treated
    real scalar ess_control
    struct DualResult scalar control_dual
    real scalar has_c_dual
    struct DualResult scalar treated_dual
    real scalar has_t_dual
    real colvector w_treated
    real colvector w_control
}

struct EbalResult scalar ipw_estimate_ebal(real colvector y, real colvector d, real matrix x, string scalar estimand, real scalar moment_order)
{
    struct EbalResult scalar res
    real scalar n, n1, n0, p_hat, q_hat
    real colvector t_idx, c_idx, wt_arm, wc_arm, proj0, proj1, phi
    real rowvector target_m
    real matrix moments_all

    n = rows(y)
    t_idx = selectindex(d :== 1)
    c_idx = selectindex(d :== 0)
    n1 = rows(t_idx)
    n0 = rows(c_idx)
    p_hat = n1 / n
    q_hat = n0 / n

    moments_all = ipw_expand_moments(x, moment_order)
    res.estimand = estimand
    res.w_treated = J(n, 1, 0.0)
    res.w_control = J(n, 1, 0.0)
    res.has_c_dual = 0
    res.has_t_dual = 0

    if (estimand == "att") {
        wt_arm = J(n1, 1, 1.0 / n1)
        target_m = mean(moments_all[t_idx, .])
        res.control_dual = ipw_solve_entropy_dual(moments_all[c_idx, .], target_m, 1e-12, 200, 1e-11)
        if (!res.control_dual.feasible) {
            res.feasible = 0
            res.err_msg = res.control_dual.err_msg
            return(res)
        }
        res.has_c_dual = 1
        wc_arm = res.control_dual.weights
        res.w_treated[t_idx] = wt_arm
        res.w_control[c_idx] = wc_arm
        res.mu1 = quadcross(wt_arm, y[t_idx])
        res.mu0 = quadcross(wc_arm, y[c_idx])
        proj0 = ipw_zhao_percival_proj(moments_all, res.control_dual.retained_cols, c_idx, wc_arm, y, res.mu0)
        phi = d :* ((n1 :* res.w_treated) :* (y :- res.mu1 :- proj0) / p_hat) :+ (1.0 :- d) :* (-(n1 :* res.w_control) :* (y :- res.mu0 :- proj0) / p_hat)
    }
    else if (estimand == "ate") {
        target_m = mean(moments_all)
        res.treated_dual = ipw_solve_entropy_dual(moments_all[t_idx, .], target_m, 1e-12, 200, 1e-11)
        if (!res.treated_dual.feasible) {
            res.feasible = 0
            res.err_msg = res.treated_dual.err_msg
            return(res)
        }
        res.control_dual = ipw_solve_entropy_dual(moments_all[c_idx, .], target_m, 1e-12, 200, 1e-11)
        if (!res.control_dual.feasible) {
            res.feasible = 0
            res.err_msg = res.control_dual.err_msg
            return(res)
        }
        res.has_t_dual = 1
        res.has_c_dual = 1
        wt_arm = res.treated_dual.weights
        wc_arm = res.control_dual.weights
        res.w_treated[t_idx] = wt_arm
        res.w_control[c_idx] = wc_arm
        res.mu1 = quadcross(wt_arm, y[t_idx])
        res.mu0 = quadcross(wc_arm, y[c_idx])
        proj1 = ipw_zhao_percival_proj(moments_all, res.treated_dual.retained_cols, t_idx, wt_arm, y, res.mu1)
        proj0 = ipw_zhao_percival_proj(moments_all, res.control_dual.retained_cols, c_idx, wc_arm, y, res.mu0)
        phi = (proj1 :- proj0) :+ d :* ((n :* res.w_treated) :* (y :- res.mu1 :- proj1)) :+ (1.0 :- d) :* (-(n :* res.w_control) :* (y :- res.mu0 :- proj0))
    }
    else {
        wc_arm = J(n0, 1, 1.0 / n0)
        target_m = mean(moments_all[c_idx, .])
        res.treated_dual = ipw_solve_entropy_dual(moments_all[t_idx, .], target_m, 1e-12, 200, 1e-11)
        if (!res.treated_dual.feasible) {
            res.feasible = 0
            res.err_msg = res.treated_dual.err_msg
            return(res)
        }
        res.has_t_dual = 1
        wt_arm = res.treated_dual.weights
        res.w_treated[t_idx] = wt_arm
        res.w_control[c_idx] = wc_arm
        res.mu1 = quadcross(wt_arm, y[t_idx])
        res.mu0 = quadcross(wc_arm, y[c_idx])
        proj1 = ipw_zhao_percival_proj(moments_all, res.treated_dual.retained_cols, t_idx, wt_arm, y, res.mu1)
        phi = d :* ((n0 :* res.w_treated) :* (y :- res.mu1 :- proj1) / q_hat) :+ (1.0 :- d) :* (-(n0 :* res.w_control) :* (y :- res.mu0 :- proj1) / q_hat)
    }

    res.feasible = 1
    res.err_msg = ""
    res.estimate = res.mu1 - res.mu0
    res.se_m_est = sqrt(quadcross(phi, phi) / (n * n))
    res.se_fixed = sqrt(quadsum((wt_arm :* (y[t_idx] :- res.mu1)) :^ 2) + quadsum((wc_arm :* (y[c_idx] :- res.mu0)) :^ 2))
    res.ess_treated = ipw_kish_ess(wt_arm)
    res.ess_control = ipw_kish_ess(wc_arm)
    return(res)
}

void jb_write_dual(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct DualResult scalar d, real scalar include_head, real scalar comma)
{
    string scalar pad, tail
    real scalar nh
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "dual_multipliers", json_num_array(d.dual_multipliers), 1)
    jb_kv_raw(jb, indent + 1, "kl_divergence", json_num(d.kl_div), 1)
    jb_kv_raw(jb, indent + 1, "iterations", json_int(d.iterations), 1)
    jb_kv_raw(jb, indent + 1, "max_standardized_imbalance", json_num(d.max_std_imbal), 1)
    jb_kv_raw(jb, indent + 1, "max_raw_imbalance", json_num(d.max_raw_imbal), 1)
    jb_kv_raw(jb, indent + 1, "retained_constraints", json_int(d.retained_constraints), 1)
    jb_kv_raw(jb, indent + 1, "dropped_collinear_constraints", json_int(d.dropped_collinear), 1)
    jb_kv_raw(jb, indent + 1, "ess", json_num(d.ess), 1)
    jb_kv_raw(jb, indent + 1, "weight_sum", json_num(d.weight_sum), 1)
    jb_kv_raw(jb, indent + 1, "weight_min", json_num(d.weight_min), 1)
    jb_kv_raw(jb, indent + 1, "weight_max", json_num(d.weight_max), 1)
    jb_kv_raw(jb, indent + 1, "weight_l2_norm", json_num(d.weight_l2), include_head ? 1 : 0)
    if (include_head) {
        nh = min((20, rows(d.weights)))
        jb_kv_raw(jb, indent + 1, "weights_head", json_num_array(d.weights[1::nh]), 0)
    }
    jb_push(jb, pad + "}" + tail)
}

void jb_write_ebal(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct EbalResult scalar r, real scalar include_head, real scalar comma)
{
    string scalar pad, tail
    struct InferSummary scalar inf_m, inf_f
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    if (!r.feasible) {
        jb_kv_raw(jb, indent, key, json_esc("infeasible: " + r.err_msg), comma)
        return
    }
    inf_m = ipw_make_infer(r.estimate, r.se_m_est, 0.05)
    inf_f = ipw_make_infer(r.estimate, r.se_fixed, 0.05)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "estimand", json_esc(r.estimand), 1)
    jb_kv_raw(jb, indent + 1, "mu1", json_num(r.mu1), 1)
    jb_kv_raw(jb, indent + 1, "mu0", json_num(r.mu0), 1)
    jb_kv_raw(jb, indent + 1, "estimate", json_num(r.estimate), 1)
    jb_kv_raw(jb, indent + 1, "se_m_est", json_num(r.se_m_est), 1)
    jb_kv_raw(jb, indent + 1, "se_fixed_weights", json_num(r.se_fixed), 1)
    jb_kv_raw(jb, indent + 1, "ci_lower", json_num(inf_m.ci_lower), 1)
    jb_kv_raw(jb, indent + 1, "ci_upper", json_num(inf_m.ci_upper), 1)
    jb_kv_raw(jb, indent + 1, "p_value", json_num(inf_m.p_value), 1)
    jb_write_infer(jb, indent + 1, "inference_m_est", inf_m, 1)
    jb_write_infer(jb, indent + 1, "inference_fixed", inf_f, 1)
    jb_kv_raw(jb, indent + 1, "ess_treated", json_num(r.ess_treated), 1)
    jb_kv_raw(jb, indent + 1, "ess_control", json_num(r.ess_control), 1)
    if (r.has_c_dual) {
        jb_write_dual(jb, indent + 1, "control_dual", r.control_dual, include_head, 1)
    }
    else {
        jb_kv_raw(jb, indent + 1, "control_dual", "null", 1)
    }
    if (r.has_t_dual) {
        jb_write_dual(jb, indent + 1, "treated_dual", r.treated_dual, include_head, 0)
    }
    else {
        jb_kv_raw(jb, indent + 1, "treated_dual", "null", 0)
    }
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 5. Abadie & Imbens (2006 / 2011 / 2016) k-NN Matching (1D O(N log N) + MV)
// ---------------------------------------------------------------------------
struct MatchResult {
    string scalar estimand
    real scalar estimate
    real scalar estimate_uncorrected
    real scalar bias_correction
    real scalar se_pop
    real scalar se_samp
    real scalar se_ai_2016
    real scalar has_ai_2016
    real scalar n_matched_t
    real scalar n_matched_c
    real scalar dropped_units
    real scalar mean_dist
    real scalar max_dist
    real colvector w_treated
    real colvector w_control
}

// Binary search exact 1D k-NN with tie inclusion & optional self-exclusion.
// Stores CSR matches in `offsets` (nq+1) and `m_ids` / `m_dists`.
void ipw_knn_1d_csr(
    real colvector q_vals,
    real colvector c_vals,
    real colvector c_orig_idx,
    real scalar k,
    real colvector excl_orig_idx,
    real scalar has_excl,
    real scalar tie_tol,
    real colvector offsets,
    real colvector m_ids,
    real colvector m_dists
)
{
    real matrix M
    real colvector sv, si, out_i, out_d
    real scalar m, nq, qi, t, excl, lo, hi, mid, l, r, dl, dr, pick, cnt, d_k, thresh, cap, total_out

    m = rows(c_vals)
    nq = rows(q_vals)
    M = (c_vals, c_orig_idx)
    M = sort(M, (1, 2))
    sv = M[, 1]
    si = M[, 2]

    offsets = J(nq + 1, 1, 1)
    cap = max((nq * (k + 4), 1024))
    out_i = J(cap, 1, 0)
    out_d = J(cap, 1, 0.0)
    total_out = 0

    for (qi = 1; qi <= nq; qi++) {
        t = q_vals[qi]
        excl = has_excl ? excl_orig_idx[qi] : -1

        lo = 1
        hi = m + 1
        while (lo < hi) {
            mid = floor((lo + hi) / 2)
            if (sv[mid] < t) lo = mid + 1
            else hi = mid
        }

        l = lo - 1
        r = lo
        while (l >= 1) {
            if (si[l] == excl) l = l - 1
            else break
        }
        while (r <= m) {
            if (si[r] == excl) r = r + 1
            else break
        }

        cnt = 0
        d_k = 0.0
        while (cnt < k & (l >= 1 | r <= m)) {
            if (l >= 1 & r <= m) {
                dl = abs(t - sv[l])
                dr = abs(sv[r] - t)
                if (dl <= dr) {
                    pick = 1
                    d_k = dl
                }
                else {
                    pick = 2
                    d_k = dr
                }
            }
            else if (l >= 1) {
                pick = 1
                d_k = abs(t - sv[l])
            }
            else {
                pick = 2
                d_k = abs(sv[r] - t)
            }

            if (total_out >= cap) {
                out_i = out_i \ J(cap, 1, 0)
                out_d = out_d \ J(cap, 1, 0.0)
                cap = cap * 2
            }
            total_out = total_out + 1
            if (pick == 1) {
                out_i[total_out] = si[l]
                out_d[total_out] = d_k
                l = l - 1
                while (l >= 1) {
                    if (si[l] == excl) l = l - 1
                    else break
                }
            }
            else {
                out_i[total_out] = si[r]
                out_d[total_out] = d_k
                r = r + 1
                while (r <= m) {
                    if (si[r] == excl) r = r + 1
                    else break
                }
            }
            cnt = cnt + 1
        }

        thresh = d_k + tie_tol * (d_k > 1.0 ? d_k : 1.0)
        while (l >= 1) {
            dl = abs(t - sv[l])
            if (dl <= thresh) {
                if (total_out >= cap) {
                    out_i = out_i \ J(cap, 1, 0)
                    out_d = out_d \ J(cap, 1, 0.0)
                    cap = cap * 2
                }
                total_out = total_out + 1
                out_i[total_out] = si[l]
                out_d[total_out] = dl
                l = l - 1
                while (l >= 1) {
                    if (si[l] == excl) l = l - 1
                    else break
                }
            }
            else break
        }
        while (r <= m) {
            dr = abs(sv[r] - t)
            if (dr <= thresh) {
                if (total_out >= cap) {
                    out_i = out_i \ J(cap, 1, 0)
                    out_d = out_d \ J(cap, 1, 0.0)
                    cap = cap * 2
                }
                total_out = total_out + 1
                out_i[total_out] = si[r]
                out_d[total_out] = dr
                r = r + 1
                while (r <= m) {
                    if (si[r] == excl) r = r + 1
                    else break
                }
            }
            else break
        }
        offsets[qi + 1] = total_out + 1
    }
    m_ids = total_out > 0 ? out_i[1::total_out] : J(0, 1, 0)
    m_dists = total_out > 0 ? out_d[1::total_out] : J(0, 1, 0.0)
}

// Multivariate exact k-NN with tie inclusion & optional self-exclusion (when query == cand).
// Uses chunked BLAS squared-distance screening + exact Euclidean verification on candidates.
void ipw_knn_mv_csr(
    real matrix z_q,
    real matrix z_c,
    real colvector c_orig_idx,
    real scalar k,
    real scalar self_excl,
    real scalar tie_tol,
    real colvector offsets,
    real colvector m_ids,
    real colvector m_dists
)
{
    real scalar nq, nc, blk_sz, b0, b1, r_i, qi, cap, total_out
    real scalar kth_d2, dk_approx, dk, thresh, j, idx, n_cand, min1, pos1, m_val
    real colvector nq_sq, out_i, out_d, exact_d, exact_s, cand, d2_col, keep_idx
    real rowvector nc_sq, d2_row, slack
    real matrix z_ct, d2_blk, diff_c

    nq = rows(z_q)
    nc = rows(z_c)
    offsets = J(nq + 1, 1, 1)
    cap = max((nq * (k + 2), 1024))
    out_i = J(cap, 1, 0)
    out_d = J(cap, 1, 0.0)
    total_out = 0

    nq_sq = rowsum(z_q :* z_q)
    nc_sq = rowsum(z_c :* z_c)'
    z_ct = z_c'
    blk_sz = 256

    for (b0 = 1; b0 <= nq; b0 = b0 + blk_sz) {
        b1 = min((b0 + blk_sz - 1, nq))
        d2_blk = nq_sq[b0::b1] :+ nc_sq :- 2.0 * (z_q[b0::b1, .] * z_ct)
        for (r_i = 1; r_i <= (b1 - b0 + 1); r_i++) {
            qi = b0 + r_i - 1
            d2_row = d2_blk[r_i, .]
            if (self_excl) {
                d2_row[qi] = maxdouble()
            }
            if (k == 1) {
                kth_d2 = min(d2_row)
            }
            else if (k == 2) {
                min1 = min(d2_row)
                pos1 = selectindex(d2_row :== min1)[1]
                d2_row[pos1] = maxdouble()
                kth_d2 = min(d2_row)
                d2_row[pos1] = min1
            }
            else {
                d2_col = sort(d2_row', 1)
                kth_d2 = d2_col[k]
            }
            dk_approx = sqrt(max((0.0, kth_d2)))
            slack = 1e-10 * (nq_sq[qi] :+ nc_sq) :+ 1e-10 :+ 4.0 * tie_tol * (max((dk_approx, 1.0)) ^ 2)
            cand = selectindex(d2_row :<= (kth_d2 :+ slack))'
            n_cand = rows(cand)
            diff_c = z_c[cand, .] :- z_q[qi, .]
            exact_d = sqrt(rowsum(diff_c :* diff_c))
            if (n_cand == 1) {
                dk = exact_d[1]
            }
            else if (k == 1) {
                dk = min(exact_d)
            }
            else {
                exact_s = sort(exact_d, 1)
                dk = exact_s[k]
            }
            thresh = dk + tie_tol * (dk > 1.0 ? dk : 1.0)
            keep_idx = selectindex(exact_d :<= thresh)
            for (j = 1; j <= rows(keep_idx); j++) {
                m_val = keep_idx[j]
                idx = c_orig_idx[cand[m_val]]
                if (total_out >= cap) {
                    out_i = out_i \ J(cap, 1, 0)
                    out_d = out_d \ J(cap, 1, 0.0)
                    cap = cap * 2
                }
                total_out = total_out + 1
                out_i[total_out] = idx
                out_d[total_out] = exact_d[m_val]
            }
            offsets[qi + 1] = total_out + 1
        }
    }
    m_ids = total_out > 0 ? out_i[1::total_out] : J(0, 1, 0)
    m_dists = total_out > 0 ? out_d[1::total_out] : J(0, 1, 0.0)
}

struct MatchResult scalar ipw_estimate_matching(
    real colvector y,
    real colvector d,
    real matrix x,
    struct PsResult scalar ps,
    real scalar has_ps,
    string scalar estimand,
    string scalar metric,
    real scalar n_matches,
    real scalar var_matches,
    string scalar bias_adjust
)
{
    struct MatchResult scalar res
    real scalar n, n1, n0, is_1d, tie_tol, dist_sum, pair_count, max_dist
    real scalar qi, s0, s1, mf, inv_m, inv_m2, s_y, u_idx, jj, lj, est_u, est_f, var_pop, var_samp
    real scalar j_cov_t, j_cov_c, p_ret, q_ret, q_form, q1, q2, ok
    real rowvector sd_row
    real matrix cov, L, z, dc, dt, local_cov, xx
    real colvector t_idx, c_idx, e, off_t, ids_t, dst_t, off_c, ids_c, dst_c
    real colvector off_wt, ids_wt, dst_wt, off_wc, ids_wc, dst_wc
    real colvector match_counts, match_counts_sq, tau_uncorr, tau_i, cond_var, g0, g1, gamma0, gamma1, xg
    real colvector km_c, km_t, km2_c, km2_t, wts, c_vec, c1, c2, c_tot, c_tau, ec, et, om, all_ids, yy

    n = rows(y)
    t_idx = selectindex(d :== 1)
    c_idx = selectindex(d :== 0)
    n1 = rows(t_idx)
    n0 = rows(c_idx)
    tie_tol = 1e-12

    is_1d = 0
    if (metric == "mahalanobis") {
        cov = quadvariance(x)
        L = cholesky(cov)
        z = solvelower(L, x')'
    }
    else if (metric == "ivariance") {
        sd_row = sqrt(diagonal(quadvariance(x)))'
        z = x :/ sd_row
    }
    else if (metric == "euclidean") {
        z = x
    }
    else {
        e = ps.probs
        z = e
        is_1d = 1
    }

    if (estimand == "ate" | estimand == "att") {
        if (is_1d) {
            ipw_knn_1d_csr(z[t_idx], z[c_idx], c_idx, n_matches, J(0,1,0), 0, tie_tol, off_t = ., ids_t = ., dst_t = .)
        }
        else {
            ipw_knn_mv_csr(z[t_idx, .], z[c_idx, .], c_idx, n_matches, 0, tie_tol, off_t = ., ids_t = ., dst_t = .)
        }
    }
    if (estimand == "ate" | estimand == "atc") {
        if (is_1d) {
            ipw_knn_1d_csr(z[c_idx], z[t_idx], t_idx, n_matches, J(0,1,0), 0, tie_tol, off_c = ., ids_c = ., dst_c = .)
        }
        else {
            ipw_knn_mv_csr(z[c_idx, .], z[t_idx, .], t_idx, n_matches, 0, tie_tol, off_c = ., ids_c = ., dst_c = .)
        }
    }

    match_counts = J(n, 1, 0.0)
    match_counts_sq = J(n, 1, 0.0)
    tau_uncorr = J(n, 1, 0.0)
    dist_sum = 0.0
    pair_count = 0
    max_dist = 0.0

    if (estimand == "ate" | estimand == "att") {
        for (qi = 1; qi <= n1; qi++) {
            u_idx = t_idx[qi]
            s0 = off_t[qi]
            s1 = off_t[qi + 1] - 1
            mf = s1 - s0 + 1
            inv_m = 1.0 / mf
            inv_m2 = inv_m * inv_m
            s_y = 0.0
            for (jj = s0; jj <= s1; jj++) {
                match_counts[ids_t[jj]] = match_counts[ids_t[jj]] + inv_m
                match_counts_sq[ids_t[jj]] = match_counts_sq[ids_t[jj]] + inv_m2
                dist_sum = dist_sum + dst_t[jj]
                pair_count = pair_count + 1
                if (dst_t[jj] > max_dist) max_dist = dst_t[jj]
                s_y = s_y + y[ids_t[jj]]
            }
            tau_uncorr[u_idx] = y[u_idx] - s_y * inv_m
        }
    }
    if (estimand == "ate" | estimand == "atc") {
        for (qi = 1; qi <= n0; qi++) {
            u_idx = c_idx[qi]
            s0 = off_c[qi]
            s1 = off_c[qi + 1] - 1
            mf = s1 - s0 + 1
            inv_m = 1.0 / mf
            inv_m2 = inv_m * inv_m
            s_y = 0.0
            for (jj = s0; jj <= s1; jj++) {
                match_counts[ids_c[jj]] = match_counts[ids_c[jj]] + inv_m
                match_counts_sq[ids_c[jj]] = match_counts_sq[ids_c[jj]] + inv_m2
                dist_sum = dist_sum + dst_c[jj]
                pair_count = pair_count + 1
                if (dst_c[jj] > max_dist) max_dist = dst_c[jj]
                s_y = s_y + y[ids_c[jj]]
            }
            tau_uncorr[u_idx] = s_y * inv_m - y[u_idx]
        }
    }

    if (estimand == "ate") est_u = quadsum(tau_uncorr) / n
    else if (estimand == "att") est_u = quadsum(tau_uncorr[t_idx]) / n1
    else est_u = quadsum(tau_uncorr[c_idx]) / n0

    tau_i = tau_uncorr
    if (bias_adjust == "none") {
        est_f = est_u
    }
    else {
        if (estimand == "ate" | estimand == "att") {
            dc = (J(n0, 1, 1.0), x[c_idx, .])
            gamma0 = ipw_ols_qr(dc, y[c_idx])
            g0 = gamma0[2::rows(gamma0)]
            xg = x * g0
            for (qi = 1; qi <= n1; qi++) {
                u_idx = t_idx[qi]
                s0 = off_t[qi]
                s1 = off_t[qi + 1] - 1
                mf = s1 - s0 + 1
                s_y = 0.0
                for (jj = s0; jj <= s1; jj++) {
                    s_y = s_y + (y[ids_t[jj]] + (xg[u_idx] - xg[ids_t[jj]]))
                }
                tau_i[u_idx] = y[u_idx] - s_y / mf
            }
        }
        if (estimand == "ate" | estimand == "atc") {
            dt = (J(n1, 1, 1.0), x[t_idx, .])
            gamma1 = ipw_ols_qr(dt, y[t_idx])
            g1 = gamma1[2::rows(gamma1)]
            xg = x * g1
            for (qi = 1; qi <= n0; qi++) {
                u_idx = c_idx[qi]
                s0 = off_c[qi]
                s1 = off_c[qi + 1] - 1
                mf = s1 - s0 + 1
                s_y = 0.0
                for (jj = s0; jj <= s1; jj++) {
                    s_y = s_y + (y[ids_c[jj]] + (xg[u_idx] - xg[ids_c[jj]]))
                }
                tau_i[u_idx] = s_y / mf - y[u_idx]
            }
        }
        if (estimand == "ate") est_f = quadsum(tau_i) / n
        else if (estimand == "att") est_f = quadsum(tau_i[t_idx]) / n1
        else est_f = quadsum(tau_i[c_idx]) / n0
    }

    // Within-arm conditional outcome variances J = var_matches
    cond_var = J(n, 1, 0.0)
    if (is_1d) {
        ipw_knn_1d_csr(z[t_idx], z[t_idx], t_idx, var_matches, t_idx, 1, tie_tol, off_wt = ., ids_wt = ., dst_wt = .)
        ipw_knn_1d_csr(z[c_idx], z[c_idx], c_idx, var_matches, c_idx, 1, tie_tol, off_wc = ., ids_wc = ., dst_wc = .)
    }
    else {
        ipw_knn_mv_csr(z[t_idx, .], z[t_idx, .], t_idx, var_matches, 1, tie_tol, off_wt = ., ids_wt = ., dst_wt = .)
        ipw_knn_mv_csr(z[c_idx, .], z[c_idx, .], c_idx, var_matches, 1, tie_tol, off_wc = ., ids_wc = ., dst_wc = .)
    }
    for (qi = 1; qi <= n1; qi++) {
        u_idx = t_idx[qi]
        s0 = off_wt[qi]
        s1 = off_wt[qi + 1] - 1
        lj = s1 - s0 + 1
        s_y = quadsum(y[ids_wt[s0::s1]]) / lj
        cond_var[u_idx] = (lj / (lj + 1.0)) * ((y[u_idx] - s_y) ^ 2)
    }
    for (qi = 1; qi <= n0; qi++) {
        u_idx = c_idx[qi]
        s0 = off_wc[qi]
        s1 = off_wc[qi + 1] - 1
        lj = s1 - s0 + 1
        s_y = quadsum(y[ids_wc[s0::s1]]) / lj
        cond_var[u_idx] = (lj / (lj + 1.0)) * ((y[u_idx] - s_y) ^ 2)
    }

    res.w_treated = J(n, 1, 0.0)
    res.w_control = J(n, 1, 0.0)
    if (estimand == "ate") {
        var_pop = quadsum((tau_i :- est_f) :^ 2 :+ (match_counts :* match_counts :+ 2.0 :* match_counts :- match_counts_sq) :* cond_var) / (n * n)
        var_samp = quadsum(((1.0 :+ match_counts) :^ 2) :* cond_var) / (n * n)
        res.w_treated[t_idx] = 1.0 :+ match_counts[t_idx]
        res.w_control[c_idx] = 1.0 :+ match_counts[c_idx]
        res.n_matched_t = n1
        res.n_matched_c = n0
    }
    else if (estimand == "att") {
        km_c = match_counts[c_idx]
        km2_c = match_counts_sq[c_idx]
        var_pop = (quadsum((tau_i[t_idx] :- est_f) :^ 2) + quadsum((km_c :* km_c :- km2_c) :* cond_var[c_idx])) / (n1 * n1)
        var_samp = (quadsum(cond_var[t_idx]) + quadsum((km_c :* km_c) :* cond_var[c_idx])) / (n1 * n1)
        res.w_treated[t_idx] = J(n1, 1, 1.0)
        res.w_control[c_idx] = km_c
        res.n_matched_t = n1
        res.n_matched_c = quadsum(km_c :> 0.0)
    }
    else {
        km_t = match_counts[t_idx]
        km2_t = match_counts_sq[t_idx]
        var_pop = (quadsum((tau_i[c_idx] :- est_f) :^ 2) + quadsum((km_t :* km_t :- km2_t) :* cond_var[t_idx])) / (n0 * n0)
        var_samp = (quadsum(cond_var[c_idx]) + quadsum((km_t :* km_t) :* cond_var[t_idx])) / (n0 * n0)
        res.w_treated[t_idx] = km_t
        res.w_control[c_idx] = J(n0, 1, 1.0)
        res.n_matched_t = quadsum(km_t :> 0.0)
        res.n_matched_c = n0
    }

    res.se_pop = sqrt(max((0.0, var_pop)))
    res.se_samp = sqrt(max((0.0, var_samp)))
    res.has_ai_2016 = 0
    res.se_ai_2016 = .

    if (is_1d & has_ps) {
        j_cov_t = min((max((var_matches, 2)), n1 - 1))
        j_cov_c = min((max((var_matches, 2)), n0 - 1))
        local_cov = J(n, cols(ps.design), 0.0)
        if (estimand == "ate" | estimand == "atc") {
            if (j_cov_t != var_matches) {
                ipw_knn_1d_csr(z[t_idx], z[t_idx], t_idx, j_cov_t, t_idx, 1, tie_tol, off_wt = ., ids_wt = ., dst_wt = .)
            }
            for (qi = 1; qi <= n1; qi++) {
                u_idx = t_idx[qi]
                s0 = off_wt[qi]
                s1 = off_wt[qi + 1] - 1
                all_ids = u_idx \ ids_wt[s0::s1]
                yy = y[all_ids] :- mean(y[all_ids])
                xx = ps.design[all_ids, .] :- mean(ps.design[all_ids, .])
                local_cov[u_idx, .] = quadcross(yy, xx) / (rows(all_ids) - 1.0)
            }
        }
        if (estimand == "ate" | estimand == "att") {
            if (j_cov_c != var_matches) {
                ipw_knn_1d_csr(z[c_idx], z[c_idx], c_idx, j_cov_c, c_idx, 1, tie_tol, off_wc = ., ids_wc = ., dst_wc = .)
            }
            for (qi = 1; qi <= n0; qi++) {
                u_idx = c_idx[qi]
                s0 = off_wc[qi]
                s1 = off_wc[qi + 1] - 1
                all_ids = u_idx \ ids_wc[s0::s1]
                yy = y[all_ids] :- mean(y[all_ids])
                xx = ps.design[all_ids, .] :- mean(ps.design[all_ids, .])
                local_cov[u_idx, .] = quadcross(yy, xx) / (rows(all_ids) - 1.0)
            }
        }
        if (estimand == "ate") {
            wts = d :* ((1.0 :- ps.probs) :/ ps.probs) :+ (1.0 :- d) :* (ps.probs :/ (1.0 :- ps.probs))
            c_vec = quadcross(local_cov, wts) / n
            q_form = quadcross(c_vec, ipw_spd_solve(ps.fisher, c_vec, ok = .))
            res.se_ai_2016 = sqrt(max((0.0, var_pop - q_form)))
        }
        else if (estimand == "att") {
            p_ret = n1 / n
            ec = ps.probs[c_idx]
            c2 = quadcross(ps.design[t_idx, .], (tau_i[t_idx] :- est_f) :* (1.0 :- ps.probs[t_idx])) / n
            c1 = quadcross(local_cov[c_idx, .], ec) / n
            c_tot = c2 + quadcross(local_cov[c_idx, .], (ec :* ec) :/ (1.0 :- ec)) / n
            c_tau = c2 - c1
            q1 = quadcross(c_tot, ipw_spd_solve(ps.fisher, c_tot, ok = .))
            q2 = quadcross(c_tau, ipw_spd_solve(ps.fisher, c_tau, ok = .))
            res.se_ai_2016 = sqrt(max((0.0, var_pop - q1 / (p_ret * p_ret) + q2 / (p_ret * p_ret))))
        }
        else {
            q_ret = n0 / n
            et = ps.probs[t_idx]
            om = 1.0 :- et
            c2 = quadcross(ps.design[c_idx, .], (tau_i[c_idx] :- est_f) :* ps.probs[c_idx]) / n
            c1 = quadcross(local_cov[t_idx, .], om) / n
            c_tot = c2 - quadcross(local_cov[t_idx, .], (om :* om) :/ et) / n
            c_tau = c2 + c1
            q1 = quadcross(c_tot, ipw_spd_solve(ps.fisher, c_tot, ok = .))
            q2 = quadcross(c_tau, ipw_spd_solve(ps.fisher, c_tau, ok = .))
            res.se_ai_2016 = sqrt(max((0.0, var_pop - q1 / (q_ret * q_ret) + q2 / (q_ret * q_ret))))
        }
        res.has_ai_2016 = 1
    }

    res.estimand = estimand
    res.estimate = est_f
    res.estimate_uncorrected = est_u
    res.bias_correction = est_u - est_f
    res.dropped_units = 0
    res.mean_dist = dist_sum / pair_count
    res.max_dist = max_dist
    return(res)
}

void jb_write_matching(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct MatchResult scalar r, real scalar comma)
{
    string scalar pad, tail
    struct InferSummary scalar inf_pop, inf_samp
    pad = " " * (2 * indent)
    tail = comma ? "," : ""
    inf_pop = ipw_make_infer(r.estimate, r.se_pop, 0.05)
    inf_samp = ipw_make_infer(r.estimate, r.se_samp, 0.05)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "estimand", json_esc(r.estimand), 1)
    jb_kv_raw(jb, indent + 1, "estimate", json_num(r.estimate), 1)
    jb_kv_raw(jb, indent + 1, "estimate_uncorrected", json_num(r.estimate_uncorrected), 1)
    jb_kv_raw(jb, indent + 1, "bias_correction", json_num(r.bias_correction), 1)
    jb_kv_raw(jb, indent + 1, "se_ai_population", json_num(r.se_pop), 1)
    jb_kv_raw(jb, indent + 1, "se_ai_sample", json_num(r.se_samp), 1)
    jb_kv_raw(jb, indent + 1, "se_ai_2016_ps", r.has_ai_2016 ? json_num(r.se_ai_2016) : "null", 1)
    jb_write_infer(jb, indent + 1, "inference_population", inf_pop, 1)
    jb_write_infer(jb, indent + 1, "inference_sample", inf_samp, 1)
    jb_kv_raw(jb, indent + 1, "n_matched_treated", json_int(r.n_matched_t), 1)
    jb_kv_raw(jb, indent + 1, "n_matched_control", json_int(r.n_matched_c), 1)
    jb_kv_raw(jb, indent + 1, "dropped_units", json_int(r.dropped_units), 1)
    jb_kv_raw(jb, indent + 1, "mean_match_distance", json_num(r.mean_dist), 1)
    jb_kv_raw(jb, indent + 1, "max_match_distance", json_num(r.max_dist), 0)
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 6. Pre/Post Balance Diagnostics (SMD, VR, Tie-Exact Weighted KS, ESS)
// ---------------------------------------------------------------------------
struct BalResult {
    real scalar max_abs_smd_pre
    real scalar max_abs_smd_post
    real scalar mean_abs_smd_pre
    real scalar mean_abs_smd_post
    real scalar share_below_pre
    real scalar share_below_post
    real scalar ess_treated
    real scalar ess_control
    string colvector cov_names
    real matrix metrics
}

void ipw_weighted_mean_var(real colvector v, real colvector w_norm, real scalar sum_w_sq, real scalar mu, real scalar var)
{
    real scalar denom
    real colvector diff
    mu = quadcross(w_norm, v)
    denom = 1.0 - sum_w_sq
    if (denom <= 1e-15) {
        var = 0.0
        return
    }
    diff = v :- mu
    var = max((0.0, quadcross(w_norm, diff :* diff) / denom))
}

void ipw_ks_pre_post(
    real colvector xt,
    real colvector wt_norm,
    real colvector xc,
    real colvector wc_norm,
    real scalar ks_pre,
    real scalar ks_post
)
{
    real scalar n1, n0, n
    real matrix M
    real colvector xs, is_t, w1_s, w0_s, cdf1_pre, cdf0_pre, cdf1_post, cdf0_post, knot_end

    n1 = rows(xt)
    n0 = rows(xc)
    n = n1 + n0
    M = ((xt \ xc), (J(n1, 1, 1.0) \ J(n0, 1, 0.0)), (wt_norm \ J(n0, 1, 0.0)), (J(n1, 1, 0.0) \ wc_norm))
    M = sort(M, 1)
    xs = M[, 1]
    is_t = M[, 2]
    w1_s = M[, 3]
    w0_s = M[, 4]

    cdf1_pre = runningsum(is_t) / n1
    cdf0_pre = runningsum(1.0 :- is_t) / n0
    cdf1_post = runningsum(w1_s)
    cdf0_post = runningsum(w0_s)

    knot_end = (xs[1::(n - 1)] :!= xs[2::n]) \ 1.0
    ks_pre = min((max((max(abs(select(cdf1_pre :- cdf0_pre, knot_end))), 0.0)), 1.0))
    ks_post = min((max((max(abs(select(cdf1_post :- cdf0_post, knot_end))), 0.0)), 1.0))
}

struct BalResult scalar ipw_compute_balance(
    real matrix x,
    real colvector d,
    string colvector feat_names,
    real colvector w_treated,
    real colvector w_control,
    string scalar denom_mode
)
{
    struct BalResult scalar res
    real scalar n1, n0, p, j, sum_wt_sq, sum_wc_sq, m1_pre, m0_pre, v1_pre, v0_pre, m1_post, v1_post, m0_post, v0_post
    real scalar denom, smd_pre, smd_post, vr_pre, vr_post, ks_pre, ks_post
    real colvector t_idx, c_idx, wt_raw, wc_raw, wt_norm, wc_norm, xt, xc, ord
    real matrix raw_mat, sort_key

    t_idx = selectindex(d :== 1)
    c_idx = selectindex(d :== 0)
    n1 = rows(t_idx)
    n0 = rows(c_idx)
    p = cols(x)
    wt_raw = w_treated[t_idx]
    wc_raw = w_control[c_idx]
    wt_norm = wt_raw / quadsum(wt_raw)
    wc_norm = wc_raw / quadsum(wc_raw)
    sum_wt_sq = quadcross(wt_norm, wt_norm)
    sum_wc_sq = quadcross(wc_norm, wc_norm)

    raw_mat = J(p, 12, 0.0)
    for (j = 1; j <= p; j++) {
        xt = x[t_idx, j]
        xc = x[c_idx, j]
        m1_pre = quadsum(xt) / n1
        m0_pre = quadsum(xc) / n0
        v1_pre = quadcross(xt :- m1_pre, xt :- m1_pre) / (n1 - 1.0)
        v0_pre = quadcross(xc :- m0_pre, xc :- m0_pre) / (n0 - 1.0)

        ipw_weighted_mean_var(xt, wt_norm, sum_wt_sq, m1_post = ., v1_post = .)
        ipw_weighted_mean_var(xc, wc_norm, sum_wc_sq, m0_post = ., v0_post = .)

        if (denom_mode == "pooled") denom = sqrt(max((0.0, 0.5 * (v1_pre + v0_pre))))
        else if (denom_mode == "treated") denom = sqrt(max((0.0, v1_pre)))
        else denom = sqrt(max((0.0, v0_pre)))

        smd_pre = denom > 0.0 ? (m1_pre - m0_pre) / denom : (m1_pre == m0_pre ? 0.0 : .)
        smd_post = denom > 0.0 ? (m1_post - m0_post) / denom : (m1_post == m0_post ? 0.0 : .)
        vr_pre = v0_pre > 0.0 ? v1_pre / v0_pre : (v1_pre == 0.0 ? 1.0 : .)
        vr_post = v0_post > 0.0 ? v1_post / v0_post : (v1_post == 0.0 ? 1.0 : .)
        ipw_ks_pre_post(xt, wt_norm, xc, wc_norm, ks_pre = ., ks_post = .)

        raw_mat[j, 1] = m1_pre
        raw_mat[j, 2] = m0_pre
        raw_mat[j, 3] = m1_post
        raw_mat[j, 4] = m0_post
        raw_mat[j, 5] = smd_pre
        raw_mat[j, 6] = smd_post
        raw_mat[j, 7] = abs(smd_pre)
        raw_mat[j, 8] = abs(smd_post)
        raw_mat[j, 9] = vr_pre
        raw_mat[j, 10] = vr_post
        raw_mat[j, 11] = ks_pre
        raw_mat[j, 12] = ks_post
    }

    sort_key = (raw_mat[, 7], (1::p))
    ord = order(sort_key, (-1, 2))
    res.cov_names = feat_names[ord]
    res.metrics = raw_mat[ord, .]
    res.max_abs_smd_pre = max(raw_mat[, 7])
    res.max_abs_smd_post = max(raw_mat[, 8])
    res.mean_abs_smd_pre = quadsum(raw_mat[, 7]) / p
    res.mean_abs_smd_post = quadsum(raw_mat[, 8]) / p
    res.share_below_pre = quadsum(raw_mat[, 7] :< 0.10) / p
    res.share_below_post = quadsum(raw_mat[, 8] :< 0.10) / p
    res.ess_treated = ipw_kish_ess(wt_raw)
    res.ess_control = ipw_kish_ess(wc_raw)
    return(res)
}

void jb_write_balance(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct BalResult scalar b, real scalar comma)
{
    string scalar pad, p2, tail, c2
    real scalar j, p
    pad = " " * (2 * indent)
    p2 = " " * (2 * (indent + 1))
    tail = comma ? "," : ""
    p = rows(b.cov_names)

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "max_abs_smd_pre", json_num(b.max_abs_smd_pre), 1)
    jb_kv_raw(jb, indent + 1, "max_abs_smd_post", json_num(b.max_abs_smd_post), 1)
    jb_kv_raw(jb, indent + 1, "mean_abs_smd_pre", json_num(b.mean_abs_smd_pre), 1)
    jb_kv_raw(jb, indent + 1, "mean_abs_smd_post", json_num(b.mean_abs_smd_post), 1)
    jb_kv_raw(jb, indent + 1, "share_below_0_10_pre", json_num(b.share_below_pre), 1)
    jb_kv_raw(jb, indent + 1, "share_below_0_10_post", json_num(b.share_below_post), 1)
    jb_kv_raw(jb, indent + 1, "ess_treated", json_num(b.ess_treated), 1)
    jb_kv_raw(jb, indent + 1, "ess_control", json_num(b.ess_control), 1)
    jb_push(jb, p2 + json_esc("covariates") + ": [")
    for (j = 1; j <= p; j++) {
        c2 = (j < p) ? "," : ""
        jb_push(jb, p2 + "  {")
        jb_kv_raw(jb, indent + 3, "name", json_esc(b.cov_names[j]), 1)
        jb_kv_raw(jb, indent + 3, "mean_treated_pre", json_num(b.metrics[j, 1]), 1)
        jb_kv_raw(jb, indent + 3, "mean_control_pre", json_num(b.metrics[j, 2]), 1)
        jb_kv_raw(jb, indent + 3, "mean_treated_post", json_num(b.metrics[j, 3]), 1)
        jb_kv_raw(jb, indent + 3, "mean_control_post", json_num(b.metrics[j, 4]), 1)
        jb_kv_raw(jb, indent + 3, "smd_pre", json_num(b.metrics[j, 5]), 1)
        jb_kv_raw(jb, indent + 3, "smd_post", json_num(b.metrics[j, 6]), 1)
        jb_kv_raw(jb, indent + 3, "abs_smd_pre", json_num(b.metrics[j, 7]), 1)
        jb_kv_raw(jb, indent + 3, "abs_smd_post", json_num(b.metrics[j, 8]), 1)
        jb_kv_raw(jb, indent + 3, "variance_ratio_pre", json_num(b.metrics[j, 9]), 1)
        jb_kv_raw(jb, indent + 3, "variance_ratio_post", json_num(b.metrics[j, 10]), 1)
        jb_kv_raw(jb, indent + 3, "ks_pre", json_num(b.metrics[j, 11]), 1)
        jb_kv_raw(jb, indent + 3, "ks_post", json_num(b.metrics[j, 12]), 0)
        jb_push(jb, p2 + "  }" + c2)
    }
    jb_push(jb, p2 + "]")
    jb_push(jb, pad + "}" + tail)
}

// ---------------------------------------------------------------------------
// 7. Full Suites: `parity` and `scale` (mirroring bench_python.py)
// ---------------------------------------------------------------------------
struct ParitySuiteOut {
    real scalar n_obs
    real scalar n_treated
    real scalar n_control
    real scalar n_features
    string colvector feat_names
    struct PsResult scalar ps
    struct IpwResult scalar ipw_ate_ht
    struct IpwResult scalar ipw_ate_hajek
    struct IpwResult scalar ipw_att_ht
    struct IpwResult scalar ipw_att_hajek
    struct IpwResult scalar ipw_atc_hajek
    struct IpwResult scalar ipw_ato_hajek
    struct AipwResult scalar aipw_ate
    struct AipwResult scalar aipw_ate_norm
    struct AipwResult scalar aipw_att
    struct AipwResult scalar aipw_atc
    struct AipwResult scalar aipw_ato
    struct EbalResult scalar ebal_att_m1
    struct EbalResult scalar ebal_att_m2
    struct EbalResult scalar ebal_ate_m1
    struct MatchResult scalar m_att_mah_u
    struct MatchResult scalar m_att_mah_bc
    struct MatchResult scalar m_ate_mah_bc
    struct MatchResult scalar m_att_iv_bc
    struct MatchResult scalar m_att_ps_u
    struct BalResult scalar bal_ipw_ate
    struct BalResult scalar bal_ato
    struct BalResult scalar bal_ebal_att
    struct BalResult scalar bal_match_att
    real scalar elapsed_ms
}

struct ParitySuiteOut scalar ipw_run_parity_suite(real colvector y, real colvector d, real matrix x, string colvector names)
{
    struct ParitySuiteOut scalar out
    struct AipwCache scalar cache
    struct PsResult scalar no_ps

    timer_clear(41)
    timer_on(41)

    out.n_obs = rows(y)
    out.n_treated = quadsum(d)
    out.n_control = out.n_obs - out.n_treated
    out.n_features = cols(x)
    out.feat_names = names

    out.ps = ipw_fit_propensity_logit(x, d, names)

    out.ipw_ate_ht = ipw_estimate_ipw(y, d, out.ps, "ate", "horvitz_thompson")
    out.ipw_ate_hajek = ipw_estimate_ipw(y, d, out.ps, "ate", "hajek")
    out.ipw_att_ht = ipw_estimate_ipw(y, d, out.ps, "att", "horvitz_thompson")
    out.ipw_att_hajek = ipw_estimate_ipw(y, d, out.ps, "att", "hajek")
    out.ipw_atc_hajek = ipw_estimate_ipw(y, d, out.ps, "atc", "hajek")
    out.ipw_ato_hajek = ipw_estimate_ipw(y, d, out.ps, "ato", "hajek")

    cache.has_g1 = 0
    cache.has_g0 = 0
    out.aipw_ate = ipw_estimate_aipw(y, d, out.ps, "ate", 0, cache)
    out.aipw_ate_norm = ipw_estimate_aipw(y, d, out.ps, "ate", 1, cache)
    out.aipw_att = ipw_estimate_aipw(y, d, out.ps, "att", 0, cache)
    out.aipw_atc = ipw_estimate_aipw(y, d, out.ps, "atc", 0, cache)
    out.aipw_ato = ipw_estimate_aipw(y, d, out.ps, "ato", 0, cache)

    out.ebal_att_m1 = ipw_estimate_ebal(y, d, x, "att", 1)
    out.ebal_att_m2 = ipw_estimate_ebal(y, d, x, "att", 2)
    out.ebal_ate_m1 = ipw_estimate_ebal(y, d, x, "ate", 1)

    out.m_att_mah_u = ipw_estimate_matching(y, d, x, no_ps, 0, "att", "mahalanobis", 1, 2, "none")
    out.m_att_mah_bc = ipw_estimate_matching(y, d, x, no_ps, 0, "att", "mahalanobis", 1, 2, "unweighted")
    out.m_ate_mah_bc = ipw_estimate_matching(y, d, x, no_ps, 0, "ate", "mahalanobis", 1, 2, "unweighted")
    out.m_att_iv_bc = ipw_estimate_matching(y, d, x, no_ps, 0, "att", "ivariance", 1, 2, "unweighted")
    out.m_att_ps_u = ipw_estimate_matching(y, d, x, out.ps, 1, "att", "ps", 1, 2, "none")

    out.bal_ipw_ate = ipw_compute_balance(x, d, names, out.ipw_ate_hajek.w1, out.ipw_ate_hajek.w0, "pooled")
    out.bal_ato = ipw_compute_balance(x, d, names, out.ipw_ato_hajek.w1, out.ipw_ato_hajek.w0, "pooled")
    out.bal_ebal_att = ipw_compute_balance(x, d, names, out.ebal_att_m1.w_treated, out.ebal_att_m1.w_control, "treated")
    out.bal_match_att = ipw_compute_balance(x, d, names, out.m_att_mah_bc.w_treated, out.m_att_mah_bc.w_control, "treated")

    timer_off(41)
    out.elapsed_ms = timer_value(41)[1] * 1000.0
    return(out)
}

void jb_write_parity_suite(struct JsonBuf scalar jb, real scalar indent, string scalar key, struct ParitySuiteOut scalar s, real scalar elapsed_override_ms, real scalar comma)
{
    string scalar pad, p2, tail
    real scalar el_ms
    pad = " " * (2 * indent)
    p2 = " " * (2 * (indent + 1))
    tail = comma ? "," : ""
    el_ms = elapsed_override_ms > 0 ? elapsed_override_ms : s.elapsed_ms

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "command", json_esc("parity"), 1)
    jb_kv_raw(jb, indent + 1, "elapsed_ms", json_num(el_ms), 1)
    jb_kv_raw(jb, indent + 1, "n_obs", json_int(s.n_obs), 1)
    jb_kv_raw(jb, indent + 1, "n_treated", json_int(s.n_treated), 1)
    jb_kv_raw(jb, indent + 1, "n_control", json_int(s.n_control), 1)
    jb_kv_raw(jb, indent + 1, "n_features", json_int(s.n_features), 1)
    jb_kv_raw(jb, indent + 1, "feature_names", json_str_array(s.feat_names), 1)

    jb_write_ps(jb, indent + 1, "propensity_mle", s.ps, 1)

    jb_push(jb, p2 + json_esc("ipw") + ": {")
    jb_write_ipw(jb, indent + 2, "ate_ht", s.ipw_ate_ht, 1)
    jb_write_ipw(jb, indent + 2, "ate_hajek", s.ipw_ate_hajek, 1)
    jb_write_ipw(jb, indent + 2, "att_ht", s.ipw_att_ht, 1)
    jb_write_ipw(jb, indent + 2, "att_hajek", s.ipw_att_hajek, 1)
    jb_write_ipw(jb, indent + 2, "atc_hajek", s.ipw_atc_hajek, 1)
    jb_write_ipw(jb, indent + 2, "ato_hajek", s.ipw_ato_hajek, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("aipw") + ": {")
    jb_write_aipw(jb, indent + 2, "ate", s.aipw_ate, 1)
    jb_write_aipw(jb, indent + 2, "ate_normalized", s.aipw_ate_norm, 1)
    jb_write_aipw(jb, indent + 2, "att", s.aipw_att, 1)
    jb_write_aipw(jb, indent + 2, "atc", s.aipw_atc, 1)
    jb_write_aipw(jb, indent + 2, "ato", s.aipw_ato, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("entropy_balancing") + ": {")
    jb_write_ebal(jb, indent + 2, "att_m1", s.ebal_att_m1, 1, 1)
    jb_write_ebal(jb, indent + 2, "att_m2", s.ebal_att_m2, 1, 1)
    jb_write_ebal(jb, indent + 2, "ate_m1", s.ebal_ate_m1, 1, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("matching") + ": {")
    jb_write_matching(jb, indent + 2, "att_mahalanobis_m1_uncorr", s.m_att_mah_u, 1)
    jb_write_matching(jb, indent + 2, "att_mahalanobis_m1_bc", s.m_att_mah_bc, 1)
    jb_write_matching(jb, indent + 2, "ate_mahalanobis_m1_bc", s.m_ate_mah_bc, 1)
    jb_write_matching(jb, indent + 2, "att_ivariance_m1_bc", s.m_att_iv_bc, 1)
    jb_write_matching(jb, indent + 2, "att_ps_m1_uncorr", s.m_att_ps_u, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("balance") + ": {")
    jb_write_balance(jb, indent + 2, "ipw_ate_hajek", s.bal_ipw_ate, 1)
    jb_write_balance(jb, indent + 2, "ipw_ato_hajek", s.bal_ato, 1)
    jb_write_balance(jb, indent + 2, "ebal_att_m1", s.bal_ebal_att, 1)
    jb_write_balance(jb, indent + 2, "matching_att_mahalanobis", s.bal_match_att, 0)
    jb_push(jb, p2 + "}")
    jb_push(jb, pad + "}" + tail)
}

struct ScalePassOut {
    real scalar n_obs
    real scalar n_treated
    real scalar n_control
    real scalar n_features
    string colvector feat_names
    struct PsResult scalar ps
    struct IpwResult scalar ipw_ate_hajek
    struct IpwResult scalar ipw_ate_ht
    struct IpwResult scalar ipw_att_hajek
    struct IpwResult scalar ipw_ato_hajek
    struct AipwResult scalar aipw_ate
    struct AipwResult scalar aipw_att
    struct AipwResult scalar aipw_ato
    struct EbalResult scalar ebal_att
    struct EbalResult scalar ebal_ate
    struct MatchResult scalar match_ps_att
    struct BalResult scalar bal_ipw_ate
    struct BalResult scalar bal_ato
    struct BalResult scalar bal_ebal_att
    real rowvector stage_ms
}

struct ScalePassOut scalar ipw_run_core_pipeline(real colvector y, real colvector d, real matrix x, string colvector names)
{
    struct ScalePassOut scalar out
    struct AipwCache scalar cache
    real scalar t_ps, t_ipw, t_aipw, t_ebal, t_match, t_bal

    out.n_obs = rows(y)
    out.n_treated = quadsum(d)
    out.n_control = out.n_obs - out.n_treated
    out.n_features = cols(x)
    out.feat_names = names

    timer_clear(51); timer_on(51)
    out.ps = ipw_fit_propensity_logit(x, d, names)
    timer_off(51); t_ps = timer_value(51)[1] * 1000.0

    timer_clear(52); timer_on(52)
    out.ipw_ate_hajek = ipw_estimate_ipw(y, d, out.ps, "ate", "hajek")
    out.ipw_ate_ht = ipw_estimate_ipw(y, d, out.ps, "ate", "horvitz_thompson")
    out.ipw_att_hajek = ipw_estimate_ipw(y, d, out.ps, "att", "hajek")
    out.ipw_ato_hajek = ipw_estimate_ipw(y, d, out.ps, "ato", "hajek")
    timer_off(52); t_ipw = timer_value(52)[1] * 1000.0

    timer_clear(53); timer_on(53)
    cache.has_g1 = 0
    cache.has_g0 = 0
    out.aipw_ate = ipw_estimate_aipw(y, d, out.ps, "ate", 0, cache)
    out.aipw_att = ipw_estimate_aipw(y, d, out.ps, "att", 0, cache)
    out.aipw_ato = ipw_estimate_aipw(y, d, out.ps, "ato", 0, cache)
    timer_off(53); t_aipw = timer_value(53)[1] * 1000.0

    timer_clear(54); timer_on(54)
    out.ebal_att = ipw_estimate_ebal(y, d, x, "att", 1)
    out.ebal_ate = ipw_estimate_ebal(y, d, x, "ate", 1)
    timer_off(54); t_ebal = timer_value(54)[1] * 1000.0

    timer_clear(55); timer_on(55)
    out.match_ps_att = ipw_estimate_matching(y, d, x, out.ps, 1, "att", "ps", 1, 2, "unweighted")
    timer_off(55); t_match = timer_value(55)[1] * 1000.0

    timer_clear(56); timer_on(56)
    out.bal_ipw_ate = ipw_compute_balance(x, d, names, out.ipw_ate_hajek.w1, out.ipw_ate_hajek.w0, "pooled")
    out.bal_ato = ipw_compute_balance(x, d, names, out.ipw_ato_hajek.w1, out.ipw_ato_hajek.w0, "pooled")
    out.bal_ebal_att = ipw_compute_balance(x, d, names, out.ebal_att.w_treated, out.ebal_att.w_control, "treated")
    timer_off(56); t_bal = timer_value(56)[1] * 1000.0

    out.stage_ms = (t_ps, t_ipw, t_aipw, t_ebal, t_match, t_bal)
    return(out)
}

void jb_write_scale_suite(
    struct JsonBuf scalar jb,
    real scalar indent,
    string scalar key,
    struct ScalePassOut scalar s,
    real scalar runs,
    real scalar load_ms,
    real rowvector comp_runs_ms,
    real matrix stage_mat,
    real scalar comma
)
{
    string scalar pad, p2, tail
    real scalar med_comp, med_e2e
    pad = " " * (2 * indent)
    p2 = " " * (2 * (indent + 1))
    tail = comma ? "," : ""
    med_comp = median_row(comp_runs_ms)
    med_e2e = load_ms + med_comp

    jb_push(jb, pad + json_esc(key) + ": {")
    jb_kv_raw(jb, indent + 1, "command", json_esc("bench"), 1)
    jb_kv_raw(jb, indent + 1, "runs", json_int(runs), 1)
    jb_kv_raw(jb, indent + 1, "n_obs", json_int(s.n_obs), 1)
    jb_kv_raw(jb, indent + 1, "n_treated", json_int(s.n_treated), 1)
    jb_kv_raw(jb, indent + 1, "n_control", json_int(s.n_control), 1)
    jb_kv_raw(jb, indent + 1, "n_features", json_int(s.n_features), 1)
    jb_kv_raw(jb, indent + 1, "cold_load_ms", json_num(load_ms), 1)
    jb_kv_raw(jb, indent + 1, "warm_compute_runs_ms", json_num_array(comp_runs_ms'), 1)
    jb_kv_raw(jb, indent + 1, "median_end_to_end_ms", json_num(med_e2e), 1)
    jb_kv_raw(jb, indent + 1, "median_compute_ms", json_num(med_comp), 1)
    jb_kv_raw(jb, indent + 1, "median_ms", json_num(med_comp), 1)

    jb_push(jb, p2 + json_esc("stage_medians_ms") + ": {")
    jb_kv_raw(jb, indent + 2, "load_ms", json_num(load_ms), 1)
    jb_kv_raw(jb, indent + 2, "ps_mle_ms", json_num(median_row(stage_mat[1, .])), 1)
    jb_kv_raw(jb, indent + 2, "ipw_ms", json_num(median_row(stage_mat[2, .])), 1)
    jb_kv_raw(jb, indent + 2, "aipw_ms", json_num(median_row(stage_mat[3, .])), 1)
    jb_kv_raw(jb, indent + 2, "ebal_ms", json_num(median_row(stage_mat[4, .])), 1)
    jb_kv_raw(jb, indent + 2, "matching_ms", json_num(median_row(stage_mat[5, .])), 1)
    jb_kv_raw(jb, indent + 2, "balance_ms", json_num(median_row(stage_mat[6, .])), 0)
    jb_push(jb, p2 + "},")

    jb_write_ps(jb, indent + 1, "propensity_mle", s.ps, 1)

    jb_push(jb, p2 + json_esc("ipw") + ": {")
    jb_write_ipw(jb, indent + 2, "ate_hajek", s.ipw_ate_hajek, 1)
    jb_write_ipw(jb, indent + 2, "ate_ht", s.ipw_ate_ht, 1)
    jb_write_ipw(jb, indent + 2, "att_hajek", s.ipw_att_hajek, 1)
    jb_write_ipw(jb, indent + 2, "ato_hajek", s.ipw_ato_hajek, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("aipw") + ": {")
    jb_write_aipw(jb, indent + 2, "ate", s.aipw_ate, 1)
    jb_write_aipw(jb, indent + 2, "att", s.aipw_att, 1)
    jb_write_aipw(jb, indent + 2, "ato", s.aipw_ato, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("entropy_balancing") + ": {")
    jb_write_ebal(jb, indent + 2, "att", s.ebal_att, 0, 1)
    jb_write_ebal(jb, indent + 2, "ate", s.ebal_ate, 0, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("matching") + ": {")
    jb_write_matching(jb, indent + 2, "att_ps_m1_bc", s.match_ps_att, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("balance") + ": {")
    jb_write_balance(jb, indent + 2, "ipw_ate_hajek", s.bal_ipw_ate, 1)
    jb_write_balance(jb, indent + 2, "ipw_ato_hajek", s.bal_ato, 1)
    jb_write_balance(jb, indent + 2, "ebal_att", s.bal_ebal_att, 0)
    jb_push(jb, p2 + "},")

    jb_push(jb, p2 + json_esc("key_estimates") + ": {")
    jb_kv_raw(jb, indent + 2, "ps_log_likelihood", json_num(s.ps.ll), 1)
    jb_kv_raw(jb, indent + 2, "ps_roc_auc", json_num(s.ps.roc_auc), 1)
    jb_kv_raw(jb, indent + 2, "ipw_ate_hajek", json_num(s.ipw_ate_hajek.estimate), 1)
    jb_kv_raw(jb, indent + 2, "ipw_ate_hajek_se", json_num(s.ipw_ate_hajek.se_m_est), 1)
    jb_kv_raw(jb, indent + 2, "ipw_ato_hajek", json_num(s.ipw_ato_hajek.estimate), 1)
    jb_kv_raw(jb, indent + 2, "ipw_ato_max_smd_post", json_num(s.bal_ato.max_abs_smd_post), 1)
    jb_kv_raw(jb, indent + 2, "aipw_ate", json_num(s.aipw_ate.estimate), 1)
    jb_kv_raw(jb, indent + 2, "aipw_ate_se_eif", json_num(s.aipw_ate.se_eif), 1)
    jb_kv_raw(jb, indent + 2, "aipw_att", json_num(s.aipw_att.estimate), 1)
    jb_kv_raw(jb, indent + 2, "ebal_att", json_num(s.ebal_att.estimate), 1)
    jb_kv_raw(jb, indent + 2, "ebal_att_se", json_num(s.ebal_att.se_m_est), 1)
    jb_kv_raw(jb, indent + 2, "ebal_att_max_smd_post", json_num(s.bal_ebal_att.max_abs_smd_post), 1)
    jb_kv_raw(jb, indent + 2, "ebal_ate", json_num(s.ebal_ate.estimate), 1)
    jb_kv_raw(jb, indent + 2, "match_ps_att", json_num(s.match_ps_att.estimate), 1)
    jb_kv_raw(jb, indent + 2, "match_ps_att_se", json_num(s.match_ps_att.se_pop), 0)
    jb_push(jb, p2 + "}")
    jb_push(jb, pad + "}" + tail)
}

real scalar ipw_record_scale_step(
    real scalar rep,
    real scalar r_ms,
    struct ScalePassOut scalar scl_out,
    real rowvector runs_ms,
    real matrix stage_mat,
    real scalar tot_ms
)
{
    runs_ms = (runs_ms, r_ms)
    stage_mat = (stage_mat, scl_out.stage_ms')
    tot_ms = tot_ms + r_ms
    if ((rep == 1 & r_ms > 15000.0) | (rep < 3 & (tot_ms + r_ms) > 50000.0)) {
        return(1)
    }
    return(0)
}

struct ParitySuiteOut scalar ipw_run_parity_from_stata(string scalar yv, string scalar dv, string scalar xvs)
{
    real colvector yy, dd
    real matrix xx
    string colvector nm
    yy = st_data(., yv)
    dd = st_data(., dv)
    xx = st_data(., tokens(xvs))
    nm = tokens(xvs)'
    return(ipw_run_parity_suite(yy, dd, xx, nm))
}

end

* ---------------------------------------------------------------------------
* 2. Path Resolution & Parity Dataset Benchmark (parity.csv)
* ---------------------------------------------------------------------------
local _bench_dir "benchmarks"
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local _bench_dir "."
    }
}

timer clear 11
timer on 11
import delimited using "`_bench_dir'/data/parity.csv", clear varnames(1) asdouble case(preserve)
timer off 11
quietly timer list 11
scalar _par_load_ms = r(t11) * 1000.0
ipw_detect_vars

* Timed parity.csv exact specification (`timer on 1` / `timer off 1`)
timer clear 1
timer on 1
mata:
    _par_y = st_data(., st_local("IPW_YVAR"))
    _par_d = st_data(., st_local("IPW_DVAR"))
    _par_x = st_data(., tokens(st_local("IPW_XVARS")))
    _par_names = tokens(st_local("IPW_XVARS"))'
    _par_suite = ipw_run_parity_suite(_par_y, _par_d, _par_x, _par_names)
end
timer off 1
quietly timer list 1
scalar _par_ms = r(t1) * 1000.0

* Built-in StataNow 19.5 SE Cross-Checks on parity.csv
timer clear 12
timer on 12
quietly logit `IPW_DVAR' `IPW_XVARS', tolerance(1e-13) ltolerance(1e-13) nrtolerance(1e-13)
scalar _st_logit_ll = e(ll)
scalar _st_logit_r2 = e(r2_p)
matrix _st_logit_b = e(b)
matrix _st_logit_V = e(V)
predict double _st_ps_hat, pr
quietly roctab `IPW_DVAR' _st_ps_hat
scalar _st_roctab_auc = r(area)
quietly ksmirnov x1, by(`IPW_DVAR')
scalar _st_ksmirnov_x1 = r(D)

quietly teffects ipw (`IPW_YVAR') (`IPW_DVAR' `IPW_XVARS', logit), ate
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_ipw_ate_est = _tb[1, 1]
scalar _st_ipw_ate_se = sqrt(_tV[1, 1])

quietly teffects ipw (`IPW_YVAR') (`IPW_DVAR' `IPW_XVARS', logit), atet
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_ipw_att_est = _tb[1, 1]
scalar _st_ipw_att_se = sqrt(_tV[1, 1])

quietly teffects aipw (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR' `IPW_XVARS', logit), ate
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_aipw_ate_est = _tb[1, 1]
scalar _st_aipw_ate_se = sqrt(_tV[1, 1])

quietly teffects aipw (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR' `IPW_XVARS', logit), atet
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_aipw_att_est = _tb[1, 1]
scalar _st_aipw_att_se = sqrt(_tV[1, 1])

quietly teffects nnmatch (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR'), atet metric(mahalanobis) vce(robust, nn(2))
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_nnm_att_mah_u_est = _tb[1, 1]
scalar _st_nnm_att_mah_u_se = sqrt(_tV[1, 1])

quietly teffects nnmatch (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR'), atet metric(mahalanobis) biasadj(`IPW_XVARS') vce(robust, nn(2))
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_nnm_att_mah_bc_w_est = _tb[1, 1]
scalar _st_nnm_att_mah_bc_w_se = sqrt(_tV[1, 1])

quietly teffects nnmatch (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR'), ate metric(mahalanobis) biasadj(`IPW_XVARS') vce(robust, nn(2))
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_nnm_ate_mah_bc_w_est = _tb[1, 1]
scalar _st_nnm_ate_mah_bc_w_se = sqrt(_tV[1, 1])

quietly teffects nnmatch (`IPW_YVAR' `IPW_XVARS') (`IPW_DVAR'), atet metric(ivariance) biasadj(`IPW_XVARS') vce(robust, nn(2))
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_nnm_att_iv_bc_w_est = _tb[1, 1]
scalar _st_nnm_att_iv_bc_w_se = sqrt(_tV[1, 1])

quietly teffects psmatch (`IPW_YVAR') (`IPW_DVAR' `IPW_XVARS', logit), atet vce(robust, nn(2))
matrix _tb = e(b)
matrix _tV = e(V)
scalar _st_psmatch_att_est = _tb[1, 1]
scalar _st_psmatch_att_se = sqrt(_tV[1, 1])
timer off 12
quietly timer list 12
scalar _st_builtin_ms = r(t12) * 1000.0

* Assert exact parity (< 1e-10) where Stata built-ins implement identical formulas
mata:
    _b_st = st_matrix("_st_logit_b")
    _k_b = cols(_b_st)
    _b_reord = (_b_st[1, _k_b] \ _b_st[1, 1::(_k_b - 1)]')
    _diff_logit_b = max(abs(_b_reord :- _par_suite.ps.beta))
    _diff_logit_ll = abs(st_numscalar("_st_logit_ll") - _par_suite.ps.ll)
    _diff_auc = abs(st_numscalar("_st_roctab_auc") - _par_suite.ps.roc_auc)
    _diff_ipw_ate = abs(st_numscalar("_st_ipw_ate_est") - _par_suite.ipw_ate_hajek.estimate)
    _diff_ipw_ate_se = abs(st_numscalar("_st_ipw_ate_se") - _par_suite.ipw_ate_hajek.se_m_est)
    _diff_ipw_att = abs(st_numscalar("_st_ipw_att_est") - _par_suite.ipw_att_hajek.estimate)
    _diff_ipw_att_se = abs(st_numscalar("_st_ipw_att_se") - _par_suite.ipw_att_hajek.se_m_est)
    _diff_aipw_ate = abs(st_numscalar("_st_aipw_ate_est") - _par_suite.aipw_ate.estimate)
    _diff_aipw_ate_se = abs(st_numscalar("_st_aipw_ate_se") - _par_suite.aipw_ate.se_m_est)
    _diff_aipw_att = abs(st_numscalar("_st_aipw_att_est") - _par_suite.aipw_att.estimate)
    _diff_aipw_att_se = abs(st_numscalar("_st_aipw_att_se") - _par_suite.aipw_att.se_m_est)
    _diff_nnm_u = abs(st_numscalar("_st_nnm_att_mah_u_est") - _par_suite.m_att_mah_u.estimate)
    _diff_psm_u = abs(st_numscalar("_st_psmatch_att_est") - _par_suite.m_att_ps_u.estimate)
    _max_builtin_diff = max((
        _diff_logit_b, _diff_logit_ll, _diff_auc,
        _diff_ipw_ate, _diff_ipw_ate_se, _diff_ipw_att, _diff_ipw_att_se,
        _diff_aipw_ate, _diff_aipw_ate_se, _diff_aipw_att, _diff_aipw_att_se,
        _diff_nnm_u, _diff_psm_u
    ))
    assert(_max_builtin_diff < 1e-10)
    st_numscalar("_st_max_builtin_diff", _max_builtin_diff)
end

* ---------------------------------------------------------------------------
* 3. Scale Dataset Benchmark (scale.csv, N=100,000, p=15, timer on 2 / off 2)
* ---------------------------------------------------------------------------
timer clear 3
timer on 3
import delimited using "`_bench_dir'/data/scale.csv", clear varnames(1) asdouble case(preserve)
timer off 3
quietly timer list 3
scalar _scl_load_ms = r(t3) * 1000.0
ipw_detect_vars

mata:
    _scl_y = st_data(., st_local("IPW_YVAR"))
    _scl_d = st_data(., st_local("IPW_DVAR"))
    _scl_x = st_data(., tokens(st_local("IPW_XVARS")))
    _scl_names = tokens(st_local("IPW_XVARS"))'
    _scl_runs_ms = J(1, 0, .)
    _scl_stage_mat = J(6, 0, .)
    _scl_tot_ms = 0.0
end

local _scale_note "Full uncapped N=100,000, p=15 scale benchmark, 3 warm iterations"
local _scl_runs_done = 0
forvalues rep = 1/3 {
    timer clear 2
    timer on 2
    mata: _scl_out = ipw_run_core_pipeline(_scl_y, _scl_d, _scl_x, _scl_names)
    timer off 2
    quietly timer list 2
    local _scl_runs_done = `rep'
    mata: st_numscalar("_stop_scl", ipw_record_scale_step(`rep', st_numscalar("r(t2)") * 1000.0, _scl_out, _scl_runs_ms, _scl_stage_mat, _scl_tot_ms))
    if scalar(_stop_scl) == 1 {
        local _scale_note "Capped at `rep' warm iteration(s) on N=100,000 scale.csv to stay within 60s timeout"
        continue, break
    }
}
mata: st_numscalar("_scl_ms_median", median_row(_scl_runs_ms))

* ---------------------------------------------------------------------------
* 4. Optional Real Empirical Cohorts (real_cms_hrrp.csv, real_cdc_places_usaleep.csv)
* ---------------------------------------------------------------------------
scalar _has_real_cms = 0
capture confirm file "`_bench_dir'/data/real_cms_hrrp.csv"
if _rc == 0 {
    import delimited using "`_bench_dir'/data/real_cms_hrrp.csv", clear varnames(1) asdouble case(preserve)
    ipw_detect_vars
    timer clear 13
    timer on 13
    mata: _cms_suite = ipw_run_parity_from_stata(st_local("IPW_YVAR"), st_local("IPW_DVAR"), st_local("IPW_XVARS"))
    timer off 13
    quietly timer list 13
    scalar _cms_ms = r(t13) * 1000.0
    scalar _has_real_cms = 1
}

scalar _has_real_cdc = 0
capture confirm file "`_bench_dir'/data/real_cdc_places_usaleep.csv"
if _rc == 0 {
    import delimited using "`_bench_dir'/data/real_cdc_places_usaleep.csv", clear varnames(1) asdouble case(preserve)
    ipw_detect_vars
    timer clear 14
    timer on 14
    mata: _cdc_suite = ipw_run_parity_from_stata(st_local("IPW_YVAR"), st_local("IPW_DVAR"), st_local("IPW_XVARS"))
    timer off 14
    quietly timer list 14
    scalar _cdc_ms = r(t14) * 1000.0
    scalar _has_real_cdc = 1
}

* ---------------------------------------------------------------------------
* 5. Write Clean Valid JSON to benchmarks/stata_results.json
* ---------------------------------------------------------------------------
local _st_ver = strtrim(string(c(stata_version), "%9.1f"))
local _st_ed "`c(edition_real)'"

mata:
    _jb = JsonBuf()
    jb_init(_jb)
    jb_push(_jb, "{")
    jb_kv_raw(_jb, 1, "engine", json_esc("StataNow 19.5 SE"), 1)
    jb_kv_raw(_jb, 1, "stata_version", json_esc(st_local("_st_ver")), 1)
    jb_kv_raw(_jb, 1, "stata_edition", json_esc(st_local("_st_ed")), 1)
    jb_kv_raw(_jb, 1, "parity_ms", json_num(st_numscalar("_par_ms")), 1)
    jb_kv_raw(_jb, 1, "parity_load_ms", json_num(st_numscalar("_par_load_ms")), 1)
    jb_kv_raw(_jb, 1, "scale_ms_median", json_num(st_numscalar("_scl_ms_median")), 1)
    jb_kv_raw(_jb, 1, "scale_load_ms", json_num(st_numscalar("_scl_load_ms")), 1)
    jb_kv_raw(_jb, 1, "scale_runs_ms", json_num_array(_scl_runs_ms'), 1)
    jb_kv_raw(_jb, 1, "scale_n", json_int(_scl_out.n_obs), 1)
    jb_kv_raw(_jb, 1, "scale_p", json_int(_scl_out.n_features), 1)
    jb_kv_raw(_jb, 1, "scale_note", json_esc(st_local("_scale_note")), 1)

    jb_write_parity_suite(_jb, 1, "parity_metrics", _par_suite, st_numscalar("_par_ms"), 1)
    jb_write_scale_suite(_jb, 1, "scale_metrics", _scl_out, cols(_scl_runs_ms), st_numscalar("_scl_load_ms"), _scl_runs_ms, _scl_stage_mat, 1)

    if (st_numscalar("_has_real_cms") == 1) {
        jb_write_parity_suite(_jb, 1, "real_cms_hrrp", _cms_suite, st_numscalar("_cms_ms"), 1)
    }
    if (st_numscalar("_has_real_cdc") == 1) {
        jb_write_parity_suite(_jb, 1, "real_cdc_places_usaleep", _cdc_suite, st_numscalar("_cdc_ms"), 1)
    }

    jb_push(_jb, "  " + json_esc("stata_builtin_checks") + ": {")
    jb_kv_raw(_jb, 2, "teffects_parity_suite_ms", json_num(st_numscalar("_st_builtin_ms")), 1)
    jb_kv_raw(_jb, 2, "max_diff_mata_vs_stata_builtin", json_num(st_numscalar("_st_max_builtin_diff")), 1)
    jb_kv_raw(_jb, 2, "logit_ll", json_num(st_numscalar("_st_logit_ll")), 1)
    jb_kv_raw(_jb, 2, "logit_r2_p", json_num(st_numscalar("_st_logit_r2")), 1)
    jb_kv_raw(_jb, 2, "roctab_auc", json_num(st_numscalar("_st_roctab_auc")), 1)
    jb_kv_raw(_jb, 2, "ksmirnov_x1_d", json_num(st_numscalar("_st_ksmirnov_x1")), 1)
    jb_kv_raw(_jb, 2, "teffects_ipw_ate_est", json_num(st_numscalar("_st_ipw_ate_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_ipw_ate_se", json_num(st_numscalar("_st_ipw_ate_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_ipw_att_est", json_num(st_numscalar("_st_ipw_att_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_ipw_att_se", json_num(st_numscalar("_st_ipw_att_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_aipw_ate_est", json_num(st_numscalar("_st_aipw_ate_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_aipw_ate_se_m_est", json_num(st_numscalar("_st_aipw_ate_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_aipw_att_est", json_num(st_numscalar("_st_aipw_att_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_aipw_att_se_m_est", json_num(st_numscalar("_st_aipw_att_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_mah_uncorr_est", json_num(st_numscalar("_st_nnm_att_mah_u_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_mah_uncorr_se", json_num(st_numscalar("_st_nnm_att_mah_u_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_mah_bc_weighted_est", json_num(st_numscalar("_st_nnm_att_mah_bc_w_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_mah_bc_weighted_se", json_num(st_numscalar("_st_nnm_att_mah_bc_w_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_ate_mah_bc_weighted_est", json_num(st_numscalar("_st_nnm_ate_mah_bc_w_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_ate_mah_bc_weighted_se", json_num(st_numscalar("_st_nnm_ate_mah_bc_w_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_ivariance_bc_weighted_est", json_num(st_numscalar("_st_nnm_att_iv_bc_w_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_nnmatch_att_ivariance_bc_weighted_se", json_num(st_numscalar("_st_nnm_att_iv_bc_w_se")), 1)
    jb_kv_raw(_jb, 2, "teffects_psmatch_att_est", json_num(st_numscalar("_st_psmatch_att_est")), 1)
    jb_kv_raw(_jb, 2, "teffects_psmatch_att_se", json_num(st_numscalar("_st_psmatch_att_se")), 0)
    jb_push(_jb, "  }")
    jb_push(_jb, "}")
    jb_write_file(_jb, st_local("_bench_dir") + "/stata_results.json")
end

display as text "STATA_BENCH_COMPLETE parity_ms=" %9.3f scalar(_par_ms) " scale_ms_median=" %9.3f scalar(_scl_ms_median) " max_builtin_diff=" %12.4e scalar(_st_max_builtin_diff)
exit, clear
