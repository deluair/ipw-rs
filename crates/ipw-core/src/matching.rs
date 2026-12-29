//! Abadie & Imbens (2006, *Econometrica*; 2011, *JBES*; 2016, *Econometrica*)
//! bias-corrected Mahalanobis and propensity-score $k$-nearest-neighbor matching
//! with replacement, exact tie handling, and exact analytic variance estimation.

use std::thread;

use crate::data::{Estimand, ObservationalData};
use crate::error::{IpwError, Result};
use crate::linalg::{
    axpy_unrolled4, cholesky_decompose, dot, dot_unrolled4, f64_to_sortable_u64,
    forward_substitute_into, qr_ols_indexed, radix_sort_u64_pairs, sample_covariance,
    solve_spd_exact, sq_dist_unrolled4, worker_count, NeumaierAccumulator,
};
use crate::propensity::{fit_propensity_logistic, LogisticConfig, PropensityModel};
use crate::stats::InferenceSummary;

/// Distance metric used for nearest-neighbor matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistanceMetric {
    /// Full sample-covariance Mahalanobis distance $\sqrt{(x_i - x_j)^\top S_X^{-1} (x_i - x_j)}$
    /// (R `Matching::Match(Weight = 2)`, Stata `metric(mahalanobis)`).
    Mahalanobis,
    /// Diagonal inverse-variance distance $\sqrt{\sum_m (x_{im} - x_{jm})^2 / s_m^2}$
    /// (R `Matching::Match(Weight = 1)`, Stata default `metric(ivariance)`).
    InverseVariance,
    /// Unweighted Euclidean distance $\|x_i - x_j\|_2$.
    Euclidean,
    /// 1D estimated logistic propensity score distance $|\hat{e}_i - \hat{e}_j|$.
    PropensityScore,
    /// 1D estimated logistic linear-predictor (logit) distance $|\hat{\eta}_i - \hat{\eta}_j|$.
    PropensityLogit,
}

/// Regression weighting scheme for Abadie & Imbens (2011) bias correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BiasAdjustWeighting {
    /// No bias correction (simple Abadie & Imbens 2006 matching estimator).
    None,
    /// Unweighted OLS on each full treatment arm (Abadie & Imbens 2011; Stata `teffects nnmatch`).
    UnweightedArm,
    /// Weighted OLS on each arm weighted by match multiplicity $K_M(i)$ (R `Matching::Match(BiasAdjust = TRUE)`).
    MatchCountWeighted,
}

/// Configuration for Abadie & Imbens $k$-NN matching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchingConfig {
    /// Target causal estimand (`Ate`, `Att`, or `Atc`).
    pub estimand: Estimand,
    /// Covariate or propensity-score distance metric (default `DistanceMetric::Mahalanobis`).
    pub metric: DistanceMetric,
    /// Number of opposite-arm nearest neighbors $M \ge 1$ (default `1`).
    pub n_matches: usize,
    /// Number of within-arm nearest neighbors $J \ge 1$ for $\hat{\sigma}^2(x_i, D_i)$ (default `2`).
    pub variance_matches: usize,
    /// Abadie & Imbens (2011) regression bias-adjustment scheme (default `BiasAdjustWeighting::UnweightedArm`).
    pub bias_adjust: BiasAdjustWeighting,
    /// Optional maximum matching distance caliper $\delta > 0$; `None` matches all units.
    pub caliper: Option<f64>,
    /// Relative/absolute floating-point tie tolerance $\varepsilon_{\text{tie}}$ (default `1e-12`).
    pub tie_tolerance: f64,
    /// Logistic propensity score configuration (used when `metric` is `PropensityScore` or `PropensityLogit`).
    pub logistic_config: LogisticConfig,
    /// Nominal significance level $\alpha$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for MatchingConfig {
    fn default() -> Self {
        Self {
            estimand: Estimand::Att,
            metric: DistanceMetric::Mahalanobis,
            n_matches: 1,
            variance_matches: 2,
            bias_adjust: BiasAdjustWeighting::UnweightedArm,
            caliper: None,
            tie_tolerance: 1e-12,
            logistic_config: LogisticConfig::default(),
            alpha: 0.05,
        }
    }
}

/// Complete Abadie & Imbens (2006/2011/2016) $k$-NN matching estimation result.
#[derive(Debug, Clone)]
pub struct MatchingEstimate {
    /// Target causal estimand (`Ate`, `Att`, or `Atc`).
    pub estimand: Estimand,
    /// Distance metric used for matching.
    pub metric: DistanceMetric,
    /// Requested number of opposite-arm matches $M$.
    pub n_matches: usize,
    /// Requested number of within-arm matches $J$ for conditional variance estimation.
    pub variance_matches: usize,
    /// Bias-adjustment weighting mode used.
    pub bias_adjust: BiasAdjustWeighting,
    /// Simple (uncorrected) matching point estimate $\hat{\tau}_M$.
    pub estimate_uncorrected: f64,
    /// Estimated conditional matching bias $\hat{B}_M = \hat{\tau}_M - \hat{\tau}_M^{\text{bc}}$ (`0.0` if uncorrected).
    pub bias_correction: f64,
    /// Primary inference summary using Abadie & Imbens (2006) population variance (PATE/PATT/PATC).
    pub inference_population: InferenceSummary,
    /// Sample-estimand inference summary using Abadie & Imbens (2006) conditional variance (SATE/SATT/SATC).
    pub inference_sample: InferenceSummary,
    /// Abadie & Imbens (2006) analytic population standard error.
    pub se_ai_population: f64,
    /// Abadie & Imbens (2006) analytic sample (conditional on $X, D$) standard error.
    pub se_ai_sample: f64,
    /// Abadie & Imbens (2016) estimated-propensity-score adjusted standard error (`Some` when matching on estimated PS).
    pub se_ai_2016_ps: Option<f64>,
    /// Number of retained treated units after caliper filtering.
    pub n_matched_treated: usize,
    /// Number of retained control units after caliper filtering.
    pub n_matched_control: usize,
    /// Number of target units dropped due to `caliper`.
    pub dropped_units: usize,
    /// Weighted match multiplicity $K_M(i)$ for each observation $i = 1, \dots, N$.
    pub match_counts: Vec<f64>,
    /// Squared inverse tie-multiplicity count $K_M^{(2)}(i)$ for each observation $i = 1, \dots, N$.
    pub match_counts_sq: Vec<f64>,
    /// Implied post-matching treated-arm weights (ready for [`crate::balance::compute_balance`]).
    pub implied_w_treated: Vec<f64>,
    /// Implied post-matching control-arm weights (ready for [`crate::balance::compute_balance`]).
    pub implied_w_control: Vec<f64>,
    /// Estimated within-arm conditional variances $\hat{\sigma}^2(x_i, D_i)$ for $i = 1, \dots, N$.
    pub conditional_variances: Vec<f64>,
    /// Mean matched pair distance across all matched pairs.
    pub mean_match_distance: f64,
    /// Maximum matched pair distance across all matched pairs.
    pub max_match_distance: f64,
    /// First-stage propensity model (`Some` when matching on `PropensityScore` or `PropensityLogit`).
    pub propensity: Option<PropensityModel>,
}

/// Reusable per-thread scratch workspace for zero-allocation k-NN queries.
struct KnnWorkspace {
    top_k: Vec<f64>,
    collected: Vec<(f64, usize)>,
}

impl KnnWorkspace {
    fn with_capacity(k: usize) -> Self {
        Self {
            top_k: Vec::with_capacity(k + 1),
            collected: Vec::with_capacity(k * 2 + 16),
        }
    }
}

/// Contiguous CSR-style match list avoiding per-unit `Vec<Vec<(f64, usize)>>` heap allocations.
struct FlatMatches {
    offsets: Vec<usize>,
    pairs: Vec<(f64, usize)>,
}

impl FlatMatches {
    #[inline]
    fn get(&self, idx: usize) -> &[(f64, usize)] {
        &self.pairs[self.offsets[idx]..self.offsets[idx + 1]]
    }
}

#[inline]
fn bound_sq_safe(bound: f64) -> f64 {
    if bound.is_infinite() {
        f64::INFINITY
    } else {
        bound * bound * (1.0 + 1e-12) + 1e-30
    }
}

// ---------------------------------------------------------------------------
// 1D exact sorted nearest-neighbor index with tie handling
// ---------------------------------------------------------------------------

struct SortedIndex1D {
    entries: Vec<(f64, usize)>,
}

impl SortedIndex1D {
    fn build(values: &[f64], indices: &[usize]) -> Self {
        // Stable 11-bit LSD radix sort preserves ascending orig_idx tie order whenever
        // `indices` is sorted ascending (true for treated_idx / control_idx).
        let mut pairs: Vec<(u64, u64)> = indices
            .iter()
            .map(|&i| (f64_to_sortable_u64(values[i]), i as u64))
            .collect();
        let mut scratch = Vec::new();
        radix_sort_u64_pairs(&mut pairs, &mut scratch);
        let entries: Vec<(f64, usize)> = pairs
            .into_iter()
            .map(|(_, idx_u64)| {
                let idx = idx_u64 as usize;
                (values[idx], idx)
            })
            .collect();
        Self { entries }
    }

    /// Linear-scan exact self-query at sorted position `pos` (zero binary search).
    fn query_sorted_pos_into(
        &self,
        pos: usize,
        k: usize,
        tie_tol: f64,
        out: &mut Vec<(f64, usize)>,
    ) {
        out.clear();
        let m = self.entries.len();
        let (target, exclude_idx) = self.entries[pos];
        let mut left = pos;
        let mut right = pos + 1;

        while out.len() < k {
            match (left > 0, right < m) {
                (true, true) => {
                    let (vl, il) = self.entries[left - 1];
                    let (vr, ir) = self.entries[right];
                    let dl = (target - vl).abs();
                    let dr = (vr - target).abs();
                    if dl <= dr {
                        left -= 1;
                        out.push((dl, il));
                    } else {
                        right += 1;
                        out.push((dr, ir));
                    }
                }
                (true, false) => {
                    left -= 1;
                    let (vl, il) = self.entries[left];
                    out.push(((target - vl).abs(), il));
                }
                (false, true) => {
                    let (vr, ir) = self.entries[right];
                    right += 1;
                    out.push(((vr - target).abs(), ir));
                }
                (false, false) => break,
            }
        }
        let _ = exclude_idx;
        if out.len() < k {
            return;
        }
        let d_k = out[k - 1].0;
        let thresh = d_k + tie_tol * d_k.max(1.0);
        let mut had_extra = false;
        while left > 0 {
            let (vl, il) = self.entries[left - 1];
            let dl = (target - vl).abs();
            if dl <= thresh {
                left -= 1;
                out.push((dl, il));
                had_extra = true;
            } else {
                break;
            }
        }
        while right < m {
            let (vr, ir) = self.entries[right];
            let dr = (vr - target).abs();
            if dr <= thresh {
                right += 1;
                out.push((dr, ir));
                had_extra = true;
            } else {
                break;
            }
        }
        if had_extra {
            out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
    }

    fn query_into(
        &self,
        target: f64,
        k: usize,
        exclude_idx: Option<usize>,
        tie_tol: f64,
        out: &mut Vec<(f64, usize)>,
    ) {
        out.clear();
        let m = self.entries.len();
        let pos = self.entries.partition_point(|&(v, _)| v < target);
        let mut left = pos;
        let mut right = pos;

        let next_left = |mut l: usize| -> Option<(usize, f64, usize)> {
            while l > 0 {
                l -= 1;
                let (v, idx) = self.entries[l];
                if Some(idx) != exclude_idx {
                    return Some((l, (target - v).abs(), idx));
                }
            }
            None
        };
        let next_right = |mut r: usize| -> Option<(usize, f64, usize)> {
            while r < m {
                let (v, idx) = self.entries[r];
                r += 1;
                if Some(idx) != exclude_idx {
                    return Some((r, (v - target).abs(), idx));
                }
            }
            None
        };

        // Gather the k closest candidates (already in non-decreasing distance order).
        while out.len() < k {
            match (next_left(left), next_right(right)) {
                (Some((nl, dl, il)), Some((nr, dr, ir))) => {
                    if dl <= dr {
                        left = nl;
                        out.push((dl, il));
                    } else {
                        right = nr;
                        out.push((dr, ir));
                    }
                }
                (Some((nl, dl, il)), None) => {
                    left = nl;
                    out.push((dl, il));
                }
                (None, Some((nr, dr, ir))) => {
                    right = nr;
                    out.push((dr, ir));
                }
                (None, None) => break,
            }
        }

        if out.len() < k {
            return;
        }
        let d_k = out[k - 1].0;
        let thresh = d_k + tie_tol * d_k.max(1.0);
        let mut had_extra = false;

        // Expand both sides to capture all ties within thresh.
        while let Some((nl, dl, il)) = next_left(left) {
            if dl <= thresh {
                left = nl;
                out.push((dl, il));
                had_extra = true;
            } else {
                break;
            }
        }
        while let Some((nr, dr, ir)) = next_right(right) {
            if dr <= thresh {
                right = nr;
                out.push((dr, ir));
                had_extra = true;
            } else {
                break;
            }
        }

        if had_extra {
            out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }
    }
}

// ---------------------------------------------------------------------------
// Multivariate exact KD-tree with guaranteed tie preservation
// ---------------------------------------------------------------------------

enum KdNode {
    Leaf {
        start: usize,
        end: usize,
    },
    Internal {
        dim: usize,
        split_val: f64,
        left: usize,
        right: usize,
    },
}

struct KdTree {
    dim: usize,
    /// Reordered candidate points flattened (`len * dim`), parallel to `orig_indices`.
    coords: Vec<f64>,
    orig_indices: Vec<usize>,
    nodes: Vec<KdNode>,
}

impl KdTree {
    const LEAF_SIZE: usize = 32;

    fn build(z_all: &[f64], dim: usize, candidate_indices: &[usize]) -> Self {
        let n_cand = candidate_indices.len();
        let mut perm: Vec<usize> = candidate_indices.to_vec();
        let mut nodes = Vec::with_capacity((n_cand / Self::LEAF_SIZE).saturating_mul(2).max(1));
        Self::build_rec(z_all, dim, &mut perm, 0, n_cand, &mut nodes);

        let mut coords = Vec::with_capacity(n_cand * dim);
        for &orig in &perm {
            coords.extend_from_slice(&z_all[orig * dim..(orig + 1) * dim]);
        }
        Self {
            dim,
            coords,
            orig_indices: perm,
            nodes,
        }
    }

    fn build_rec(
        z_all: &[f64],
        dim: usize,
        perm: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<KdNode>,
    ) -> usize {
        let count = end - start;
        if count <= Self::LEAF_SIZE {
            let id = nodes.len();
            nodes.push(KdNode::Leaf { start, end });
            return id;
        }

        // Split along the coordinate with the largest range in this subset.
        let mut best_dim = 0usize;
        let mut best_span = -1.0_f64;
        for d in 0..dim {
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &idx in &perm[start..end] {
                let v = z_all[idx * dim + d];
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let span = max_v - min_v;
            if span > best_span {
                best_span = span;
                best_dim = d;
            }
        }

        let mid = start + count / 2;
        let sub = &mut perm[start..end];
        let local_mid = mid - start;
        sub.select_nth_unstable_by(local_mid, |&a, &b| {
            z_all[a * dim + best_dim].total_cmp(&z_all[b * dim + best_dim])
        });
        let split_val = z_all[perm[mid] * dim + best_dim];

        let node_id = nodes.len();
        nodes.push(KdNode::Leaf { start: 0, end: 0 }); // placeholder
        let left = Self::build_rec(z_all, dim, perm, start, mid, nodes);
        let right = Self::build_rec(z_all, dim, perm, mid, end, nodes);
        nodes[node_id] = KdNode::Internal {
            dim: best_dim,
            split_val,
            left,
            right,
        };
        node_id
    }

    fn query_into(
        &self,
        target: &[f64],
        k: usize,
        exclude_idx: Option<usize>,
        tie_tol: f64,
        ws: &mut KnnWorkspace,
    ) {
        ws.top_k.clear();
        ws.collected.clear();
        self.search_node(0, target, k, exclude_idx, tie_tol, ws);

        if ws.top_k.len() < k {
            ws.collected
                .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            return;
        }
        let d_k = ws.top_k[k - 1];
        let final_bound = d_k + tie_tol * d_k.max(1.0);
        ws.collected.retain(|&(dist, _)| dist <= final_bound);
        ws.collected
            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    fn search_node(
        &self,
        node_id: usize,
        target: &[f64],
        k: usize,
        exclude_idx: Option<usize>,
        tie_tol: f64,
        ws: &mut KnnWorkspace,
    ) {
        match self.nodes[node_id] {
            KdNode::Leaf { start, end } => {
                let p = self.dim;
                let mut cur_bound = if ws.top_k.len() == k {
                    let dk = ws.top_k[k - 1];
                    dk + tie_tol * dk.max(1.0)
                } else {
                    f64::INFINITY
                };
                let mut cur_bound_sq = bound_sq_safe(cur_bound);

                for pos in start..end {
                    let orig_idx = self.orig_indices[pos];
                    if Some(orig_idx) == exclude_idx {
                        continue;
                    }
                    let pt = &self.coords[pos * p..(pos + 1) * p];
                    let dist_sq = sq_dist_unrolled4(target, pt);
                    if dist_sq > cur_bound_sq {
                        continue;
                    }
                    let dist = dist_sq.sqrt();
                    if dist <= cur_bound {
                        if ws.top_k.len() < k || dist < ws.top_k[k - 1] {
                            let ins = ws.top_k.partition_point(|&v| v < dist);
                            ws.top_k.insert(ins, dist);
                            if ws.top_k.len() > k {
                                ws.top_k.pop();
                            }
                            if ws.top_k.len() == k {
                                let dk = ws.top_k[k - 1];
                                cur_bound = dk + tie_tol * dk.max(1.0);
                                cur_bound_sq = bound_sq_safe(cur_bound);
                            }
                        }
                        ws.collected.push((dist, orig_idx));
                        if ws.collected.len() > 4 * k + 64 && ws.top_k.len() == k {
                            let bnd = cur_bound;
                            ws.collected.retain(|&(d, _)| d <= bnd);
                        }
                    }
                }
            }
            KdNode::Internal {
                dim,
                split_val,
                left,
                right,
            } => {
                let diff = target[dim] - split_val;
                let (near, far) = if diff <= 0.0 {
                    (left, right)
                } else {
                    (right, left)
                };
                self.search_node(near, target, k, exclude_idx, tie_tol, ws);
                let cur_bound = if ws.top_k.len() == k {
                    let dk = ws.top_k[k - 1];
                    dk + tie_tol * dk.max(1.0)
                } else {
                    f64::INFINITY
                };
                if diff.abs() <= cur_bound {
                    self.search_node(far, target, k, exclude_idx, tie_tol, ws);
                }
            }
        }
    }
}

/// Exact linear scan $k$-NN over contiguous packed candidate coordinates with tie preservation.
#[allow(clippy::too_many_arguments)]
fn brute_force_knn_packed_into(
    cand_coords: &[f64],
    candidates: &[usize],
    dim: usize,
    target: &[f64],
    k: usize,
    exclude_idx: Option<usize>,
    tie_tol: f64,
    ws: &mut KnnWorkspace,
) {
    ws.top_k.clear();
    ws.collected.clear();
    let mut cur_bound = f64::INFINITY;
    let mut cur_bound_sq = f64::INFINITY;

    for (pos, &orig_idx) in candidates.iter().enumerate() {
        if Some(orig_idx) == exclude_idx {
            continue;
        }
        let pt = &cand_coords[pos * dim..(pos + 1) * dim];
        let dist_sq = sq_dist_unrolled4(target, pt);
        if dist_sq > cur_bound_sq {
            continue;
        }
        let dist = dist_sq.sqrt();
        if dist <= cur_bound {
            if ws.top_k.len() < k || dist < ws.top_k[k - 1] {
                let ins = ws.top_k.partition_point(|&v| v < dist);
                ws.top_k.insert(ins, dist);
                if ws.top_k.len() > k {
                    ws.top_k.pop();
                }
                if ws.top_k.len() == k {
                    let dk = ws.top_k[k - 1];
                    cur_bound = dk + tie_tol * dk.max(1.0);
                    cur_bound_sq = bound_sq_safe(cur_bound);
                }
            }
            ws.collected.push((dist, orig_idx));
            if ws.collected.len() > 4 * k + 64 && ws.top_k.len() == k {
                let bnd = cur_bound;
                ws.collected.retain(|&(d, _)| d <= bnd);
            }
        }
    }
    if ws.top_k.len() < k {
        ws.collected
            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        return;
    }
    let d_k = ws.top_k[k - 1];
    let final_bound = d_k + tie_tol * d_k.max(1.0);
    ws.collected.retain(|&(d, _)| d <= final_bound);
    ws.collected
        .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
}

/// Unified metric space supporting 1D sorted search, KD-tree, and packed contiguous linear scan.
enum SearchSpace {
    Scalar1D { values: Vec<f64> },
    Multivariate { z_flat: Vec<f64>, dim: usize },
}

enum SearchIndex<'a> {
    Scalar1D {
        values: &'a [f64],
        index: SortedIndex1D,
    },
    Kd {
        z_flat: &'a [f64],
        dim: usize,
        tree: KdTree,
    },
    Brute {
        z_flat: &'a [f64],
        cand_coords: Vec<f64>,
        dim: usize,
        candidates: &'a [usize],
    },
}

impl SearchSpace {
    fn build_index<'a>(&'a self, candidates: &'a [usize]) -> SearchIndex<'a> {
        match self {
            Self::Scalar1D { values } => SearchIndex::Scalar1D {
                values,
                index: SortedIndex1D::build(values, candidates),
            },
            Self::Multivariate { z_flat, dim } => {
                if *dim <= 12 && candidates.len() >= 128 {
                    SearchIndex::Kd {
                        z_flat,
                        dim: *dim,
                        tree: KdTree::build(z_flat, *dim, candidates),
                    }
                } else {
                    let mut cand_coords = Vec::with_capacity(candidates.len() * (*dim));
                    for &orig in candidates {
                        cand_coords.extend_from_slice(&z_flat[orig * (*dim)..(orig + 1) * (*dim)]);
                    }
                    SearchIndex::Brute {
                        z_flat,
                        cand_coords,
                        dim: *dim,
                        candidates,
                    }
                }
            }
        }
    }
}

impl<'a> SearchIndex<'a> {
    fn query_unit_into(
        &self,
        unit_idx: usize,
        k: usize,
        exclude_self: bool,
        tie_tol: f64,
        ws: &mut KnnWorkspace,
    ) {
        let excl = if exclude_self { Some(unit_idx) } else { None };
        match self {
            Self::Scalar1D { values, index } => {
                index.query_into(values[unit_idx], k, excl, tie_tol, &mut ws.collected);
            }
            Self::Kd { z_flat, dim, tree } => {
                let pt = &z_flat[unit_idx * dim..(unit_idx + 1) * dim];
                tree.query_into(pt, k, excl, tie_tol, ws);
            }
            Self::Brute {
                z_flat,
                cand_coords,
                dim,
                candidates,
            } => {
                let pt = &z_flat[unit_idx * dim..(unit_idx + 1) * dim];
                brute_force_knn_packed_into(
                    cand_coords,
                    candidates,
                    *dim,
                    pt,
                    k,
                    excl,
                    tie_tol,
                    ws,
                );
            }
        }
    }

    fn batch_query(
        &self,
        query_indices: &[usize],
        k: usize,
        exclude_self: bool,
        tie_tol: f64,
    ) -> FlatMatches {
        let n_q = query_indices.len();
        // Fast O(N) sequential streaming self-query for 1D sorted indices (zero binary searches).
        if exclude_self {
            if let Self::Scalar1D { index, .. } = self {
                if n_q == index.entries.len() {
                    let n_threads = worker_count(n_q, 2048);
                    let mut tmp_ws = KnnWorkspace::with_capacity(k);
                    if n_threads == 1 {
                        let mut lens = vec![0usize; n_q];
                        let mut sorted_pairs = Vec::with_capacity(n_q * k);
                        let mut sorted_starts = vec![0usize; n_q];
                        let mut unit_to_pos = vec![usize::MAX; n_q];
                        // Map orig_idx using direct lookup when small, else binary/hash-free pair sort.
                        let _ = &mut unit_to_pos;
                        for (s_pos, &(_, _orig)) in index.entries.iter().enumerate() {
                            sorted_starts[s_pos] = sorted_pairs.len();
                            index.query_sorted_pos_into(s_pos, k, tie_tol, &mut tmp_ws.collected);
                            lens[s_pos] = tmp_ws.collected.len();
                            sorted_pairs.extend_from_slice(&tmp_ws.collected);
                        }
                        // Build mapping orig_idx -> s_pos via radix sort on (orig_idx, s_pos).
                        let mut map_pairs: Vec<(u64, u64)> = index
                            .entries
                            .iter()
                            .enumerate()
                            .map(|(s_pos, &(_, orig))| (orig as u64, s_pos as u64))
                            .collect();
                        let mut r_scratch = Vec::new();
                        radix_sort_u64_pairs(&mut map_pairs, &mut r_scratch);
                        let mut offsets = Vec::with_capacity(n_q + 1);
                        let mut pairs = Vec::with_capacity(sorted_pairs.len());
                        offsets.push(0);
                        // Since query_indices is strictly ascending (treated_idx / control_idx),
                        // verify directly and remap in O(N).
                        let mut ordered = true;
                        for i in 0..n_q {
                            if map_pairs[i].0 as usize != query_indices[i] {
                                ordered = false;
                                break;
                            }
                        }
                        if ordered {
                            for &(_, s_pos_u64) in &map_pairs {
                                let sp = s_pos_u64 as usize;
                                let st = sorted_starts[sp];
                                let ln = lens[sp];
                                pairs.extend_from_slice(&sorted_pairs[st..st + ln]);
                                offsets.push(pairs.len());
                            }
                            return FlatMatches { offsets, pairs };
                        }
                    } else {
                        type BatchPart = (Vec<usize>, Vec<(f64, usize)>);
                        let chunk_sz = n_q.div_ceil(n_threads);
                        let parts: Vec<BatchPart> = thread::scope(|s| {
                            let mut handles = Vec::with_capacity(n_threads);
                            for t in 0..n_threads {
                                let start = t * chunk_sz;
                                if start >= n_q {
                                    break;
                                }
                                let end = (start + chunk_sz).min(n_q);
                                handles.push(s.spawn(move || {
                                    let mut ws = KnnWorkspace::with_capacity(k);
                                    let mut local_lens = Vec::with_capacity(end - start);
                                    let mut local_pairs = Vec::with_capacity((end - start) * k);
                                    for s_pos in start..end {
                                        index.query_sorted_pos_into(
                                            s_pos,
                                            k,
                                            tie_tol,
                                            &mut ws.collected,
                                        );
                                        local_lens.push(ws.collected.len());
                                        local_pairs.extend_from_slice(&ws.collected);
                                    }
                                    (local_lens, local_pairs)
                                }));
                            }
                            let mut out = Vec::with_capacity(handles.len());
                            for h in handles {
                                if let Ok(p) = h.join() {
                                    out.push(p);
                                }
                            }
                            out
                        });
                        let total_pairs: usize = parts.iter().map(|(_, p)| p.len()).sum();
                        let mut sorted_starts = Vec::with_capacity(n_q);
                        let mut sorted_lens = Vec::with_capacity(n_q);
                        let mut sorted_pairs = Vec::with_capacity(total_pairs);
                        for (ll, lp) in parts {
                            let mut cur = sorted_pairs.len();
                            sorted_pairs.extend_from_slice(&lp);
                            for ln in ll {
                                sorted_starts.push(cur);
                                sorted_lens.push(ln);
                                cur += ln;
                            }
                        }
                        let mut map_pairs: Vec<(u64, u64)> = index
                            .entries
                            .iter()
                            .enumerate()
                            .map(|(s_pos, &(_, orig))| (orig as u64, s_pos as u64))
                            .collect();
                        let mut r_scratch = Vec::new();
                        radix_sort_u64_pairs(&mut map_pairs, &mut r_scratch);
                        let mut ordered = true;
                        for i in 0..n_q {
                            if map_pairs[i].0 as usize != query_indices[i] {
                                ordered = false;
                                break;
                            }
                        }
                        if ordered {
                            let mut offsets = Vec::with_capacity(n_q + 1);
                            let mut pairs = Vec::with_capacity(total_pairs);
                            offsets.push(0);
                            for &(_, s_pos_u64) in &map_pairs {
                                let sp = s_pos_u64 as usize;
                                let st = sorted_starts[sp];
                                let ln = sorted_lens[sp];
                                pairs.extend_from_slice(&sorted_pairs[st..st + ln]);
                                offsets.push(pairs.len());
                            }
                            return FlatMatches { offsets, pairs };
                        }
                    }
                }
            }
        }

        let n_threads = worker_count(n_q, 128);
        if n_threads == 1 {
            let mut ws = KnnWorkspace::with_capacity(k);
            let mut offsets = Vec::with_capacity(n_q + 1);
            let mut pairs = Vec::with_capacity(n_q * k);
            offsets.push(0);
            for &u in query_indices {
                self.query_unit_into(u, k, exclude_self, tie_tol, &mut ws);
                pairs.extend_from_slice(&ws.collected);
                offsets.push(pairs.len());
            }
            return FlatMatches { offsets, pairs };
        }
        type BatchPart = (Vec<usize>, Vec<(f64, usize)>);
        let chunk_sz = n_q.div_ceil(n_threads);
        let parts: Vec<BatchPart> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_sz;
                if start >= n_q {
                    break;
                }
                let end = (start + chunk_sz).min(n_q);
                let sub = &query_indices[start..end];
                handles.push(s.spawn(move || {
                    let mut ws = KnnWorkspace::with_capacity(k);
                    let mut local_lens = Vec::with_capacity(sub.len());
                    let mut local_pairs = Vec::with_capacity(sub.len() * k);
                    for &u in sub {
                        self.query_unit_into(u, k, exclude_self, tie_tol, &mut ws);
                        local_lens.push(ws.collected.len());
                        local_pairs.extend_from_slice(&ws.collected);
                    }
                    (local_lens, local_pairs)
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                if let Ok(part) = h.join() {
                    out.push(part);
                }
            }
            out
        });

        let total_pairs: usize = parts.iter().map(|(_, p)| p.len()).sum();
        let mut offsets = Vec::with_capacity(n_q + 1);
        let mut pairs = Vec::with_capacity(total_pairs);
        offsets.push(0);
        for (lens, local_pairs) in parts {
            let mut cur = pairs.len();
            pairs.extend_from_slice(&local_pairs);
            for len in lens {
                cur += len;
                offsets.push(cur);
            }
        }
        FlatMatches { offsets, pairs }
    }
}

fn validate_matching_config(data: &ObservationalData, config: &MatchingConfig) -> Result<()> {
    if config.estimand == Estimand::Ato {
        return Err(IpwError::InvalidParameter {
            name: "estimand".to_string(),
            detail: "Estimand::Ato is not supported for k-NN matching; use Ate, Att, or Atc"
                .to_string(),
        });
    }
    if config.n_matches == 0 {
        return Err(IpwError::InvalidParameter {
            name: "n_matches".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if config.variance_matches == 0 {
        return Err(IpwError::InvalidParameter {
            name: "variance_matches".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if !config.tie_tolerance.is_finite() || config.tie_tolerance < 0.0 {
        return Err(IpwError::InvalidParameter {
            name: "tie_tolerance".to_string(),
            detail: format!("must be finite and >= 0, got {}", config.tie_tolerance),
        });
    }
    if let Some(cal) = config.caliper {
        if !cal.is_finite() || cal <= 0.0 {
            return Err(IpwError::InvalidParameter {
                name: "caliper".to_string(),
                detail: format!("must be finite and > 0, got {cal}"),
            });
        }
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(IpwError::InvalidParameter {
            name: "alpha".to_string(),
            detail: format!("must lie strictly in (0, 1), got {}", config.alpha),
        });
    }

    let n1 = data.n_treated();
    let n0 = data.n_control();
    match config.estimand {
        Estimand::Ate => {
            if n1 < config.n_matches {
                return Err(IpwError::InsufficientMatches {
                    required: config.n_matches,
                    available: n1,
                    context: "ATE opposite-arm treated matches".to_string(),
                });
            }
            if n0 < config.n_matches {
                return Err(IpwError::InsufficientMatches {
                    required: config.n_matches,
                    available: n0,
                    context: "ATE opposite-arm control matches".to_string(),
                });
            }
        }
        Estimand::Att => {
            if n0 < config.n_matches {
                return Err(IpwError::InsufficientMatches {
                    required: config.n_matches,
                    available: n0,
                    context: "ATT opposite-arm control matches".to_string(),
                });
            }
        }
        Estimand::Atc => {
            if n1 < config.n_matches {
                return Err(IpwError::InsufficientMatches {
                    required: config.n_matches,
                    available: n1,
                    context: "ATC opposite-arm treated matches".to_string(),
                });
            }
        }
        Estimand::Ato => unreachable!(),
    }

    if n1 <= config.variance_matches {
        return Err(IpwError::InsufficientMatches {
            required: config.variance_matches + 1,
            available: n1,
            context: "within-arm variance matching on treated arm".to_string(),
        });
    }
    if n0 <= config.variance_matches {
        return Err(IpwError::InsufficientMatches {
            required: config.variance_matches + 1,
            available: n0,
            context: "within-arm variance matching on control arm".to_string(),
        });
    }
    Ok(())
}

fn build_search_space(
    data: &ObservationalData,
    precomputed_ps: Option<&PropensityModel>,
    config: &MatchingConfig,
) -> Result<(SearchSpace, Option<PropensityModel>)> {
    let n = data.n_obs();
    let p = data.n_features();
    let x_slice = data.x().as_slice();
    match config.metric {
        DistanceMetric::Mahalanobis => {
            let cov = sample_covariance(data.x())?;
            let l = cholesky_decompose(&cov)?;
            let mut z_flat = vec![0.0_f64; n * p];
            let n_threads = worker_count(n, 2048);
            if n_threads == 1 {
                for i in 0..n {
                    let row = &x_slice[i * p..(i + 1) * p];
                    forward_substitute_into(&l, row, &mut z_flat[i * p..(i + 1) * p])?;
                }
            } else {
                let chunk_rows = n.div_ceil(n_threads);
                let l_ref = &l;
                let results: Vec<Result<()>> = thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_threads);
                    let mut rest_z = z_flat.as_mut_slice();
                    let mut start = 0usize;
                    while start < n && !rest_z.is_empty() {
                        let take = chunk_rows.min(rest_z.len() / p);
                        let (z_chunk, tail) = rest_z.split_at_mut(take * p);
                        rest_z = tail;
                        let sub_x = &x_slice[start * p..(start + take) * p];
                        handles.push(s.spawn(move || -> Result<()> {
                            for local_i in 0..take {
                                let row = &sub_x[local_i * p..(local_i + 1) * p];
                                let dst = &mut z_chunk[local_i * p..(local_i + 1) * p];
                                forward_substitute_into(l_ref, row, dst)?;
                            }
                            Ok(())
                        }));
                        start += take;
                    }
                    let mut out = Vec::with_capacity(handles.len());
                    for h in handles {
                        match h.join() {
                            Ok(r) => out.push(r),
                            Err(_) => out.push(Err(IpwError::IoError {
                                message: "worker thread panicked in Mahalanobis whitening"
                                    .to_string(),
                            })),
                        }
                    }
                    out
                });
                for res in results {
                    res?;
                }
            }
            Ok((SearchSpace::Multivariate { z_flat, dim: p }, None))
        }
        DistanceMetric::InverseVariance => {
            // Row-major single-pass Welford mean/variance per column without strided allocations.
            let mut means = vec![0.0_f64; p];
            let mut m2 = vec![0.0_f64; p];
            for i in 0..n {
                let k_f = (i + 1) as f64;
                let row = &x_slice[i * p..(i + 1) * p];
                for j in 0..p {
                    let delta = row[j] - means[j];
                    means[j] += delta / k_f;
                    let delta2 = row[j] - means[j];
                    m2[j] += delta * delta2;
                }
            }
            let inv_df = 1.0 / ((n - 1) as f64);
            let mut inv_sd = Vec::with_capacity(p);
            for (j, &m2j) in m2.iter().enumerate().take(p) {
                let var = m2j * inv_df;
                if !var.is_finite() || var <= 0.0 {
                    return Err(IpwError::SingularMatrix {
                        context: format!(
                            "matching::InverseVariance zero-variance covariate column {j}"
                        ),
                    });
                }
                inv_sd.push(1.0 / var.sqrt());
            }
            let mut z_flat = Vec::with_capacity(n * p);
            for i in 0..n {
                let row = &x_slice[i * p..(i + 1) * p];
                for j in 0..p {
                    z_flat.push(row[j] * inv_sd[j]);
                }
            }
            Ok((SearchSpace::Multivariate { z_flat, dim: p }, None))
        }
        DistanceMetric::Euclidean => Ok((
            SearchSpace::Multivariate {
                z_flat: x_slice.to_vec(),
                dim: p,
            },
            None,
        )),
        DistanceMetric::PropensityScore => {
            let ps = match precomputed_ps {
                Some(model) => {
                    if model.propensity_scores.len() != n {
                        return Err(IpwError::DimensionMismatch {
                            expected: n,
                            actual: model.propensity_scores.len(),
                            context: "matching::PropensityScore propensity_scores".to_string(),
                        });
                    }
                    model.clone()
                }
                None => fit_propensity_logistic(data, &config.logistic_config)?,
            };
            let vals = ps.propensity_scores.clone();
            Ok((SearchSpace::Scalar1D { values: vals }, Some(ps)))
        }
        DistanceMetric::PropensityLogit => {
            let ps = match precomputed_ps {
                Some(model) => {
                    if model.linear_predictor.len() != n {
                        return Err(IpwError::DimensionMismatch {
                            expected: n,
                            actual: model.linear_predictor.len(),
                            context: "matching::PropensityLogit linear_predictor".to_string(),
                        });
                    }
                    model.clone()
                }
                None => fit_propensity_logistic(data, &config.logistic_config)?,
            };
            let vals = ps.linear_predictor.clone();
            Ok((SearchSpace::Scalar1D { values: vals }, Some(ps)))
        }
    }
}

fn fit_bias_regression_slopes(
    data: &ObservationalData,
    arm_indices: &[usize],
    weights: Option<&[f64]>,
) -> Result<Vec<f64>> {
    let gamma = qr_ols_indexed(data.x(), data.y(), arm_indices, None, true, weights)?;
    Ok(gamma[1..].to_vec())
}

/// Abadie & Imbens (2016, *Econometrica*) variance adjustment for matching on an
/// estimated logistic propensity score.
///
/// Reuses prebuilt search indices and within-arm neighbor lists when available,
/// and accumulates `c_vec`/`c_e1me`/`c_e2` directly from `data.x()` in parallel
/// without allocating `design_matrix` or the `N x k` `local_cov` buffer.
#[allow(clippy::too_many_arguments)]
fn compute_ai_2016_ps_se(
    data: &ObservationalData,
    ps: &PropensityModel,
    config: &MatchingConfig,
    treated_index: &SearchIndex<'_>,
    control_index: &SearchIndex<'_>,
    within_t: &FlatMatches,
    within_c: &FlatMatches,
    treated_idx: &[usize],
    control_idx: &[usize],
    retained: &[bool],
    tau_i: &[f64],
    tau_hat: f64,
    var_pop: f64,
) -> Result<f64> {
    let n = data.n_obs();
    let nf = n as f64;
    let d = data.d();
    let y = data.y();
    let p = data.n_features();
    let inc_int = ps.include_intercept;
    let k = p + usize::from(inc_int);
    let x_slice = data.x().as_slice();
    let e_hat = &ps.propensity_scores;

    let j_cov_t = config.variance_matches.max(2).min(treated_idx.len() - 1);
    let j_cov_c = config.variance_matches.max(2).min(control_idx.len() - 1);

    // Inline local Cov(X_tilde, Y | e_i, D = a) reducer accumulating directly into (acc1, acc2).
    // Note: intercept column 0 is constant 1.0, so its covariance with Y is identically 0.0.
    let accum_arm_cov = |arm_units: &[usize],
                         nbrs: &FlatMatches,
                         weight_fn: &(dyn Fn(f64) -> (f64, f64) + Sync)|
     -> (Vec<f64>, Vec<f64>) {
        let n_q = arm_units.len();
        let n_threads = worker_count(n_q, 2048);
        let run_chunk = |start: usize, end: usize, a1: &mut [f64], a2: &mut [f64]| {
            a1.fill(0.0);
            a2.fill(0.0);
            let mut mean_x = vec![0.0_f64; p];
            let mut diff_x = vec![0.0_f64; p];
            let mut cov_p = vec![0.0_f64; p];
            let off = usize::from(inc_int);
            for (pos, &u) in arm_units.iter().enumerate().take(end).skip(start) {
                let (w1, w2) = weight_fn(e_hat[u]);
                if w1 == 0.0 && w2 == 0.0 {
                    continue;
                }
                let nb = nbrs.get(pos);
                let m = 1 + nb.len();
                if m < 2 {
                    continue;
                }
                let mf = m as f64;
                let mut mean_y = y[u];
                let ru = &x_slice[u * p..(u + 1) * p];
                mean_x.copy_from_slice(ru);
                for &(_, j) in nb {
                    mean_y += y[j];
                    let rj = &x_slice[j * p..(j + 1) * p];
                    axpy_unrolled4(&mut mean_x, 1.0, rj);
                }
                mean_y /= mf;
                let inv_m = 1.0 / mf;
                for mx in mean_x.iter_mut().take(p) {
                    *mx *= inv_m;
                }

                cov_p.fill(0.0);
                let dy_u = y[u] - mean_y;
                for col in 0..p {
                    diff_x[col] = ru[col] - mean_x[col];
                }
                axpy_unrolled4(&mut cov_p, dy_u, &diff_x);
                for &(_, j) in nb {
                    let dy_j = y[j] - mean_y;
                    let rj = &x_slice[j * p..(j + 1) * p];
                    for col in 0..p {
                        diff_x[col] = rj[col] - mean_x[col];
                    }
                    axpy_unrolled4(&mut cov_p, dy_j, &diff_x);
                }
                let inv_df = 1.0 / ((m - 1) as f64);
                if w1 != 0.0 {
                    axpy_unrolled4(&mut a1[off..k], w1 * inv_df, &cov_p);
                }
                if w2 != 0.0 {
                    axpy_unrolled4(&mut a2[off..k], w2 * inv_df, &cov_p);
                }
            }
        };
        if n_threads == 1 {
            let mut a1 = vec![0.0_f64; k];
            let mut a2 = vec![0.0_f64; k];
            run_chunk(0, n_q, &mut a1, &mut a2);
            (a1, a2)
        } else {
            let chunk = n_q.div_ceil(n_threads);
            let active_t = n_q.div_ceil(chunk);
            let mut t1 = vec![0.0_f64; active_t * k];
            let mut t2 = vec![0.0_f64; active_t * k];
            let r_ref = &run_chunk;
            thread::scope(|s| {
                let mut rest1 = t1.as_mut_slice();
                let mut rest2 = t2.as_mut_slice();
                for t in 0..active_t {
                    let start = t * chunk;
                    let end = (start + chunk).min(n_q);
                    let (s1, tail1) = rest1.split_at_mut(k);
                    let (s2, tail2) = rest2.split_at_mut(k);
                    rest1 = tail1;
                    rest2 = tail2;
                    s.spawn(move || r_ref(start, end, s1, s2));
                }
            });
            let mut a1 = t1[..k].to_vec();
            let mut a2 = t2[..k].to_vec();
            for t in 1..active_t {
                axpy_unrolled4(&mut a1, 1.0, &t1[t * k..(t + 1) * k]);
                axpy_unrolled4(&mut a2, 1.0, &t2[t * k..(t + 1) * k]);
            }
            (a1, a2)
        }
    };

    let v_adj = match config.estimand {
        Estimand::Ate => {
            let owned_t;
            let t_nbrs = if j_cov_t == config.variance_matches {
                within_t
            } else {
                owned_t =
                    treated_index.batch_query(treated_idx, j_cov_t, true, config.tie_tolerance);
                &owned_t
            };
            let owned_c;
            let c_nbrs = if j_cov_c == config.variance_matches {
                within_c
            } else {
                owned_c =
                    control_index.batch_query(control_idx, j_cov_c, true, config.tie_tolerance);
                &owned_c
            };
            // Filter retained flags inline via arm unit index checks inside closures.
            let mut c_vec = vec![0.0_f64; k];
            let (ct, _) = accum_arm_cov(treated_idx, t_nbrs, &|ei| {
                if ei > 0.0 {
                    ((1.0 - ei) / ei, 0.0)
                } else {
                    (0.0, 0.0)
                }
            });
            let (cc, _) = accum_arm_cov(control_idx, c_nbrs, &|ei| {
                if 1.0 - ei > 0.0 {
                    (ei / (1.0 - ei), 0.0)
                } else {
                    (0.0, 0.0)
                }
            });
            // Subtract dropped units if any caliper dropped units.
            for col in 0..k {
                c_vec[col] = ct[col] + cc[col];
            }
            if retained.iter().any(|&r| !r) {
                let off = usize::from(inc_int);
                let mut mean_x = vec![0.0_f64; p];
                let mut diff_x = vec![0.0_f64; p];
                let mut cov_p = vec![0.0_f64; p];
                for (arm_units, nbrs) in [(treated_idx, t_nbrs), (control_idx, c_nbrs)] {
                    for (pos, &u) in arm_units.iter().enumerate() {
                        if retained[u] {
                            continue;
                        }
                        let ei = e_hat[u];
                        let wt = if d[u] == 1 {
                            if ei > 0.0 {
                                (1.0 - ei) / ei
                            } else {
                                0.0
                            }
                        } else if 1.0 - ei > 0.0 {
                            ei / (1.0 - ei)
                        } else {
                            0.0
                        };
                        if wt == 0.0 {
                            continue;
                        }
                        let nb = nbrs.get(pos);
                        let m = 1 + nb.len();
                        if m < 2 {
                            continue;
                        }
                        let mf = m as f64;
                        let mut mean_y = y[u];
                        let ru = &x_slice[u * p..(u + 1) * p];
                        mean_x.copy_from_slice(ru);
                        for &(_, j) in nb {
                            mean_y += y[j];
                            axpy_unrolled4(&mut mean_x, 1.0, &x_slice[j * p..(j + 1) * p]);
                        }
                        mean_y /= mf;
                        for mx in mean_x.iter_mut().take(p) {
                            *mx /= mf;
                        }
                        cov_p.fill(0.0);
                        let dy_u = y[u] - mean_y;
                        for col in 0..p {
                            diff_x[col] = ru[col] - mean_x[col];
                        }
                        axpy_unrolled4(&mut cov_p, dy_u, &diff_x);
                        for &(_, j) in nb {
                            let rj = &x_slice[j * p..(j + 1) * p];
                            for col in 0..p {
                                diff_x[col] = rj[col] - mean_x[col];
                            }
                            axpy_unrolled4(&mut cov_p, y[j] - mean_y, &diff_x);
                        }
                        axpy_unrolled4(&mut c_vec[off..k], -wt / ((m - 1) as f64), &cov_p);
                    }
                }
            }
            for cv in c_vec.iter_mut().take(k) {
                *cv /= nf;
            }
            let sol =
                solve_spd_exact(&ps.fisher_info, &c_vec).or_else(|_| ps.cov_mle.matvec(&c_vec))?;
            let quad = dot(&c_vec, &sol)?;
            (var_pop - quad).max(0.0)
        }
        Estimand::Att => {
            let owned_c;
            let c_nbrs = if j_cov_c == config.variance_matches {
                within_c
            } else {
                owned_c =
                    control_index.batch_query(control_idx, j_cov_c, true, config.tie_tolerance);
                &owned_c
            };
            let n1_ret = treated_idx.iter().filter(|&&i| retained[i]).count() as f64;
            let p_ret = n1_ret / nf;
            let (c_e1me, c_e2) = accum_arm_cov(control_idx, c_nbrs, &|ei| {
                if 1.0 - ei > 0.0 {
                    (ei, (ei * ei) / (1.0 - ei))
                } else {
                    (0.0, 0.0)
                }
            });
            let mut c2_raw = vec![0.0_f64; k];
            let off = usize::from(inc_int);
            for &i in treated_idx {
                if retained[i] {
                    let factor = (tau_i[i] - tau_hat) * (1.0 - e_hat[i]);
                    let row = &x_slice[i * p..(i + 1) * p];
                    if inc_int {
                        c2_raw[0] += factor;
                    }
                    axpy_unrolled4(&mut c2_raw[off..k], factor, row);
                }
            }
            let mut c_tot = vec![0.0_f64; k];
            let mut c_tau = vec![0.0_f64; k];
            for col in 0..k {
                c_tot[col] = (c2_raw[col] + c_e2[col]) / nf;
                c_tau[col] = (c2_raw[col] - c_e1me[col]) / nf;
            }
            let sol_tot =
                solve_spd_exact(&ps.fisher_info, &c_tot).or_else(|_| ps.cov_mle.matvec(&c_tot))?;
            let sol_tau =
                solve_spd_exact(&ps.fisher_info, &c_tau).or_else(|_| ps.cov_mle.matvec(&c_tau))?;
            let q_tot = dot(&c_tot, &sol_tot)?;
            let q_tau = dot(&c_tau, &sol_tau)?;
            (var_pop - q_tot / (p_ret * p_ret) + q_tau / (p_ret * p_ret)).max(0.0)
        }
        Estimand::Atc => {
            let owned_t;
            let t_nbrs = if j_cov_t == config.variance_matches {
                within_t
            } else {
                owned_t =
                    treated_index.batch_query(treated_idx, j_cov_t, true, config.tie_tolerance);
                &owned_t
            };
            let n0_ret = control_idx.iter().filter(|&&i| retained[i]).count() as f64;
            let q_ret = n0_ret / nf;
            let (c_e1me, c_1me2) = accum_arm_cov(treated_idx, t_nbrs, &|ei| {
                if ei > 0.0 {
                    let om = 1.0 - ei;
                    (om, (om * om) / ei)
                } else {
                    (0.0, 0.0)
                }
            });
            let mut c2_raw = vec![0.0_f64; k];
            let off = usize::from(inc_int);
            for &i in control_idx {
                if retained[i] {
                    let factor = (tau_i[i] - tau_hat) * e_hat[i];
                    let row = &x_slice[i * p..(i + 1) * p];
                    if inc_int {
                        c2_raw[0] += factor;
                    }
                    axpy_unrolled4(&mut c2_raw[off..k], factor, row);
                }
            }
            let mut c_tot = vec![0.0_f64; k];
            let mut c_tau = vec![0.0_f64; k];
            for col in 0..k {
                c_tot[col] = (c2_raw[col] - c_1me2[col]) / nf;
                c_tau[col] = (c2_raw[col] + c_e1me[col]) / nf;
            }
            let sol_tot =
                solve_spd_exact(&ps.fisher_info, &c_tot).or_else(|_| ps.cov_mle.matvec(&c_tot))?;
            let sol_tau =
                solve_spd_exact(&ps.fisher_info, &c_tau).or_else(|_| ps.cov_mle.matvec(&c_tau))?;
            let q_tot = dot(&c_tot, &sol_tot)?;
            let q_tau = dot(&c_tau, &sol_tau)?;
            (var_pop - q_tot / (q_ret * q_ret) + q_tau / (q_ret * q_ret)).max(0.0)
        }
        Estimand::Ato => unreachable!(),
    };

    Ok(v_adj.sqrt())
}

/// Estimate causal effects via Abadie & Imbens (2006/2011) $k$-NN matching with
/// optional regression bias correction and exact analytic variance.
///
/// Note: `Estimand::Ato` is not supported for $k$-NN matching and returns
/// [`IpwError::InvalidParameter`].
pub fn estimate_matching(
    data: &ObservationalData,
    config: &MatchingConfig,
) -> Result<MatchingEstimate> {
    estimate_matching_impl(data, None, config)
}

/// Estimate causal effects via Abadie & Imbens (2006/2011/2016) $k$-NN matching reusing
/// an already-fitted [`PropensityModel`] when `config.metric` is `PropensityScore` or
/// `PropensityLogit` (avoiding redundant first-stage logistic MLE in multi-estimator pipelines).
pub fn estimate_matching_from_propensity(
    data: &ObservationalData,
    propensity: &PropensityModel,
    config: &MatchingConfig,
) -> Result<MatchingEstimate> {
    estimate_matching_impl(data, Some(propensity), config)
}

fn estimate_matching_impl(
    data: &ObservationalData,
    precomputed_ps: Option<&PropensityModel>,
    config: &MatchingConfig,
) -> Result<MatchingEstimate> {
    validate_matching_config(data, config)?;

    let n = data.n_obs();
    let p = data.n_features();
    let y = data.y();
    let d = data.d();

    let treated_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 1).collect();
    let control_idx: Vec<usize> = (0..n).filter(|&i| d[i] == 0).collect();

    let (space, propensity) = build_search_space(data, precomputed_ps, config)?;
    let treated_index = space.build_index(&treated_idx);
    let control_index = space.build_index(&control_idx);

    // Opposite-arm nearest-neighbor matching stored in flat CSR buffers.
    let mut match_starts = vec![0usize; n];
    let mut match_lens = vec![0usize; n];
    let mut match_pairs: Vec<(f64, usize)> = Vec::with_capacity(n * config.n_matches);
    let mut retained = vec![false; n];
    let mut dropped_units = 0usize;

    let need_treated_queries = matches!(config.estimand, Estimand::Ate | Estimand::Att);
    let need_control_queries = matches!(config.estimand, Estimand::Ate | Estimand::Atc);

    if need_treated_queries {
        let raw_t =
            control_index.batch_query(&treated_idx, config.n_matches, false, config.tie_tolerance);
        for (pos, &u) in treated_idx.iter().enumerate() {
            let start = match_pairs.len();
            let raw = raw_t.get(pos);
            if let Some(cal) = config.caliper {
                for &(dist, idx) in raw {
                    if dist <= cal {
                        match_pairs.push((dist, idx));
                    }
                }
            } else {
                match_pairs.extend_from_slice(raw);
            }
            let len = match_pairs.len() - start;
            if len == 0 {
                dropped_units += 1;
            } else {
                retained[u] = true;
                match_starts[u] = start;
                match_lens[u] = len;
            }
        }
    }
    if need_control_queries {
        let raw_c =
            treated_index.batch_query(&control_idx, config.n_matches, false, config.tie_tolerance);
        for (pos, &u) in control_idx.iter().enumerate() {
            let start = match_pairs.len();
            let raw = raw_c.get(pos);
            if let Some(cal) = config.caliper {
                for &(dist, idx) in raw {
                    if dist <= cal {
                        match_pairs.push((dist, idx));
                    }
                }
            } else {
                match_pairs.extend_from_slice(raw);
            }
            let len = match_pairs.len() - start;
            if len == 0 {
                dropped_units += 1;
            } else {
                retained[u] = true;
                match_starts[u] = start;
                match_lens[u] = len;
            }
        }
    }

    let target_units: Vec<usize> = match config.estimand {
        Estimand::Ate => (0..n).filter(|&i| retained[i]).collect(),
        Estimand::Att => treated_idx
            .iter()
            .copied()
            .filter(|&i| retained[i])
            .collect(),
        Estimand::Atc => control_idx
            .iter()
            .copied()
            .filter(|&i| retained[i])
            .collect(),
        Estimand::Ato => unreachable!(),
    };
    if target_units.is_empty() {
        return Err(IpwError::InsufficientMatches {
            required: 1,
            available: 0,
            context: "all target units dropped by caliper".to_string(),
        });
    }

    // Compute match multiplicities K_M(i), K_M^(2)(i), pair distances, and uncorrected estimate.
    let mut match_counts = vec![0.0_f64; n];
    let mut match_counts_sq = vec![0.0_f64; n];
    let mut pair_dist_acc = NeumaierAccumulator::new();
    let mut pair_count = 0usize;
    let mut max_match_distance = 0.0_f64;
    let mut tau_uncorr = vec![0.0_f64; n];
    let mut uncorr_acc = NeumaierAccumulator::new();

    for &i in &target_units {
        let jm = &match_pairs[match_starts[i]..match_starts[i] + match_lens[i]];
        let m_f = jm.len() as f64;
        let inv_m = 1.0 / m_f;
        let inv_m2 = inv_m * inv_m;
        let mut sum_yj = 0.0_f64;
        for &(dist, j) in jm {
            match_counts[j] += inv_m;
            match_counts_sq[j] += inv_m2;
            pair_dist_acc.add(dist);
            pair_count += 1;
            if dist > max_match_distance {
                max_match_distance = dist;
            }
            sum_yj += y[j];
        }
        let mean_yj = sum_yj * inv_m;
        let ti = if d[i] == 1 {
            y[i] - mean_yj
        } else {
            mean_yj - y[i]
        };
        tau_uncorr[i] = ti;
        uncorr_acc.add(ti);
    }
    let mean_match_distance = if pair_count == 0 {
        0.0
    } else {
        pair_dist_acc.finish() / (pair_count as f64)
    };
    let estimate_uncorrected = uncorr_acc.finish() / (target_units.len() as f64);

    // Optional Abadie & Imbens (2011) regression bias correction.
    let mut tau_i = tau_uncorr.clone();
    let x_slice = data.x().as_slice();
    let (estimate_final, bias_correction) = match config.bias_adjust {
        BiasAdjustWeighting::None => (estimate_uncorrected, 0.0),
        BiasAdjustWeighting::UnweightedArm | BiasAdjustWeighting::MatchCountWeighted => {
            let need_gamma0 = matches!(config.estimand, Estimand::Ate | Estimand::Att);
            let need_gamma1 = matches!(config.estimand, Estimand::Ate | Estimand::Atc);

            let gamma0 = if need_gamma0 {
                let w0_opt: Option<Vec<f64>> = match config.bias_adjust {
                    BiasAdjustWeighting::MatchCountWeighted => {
                        Some(control_idx.iter().map(|&i| match_counts[i]).collect())
                    }
                    _ => None,
                };
                Some(fit_bias_regression_slopes(
                    data,
                    &control_idx,
                    w0_opt.as_deref(),
                )?)
            } else {
                None
            };
            let gamma1 = if need_gamma1 {
                let w1_opt: Option<Vec<f64>> = match config.bias_adjust {
                    BiasAdjustWeighting::MatchCountWeighted => {
                        Some(treated_idx.iter().map(|&i| match_counts[i]).collect())
                    }
                    _ => None,
                };
                Some(fit_bias_regression_slopes(
                    data,
                    &treated_idx,
                    w1_opt.as_deref(),
                )?)
            } else {
                None
            };

            let mut diff_buf = vec![0.0_f64; p];
            let mut bc_acc = NeumaierAccumulator::new();
            for &i in &target_units {
                let jm = &match_pairs[match_starts[i]..match_starts[i] + match_lens[i]];
                let xi = &x_slice[i * p..(i + 1) * p];
                let mut sum_imp = 0.0_f64;
                if d[i] == 1 {
                    let g0 = gamma0.as_ref().ok_or_else(|| IpwError::InvalidParameter {
                        name: "bias_adjust".to_string(),
                        detail: "missing control regression slopes".to_string(),
                    })?;
                    for &(_, j) in jm {
                        let xj = &x_slice[j * p..(j + 1) * p];
                        for col in 0..p {
                            diff_buf[col] = xi[col] - xj[col];
                        }
                        sum_imp += y[j] + dot_unrolled4(&diff_buf, g0);
                    }
                    let y0_tilde = sum_imp / (jm.len() as f64);
                    tau_i[i] = y[i] - y0_tilde;
                } else {
                    let g1 = gamma1.as_ref().ok_or_else(|| IpwError::InvalidParameter {
                        name: "bias_adjust".to_string(),
                        detail: "missing treated regression slopes".to_string(),
                    })?;
                    for &(_, j) in jm {
                        let xj = &x_slice[j * p..(j + 1) * p];
                        for col in 0..p {
                            diff_buf[col] = xi[col] - xj[col];
                        }
                        sum_imp += y[j] + dot_unrolled4(&diff_buf, g1);
                    }
                    let y1_tilde = sum_imp / (jm.len() as f64);
                    tau_i[i] = y1_tilde - y[i];
                }
                bc_acc.add(tau_i[i]);
            }
            let est_bc = bc_acc.finish() / (target_units.len() as f64);
            (est_bc, estimate_uncorrected - est_bc)
        }
    };

    // Within-arm nearest neighbors for conditional outcome variance sigma^2(x_i, D_i).
    let within_t = treated_index.batch_query(
        &treated_idx,
        config.variance_matches,
        true,
        config.tie_tolerance,
    );
    let within_c = control_index.batch_query(
        &control_idx,
        config.variance_matches,
        true,
        config.tie_tolerance,
    );

    let mut conditional_variances = vec![0.0_f64; n];
    for (pos, &u) in treated_idx.iter().enumerate() {
        let nbrs = within_t.get(pos);
        let lj = nbrs.len() as f64;
        let mean_y: f64 = nbrs.iter().map(|&(_, j)| y[j]).sum::<f64>() / lj;
        let diff = y[u] - mean_y;
        conditional_variances[u] = (lj / (lj + 1.0)) * diff * diff;
    }
    for (pos, &u) in control_idx.iter().enumerate() {
        let nbrs = within_c.get(pos);
        let lj = nbrs.len() as f64;
        let mean_y: f64 = nbrs.iter().map(|&(_, j)| y[j]).sum::<f64>() / lj;
        let diff = y[u] - mean_y;
        conditional_variances[u] = (lj / (lj + 1.0)) * diff * diff;
    }

    // Exact Abadie & Imbens (2006) population and sample variance estimators.
    let (
        var_pop,
        var_sample,
        implied_w_treated,
        implied_w_control,
        n_matched_treated,
        n_matched_control,
    ) = match config.estimand {
        Estimand::Ate => {
            let n_eff = target_units.len() as f64;
            let mut pop_acc = NeumaierAccumulator::new();
            let mut samp_acc = NeumaierAccumulator::new();
            let mut wt = vec![0.0_f64; n];
            let mut wc = vec![0.0_f64; n];
            let mut nt_ret = 0usize;
            let mut nc_ret = 0usize;
            for i in 0..n {
                let km = match_counts[i];
                let km2 = match_counts_sq[i];
                let s2 = conditional_variances[i];
                if retained[i] {
                    let dt = tau_i[i] - estimate_final;
                    pop_acc.add(dt * dt + (km * km + 2.0 * km - km2) * s2);
                    samp_acc.add((1.0 + km) * (1.0 + km) * s2);
                    if d[i] == 1 {
                        nt_ret += 1;
                        wt[i] = 1.0 + km;
                    } else {
                        nc_ret += 1;
                        wc[i] = 1.0 + km;
                    }
                } else if km > 0.0 {
                    // Unit dropped as target under caliper but still used as a match for opposite arm.
                    pop_acc.add((km * km - km2) * s2);
                    samp_acc.add(km * km * s2);
                    if d[i] == 1 {
                        wt[i] = km;
                    } else {
                        wc[i] = km;
                    }
                }
            }
            let inv_n2 = 1.0 / (n_eff * n_eff);
            (
                pop_acc.finish() * inv_n2,
                samp_acc.finish() * inv_n2,
                wt,
                wc,
                nt_ret,
                nc_ret,
            )
        }
        Estimand::Att => {
            let n1_eff = target_units.len() as f64;
            let mut pop_acc = NeumaierAccumulator::new();
            let mut samp_acc = NeumaierAccumulator::new();
            let mut wt = vec![0.0_f64; n];
            let mut wc = vec![0.0_f64; n];
            let mut nc_used = 0usize;
            for &i in &treated_idx {
                if retained[i] {
                    let dt = tau_i[i] - estimate_final;
                    pop_acc.add(dt * dt);
                    samp_acc.add(conditional_variances[i]);
                    wt[i] = 1.0;
                }
            }
            for &i in &control_idx {
                let km = match_counts[i];
                let km2 = match_counts_sq[i];
                if km > 0.0 {
                    nc_used += 1;
                    let s2 = conditional_variances[i];
                    pop_acc.add((km * km - km2) * s2);
                    samp_acc.add(km * km * s2);
                    wc[i] = km;
                }
            }
            let inv_n12 = 1.0 / (n1_eff * n1_eff);
            (
                pop_acc.finish() * inv_n12,
                samp_acc.finish() * inv_n12,
                wt,
                wc,
                target_units.len(),
                nc_used,
            )
        }
        Estimand::Atc => {
            let n0_eff = target_units.len() as f64;
            let mut pop_acc = NeumaierAccumulator::new();
            let mut samp_acc = NeumaierAccumulator::new();
            let mut wt = vec![0.0_f64; n];
            let mut wc = vec![0.0_f64; n];
            let mut nt_used = 0usize;
            for &i in &control_idx {
                if retained[i] {
                    let dt = tau_i[i] - estimate_final;
                    pop_acc.add(dt * dt);
                    samp_acc.add(conditional_variances[i]);
                    wc[i] = 1.0;
                }
            }
            for &i in &treated_idx {
                let km = match_counts[i];
                let km2 = match_counts_sq[i];
                if km > 0.0 {
                    nt_used += 1;
                    let s2 = conditional_variances[i];
                    pop_acc.add((km * km - km2) * s2);
                    samp_acc.add(km * km * s2);
                    wt[i] = km;
                }
            }
            let inv_n02 = 1.0 / (n0_eff * n0_eff);
            (
                pop_acc.finish() * inv_n02,
                samp_acc.finish() * inv_n02,
                wt,
                wc,
                nt_used,
                target_units.len(),
            )
        }
        Estimand::Ato => unreachable!(),
    };

    let se_ai_population = var_pop.max(0.0).sqrt();
    let se_ai_sample = var_sample.max(0.0).sqrt();

    let se_ai_2016_ps = if let Some(ref ps) = propensity {
        Some(compute_ai_2016_ps_se(
            data,
            ps,
            config,
            &treated_index,
            &control_index,
            &within_t,
            &within_c,
            &treated_idx,
            &control_idx,
            &retained,
            &tau_i,
            estimate_final,
            var_pop,
        )?)
    } else {
        None
    };

    let inference_population =
        InferenceSummary::from_estimate_se(estimate_final, se_ai_population, config.alpha)?;
    let inference_sample =
        InferenceSummary::from_estimate_se(estimate_final, se_ai_sample, config.alpha)?;

    Ok(MatchingEstimate {
        estimand: config.estimand,
        metric: config.metric,
        n_matches: config.n_matches,
        variance_matches: config.variance_matches,
        bias_adjust: config.bias_adjust,
        estimate_uncorrected,
        bias_correction,
        inference_population,
        inference_sample,
        se_ai_population,
        se_ai_sample,
        se_ai_2016_ps,
        n_matched_treated,
        n_matched_control,
        dropped_units,
        match_counts,
        match_counts_sq,
        implied_w_treated,
        implied_w_control,
        conditional_variances,
        mean_match_distance,
        max_match_distance,
        propensity,
    })
}
