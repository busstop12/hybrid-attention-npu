"""
wkv7_chunked_reference.py
=========================
CANONICAL reference implementation of the chunked-parallel matrix form of the
RWKV-7 / GDN "DPLR" (Diagonal-Plus-Low-Rank, rank-1) wkv7 scan.

This is the executable companion to `wkv7_matrix_form.md`. It is the verified
chunked rewrite of the ground-truth scalar kernel (`wkv7_groundtruth.scalar_scan`),
which is itself a line-for-line transcription of the validated C kernel
(htp-ops-lib-wkv7/src/dsp/ops/rwkv_wkv7.c).

Conventions (single head, single sequence):
    State S is [d, d], S[i, j]:  i = value/output dim, j = key dim.
    Per-token vectors r, w, k, v, a, b are length d; stacked over a chunk -> [L, d].

Per-token recurrence (verified EXACT, ~1e-15, see matrix_scan in groundtruth):
    M_t = diag(w_t) + a_t b_t^T        # d x d, acts on the KEY dim (right-multiply)
    S_t = S_{t-1} M_t + v_t k_t^T      # linear recurrence in S
    o_t = S_t r_t                      # read out with the query r_t

Key identity that makes the chunk parallel: expanding M_t gives a 2-source GLA
recurrence. With u_t := S_{t-1} a_t   (the kernel's "sa" vector, [d]):
    S_t = S_{t-1} diag(w_t) + u_t b_t^T + v_t k_t^T,   o_t = S_t r_t.
The ONLY cross-token coupling left is u_t (it reads the running state), and the
u_t's solve a single L x L lower-triangular system per chunk.

Every matmul below is tagged [HMX] (matrix-matrix, maps to the matrix engine) or
[HVX] (elementwise / cumprod / O(L^2) triangular solve, stays on the vector unit).
See wkv7_matrix_form.md for the full derivation and shape table.
"""
import os
import sys

import numpy as np

# Import the ground truth from this file's own directory (relocatable).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wkv7_groundtruth import scalar_scan, rand_inputs, maxdiff


def _tri_inv_fwd(Lstrict):
    """T_tri = (I - Lstrict)^{-1} for a strictly-lower-triangular Lstrict, [L,L].

    DeltaNet UT-transform forward substitution. Because Lstrict is strictly lower
    (nilpotent), (I - Lstrict) is unit-lower-triangular and always invertible.
    Row recurrence (NO matmul; O(L^2) row dot-products, runs on [HVX]):
        T[i, :] = e_i + sum_{j<i} Lstrict[i, j] * T[j, :]
    Matches np.linalg.inv to 0..2e-16.
    """
    L = Lstrict.shape[0]
    Tinv = np.eye(L, dtype=np.float64)
    for i in range(1, L):
        Tinv[i, :] += Lstrict[i, :i] @ Tinv[:i, :]      # accumulate already-solved rows
    return Tinv


def dplr_chunk(r, w, k, v, a, b, S0):
    """Process ONE chunk of length L.

    Inputs : r, w, k, v, a, b  each [L, d];  S0 [d, d] = incoming chunk state.
    Returns: out [L, d] (this chunk's outputs), S_final [d, d] (state to carry).

    Numbered blocks below match the sections of wkv7_matrix_form.md.
    """
    L, d = r.shape

    # ---- (1) Cumulative decay + decay-normalization --------------- [HVX]
    # W_t = prod_{u<=t} w_u  (running product of the diagonal gate); W[t-1] holds W_t.
    W = np.cumprod(w, axis=0)                # [L,d]  W_t = prod_{u<=t} w_u   (sequential)
    Wprev = np.ones_like(W)                  # W_0 = 1 (decay state BEFORE the chunk)
    Wprev[1:] = W[:-1]                       # Wprev_t = W_{t-1}
    khat = k / W                             # khat_s = k_s / W_s   (decay-normalized key)
    bhat = b / W                             # bhat_s = b_s / W_s   (decay-normalized b)
    ahat = Wprev * a                         # ahat_t = W_{t-1} * a_t (a acts on S_{t-1})
    qhat = W * r                             # qhat_t = W_t * r_t   (decay-folded query)

    # ---- (2) Triangular solve for U = [u_t],  u_t = S_{t-1} a_t ----
    # Strictly-lower [L,L] interaction matrices (s < t): how token t's a "sees"
    # token s's b and k. tril(.,k=-1) drops the diagonal AND upper part (future).
    Ab = np.tril(ahat @ bhat.T, k=-1)        # [HMX] [L,d]@[d,L]->[L,L], then strict tril
    Ak = np.tril(ahat @ khat.T, k=-1)        # [HMX] [L,d]@[d,L]->[L,L], then strict tril
    # (I - Ab) U = ahat @ S0^T + Ak @ V   =>   U = (I - Ab)^{-1} (rhs).
    T_tri = _tri_inv_fwd(Ab)                 # [HVX] (I - Ab)^{-1}, unit lower-tri, O(L^2)
    rhs = ahat @ S0.T + Ak @ v               # [HMX] ahat@S0^T [L,d]@[d,d] + Ak@V [L,L]@[L,d]
    U = T_tri @ rhs                          # [HMX] [L,L]@[L,d]->[L,d]   (the u_t stacked)

    # ---- (3) Outputs:  o = o_inter (from S0) + o_intra (within chunk) ----
    o_inter = qhat @ S0.T                    # [HMX] [L,d]@[d,d]->[L,d]   inter-chunk read
    # Intra-chunk attention. tril WITH diagonal (s <= t): token t reads its own
    # contribution and all earlier ones.
    Qb = np.tril(qhat @ bhat.T)              # [HMX] [L,d]@[d,L]->[L,L], then tril incl diag
    Qk = np.tril(qhat @ khat.T)              # [HMX] [L,d]@[d,L]->[L,L], then tril incl diag
    out = o_inter + Qb @ U + Qk @ v          # [HMX] two [L,L]@[L,d]->[L,d], summed

    # ---- (4) Chunk-end state to carry forward --------------------------
    WL = W[-1]                               # [d]  total chunk decay W_L = prod_{u<=L} w_u
    Bfold = bhat * WL[None, :]               # [HVX] re-apply decay: bhat_s * W_L
    Kfold = khat * WL[None, :]               # [HVX] khat_s * W_L
    # S_L = S0 .* W_L + U^T @ (bhat*W_L) + V^T @ (khat*W_L)
    S_final = S0 * WL[None, :] + U.T @ Bfold + v.T @ Kfold   # [HMX] two [d,L]@[L,d]->[d,d]
    return out, S_final


def chunked_scan(r, w, k, v, a, b, S0, L):
    """Full chunked DPLR/RWKV-7 scan.

    Splits the T tokens into chunks of length L, processing each with dplr_chunk
    and carrying ONLY the d x d state S across chunk boundaries. Reproduces
    scalar_scan to machine precision.
    """
    T, d = r.shape
    S = S0.astype(np.float64).copy()
    out = np.zeros((T, d), dtype=np.float64)
    for c0 in range(0, T, L):                # iterate chunks; serial in chunk index
        c1 = min(c0 + L, T)                  # last chunk may be shorter than L
        o, S = dplr_chunk(r[c0:c1], w[c0:c1], k[c0:c1], v[c0:c1],
                          a[c0:c1], b[c0:c1], S)   # carry S forward
        out[c0:c1] = o
    return out, S


# --------------------------------------------------------------------------- #
# Self-test: compare against the ground-truth scalar_scan over many shapes /  #
# seeds / input regimes. PASS only if every case is < 1e-5.                    #
# --------------------------------------------------------------------------- #
def _rand_big(T, d, seed):
    """Big-delta stress: a,b ~ U(-0.3,0.3) (large rank-1 / delta term).
    This is the worst case for the chunked form (largest 1/W amplification)."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((T, d)); k = rng.standard_normal((T, d))
    v = rng.standard_normal((T, d)); w = rng.uniform(0.85, 0.999, (T, d))
    a = rng.uniform(-0.3, 0.3, (T, d)); b = rng.uniform(-0.3, 0.3, (T, d))
    S0 = rng.standard_normal((d, d)) * 0.1
    return r, w, k, v, a, b, S0


if __name__ == "__main__":
    # Shapes: include L=1 (decode), L>T (single short chunk), L not dividing T,
    # single-chunk == whole-seq, d=128 (= head_size, one HMX tile dim), multi-chunk.
    cases = [(8, 4, 4), (16, 8, 4), (17, 8, 4), (12, 16, 3),
             (6, 32, 2), (32, 128, 16), (10, 5, 1), (64, 128, 32)]
    TOL = 1e-5
    ok = True

    print(f"{'case':>20}  {'out diff':>12}  {'state diff':>12}  status")
    print("-- standard inputs (a,b ~ U(-0.05,0.05)) " + "-" * 30)
    worst_std = 0.0
    for (T, d, L) in cases:
        wo = ws = 0.0
        for seed in range(5):
            ins = rand_inputs(T, d, seed)
            o_ref, S_ref = scalar_scan(*ins)
            o_c, S_c = chunked_scan(*ins, L)
            wo = max(wo, maxdiff(o_ref, o_c)); ws = max(ws, maxdiff(S_ref, S_c))
        worst_std = max(worst_std, wo, ws)
        st = "OK" if max(wo, ws) < TOL else "FAIL"
        ok &= max(wo, ws) < TOL
        print(f"T={T:>3} d={d:>3} L={L:>3}  {wo:12.2e}  {ws:12.2e}  {st}")

    print("-- big-delta stress (a,b ~ U(-0.3,0.3)) " + "-" * 32)
    worst_big = 0.0
    big_ok = True
    for (T, d, L) in cases:
        wo = ws = 0.0
        for seed in range(5):
            ins = _rand_big(T, d, seed)
            o_ref, S_ref = scalar_scan(*ins)
            o_c, S_c = chunked_scan(*ins, L)
            wo = max(wo, maxdiff(o_ref, o_c)); ws = max(ws, maxdiff(S_ref, S_c))
        worst_big = max(worst_big, wo, ws)
        st = "OK" if max(wo, ws) < TOL else "FAIL"
        big_ok &= max(wo, ws) < TOL
        print(f"T={T:>3} d={d:>3} L={L:>3}  {wo:12.2e}  {ws:12.2e}  {st}")

    print("-" * 64)
    print(f"worst standard diff  = {worst_std:.2e}")
    print(f"worst big-delta diff = {worst_big:.2e}")
    print(f"ALL STANDARD < 1e-5  : {ok}")
    print(f"BIG-DELTA   < 1e-5   : {big_ok}")
    print(f"OVERALL PASS         : {ok and big_ok}")
