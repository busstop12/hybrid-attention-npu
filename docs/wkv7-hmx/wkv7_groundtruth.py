"""
Ground-truth reference for the GDN/RWKV-7 wkv7 recurrent scan, transcribed
*directly* from the validated scalar kernel:

  htp-ops-lib-wkv7/src/dsp/ops/rwkv_wkv7.c  (portable path)
  llama.cpp-npu .../htp-cpu-impl.c  ggml_compute_forward_rwkv_wkv7

Single head, single sequence (the per-head/per-seq structure is just
independent replication + state reset at sequence boundaries, already
validated on-device). State S is [d, d], indexed S[i][j]:
  i = value/output dim, j = key dim.
Per-token vectors r,w,k,v,a,b are length d.

This file is the EXECUTABLE SPEC. Any matrix / chunked formulation must
reproduce scalar_scan(...) to < 1e-5 on random inputs.
"""
import numpy as np


def scalar_scan(r, w, k, v, a, b, S0):
    """Exact transcription of the triple loop in the C kernel.
    r,w,k,v,a,b: [T, d].  S0: [d, d] (S[i][j]).
    Returns out[T, d] and final state S[d, d]."""
    T, d = r.shape
    S = S0.astype(np.float64).copy()
    out = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        Sprev = S  # row i's sa reads old row i before that row is overwritten;
                   # rows are independent, so reading from S in place == S_prev.
        Snew = np.zeros((d, d))
        for i in range(d):
            sa = 0.0
            for j in range(d):
                sa += a[t, j] * Sprev[i, j]          # sa[i] = (S_prev @ a_t)[i]
            vi = v[t, i]
            res = 0.0
            for j in range(d):
                Snew[i, j] = Sprev[i, j] * w[t, j] + vi * k[t, j] + sa * b[t, j]
                res += Snew[i, j] * r[t, j]
            out[t, i] = res
        S = Snew
    return out, S


def matrix_scan(r, w, k, v, a, b, S0):
    """Per-token MATRIX form.
        M_t   = diag(w_t) + a_t b_t^T          (d x d, acts on key dim)
        S_t   = S_{t-1} M_t + v_t k_t^T        (linear recurrence in S)
        o_t   = S_t r_t
    """
    T, d = r.shape
    S = S0.astype(np.float64).copy()
    out = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        M = np.diag(w[t]) + np.outer(a[t], b[t])   # M[l][j] = dlj*w[j] + a[l]b[j]
        S = S @ M + np.outer(v[t], k[t])           # S_cur[i][j]
        out[t] = S @ r[t]                          # o[i] = sum_j S[i][j] r[j]
    return out, S


def matrix_scan_unsubst(r, w, k, v, a, b, S0):
    """Per-token matrix form, sa kept explicit (mirrors the kernel's two passes)."""
    T, d = r.shape
    S = S0.astype(np.float64).copy()
    out = np.zeros((T, d), dtype=np.float64)
    for t in range(T):
        sa = S @ a[t]                                          # [d] over value dim
        S = S * w[t][None, :] + np.outer(v[t], k[t]) + np.outer(sa, b[t])
        out[t] = S @ r[t]
    return out, S


def rand_inputs(T, d, seed):
    rng = np.random.default_rng(seed)
    # realistic-ish scales: w in (0,1) decay, a,b small (L2-normed khat), k,v,r O(1)
    r = rng.standard_normal((T, d))
    k = rng.standard_normal((T, d))
    v = rng.standard_normal((T, d))
    w = rng.uniform(0.85, 0.999, (T, d))
    a = rng.uniform(-0.05, 0.05, (T, d))
    b = rng.uniform(-0.05, 0.05, (T, d))
    S0 = rng.standard_normal((d, d)) * 0.1
    return r, w, k, v, a, b, S0


def maxdiff(x, y):
    return float(np.max(np.abs(x - y)))


if __name__ == "__main__":
    print(f"{'case':>16}  {'matrix':>12}  {'unsubst':>12}")
    for (T, d, seed) in [(8, 4, 0), (16, 8, 1), (12, 16, 2), (5, 32, 3), (20, 6, 4)]:
        ins = rand_inputs(T, d, seed)
        o_ref, S_ref = scalar_scan(*ins)
        o_m, S_m = matrix_scan(*ins)
        o_u, S_u = matrix_scan_unsubst(*ins)
        dm = max(maxdiff(o_ref, o_m), maxdiff(S_ref, S_m))
        du = max(maxdiff(o_ref, o_u), maxdiff(S_ref, S_u))
        print(f"T={T:>3} d={d:>3} s={seed}  {dm:12.2e}  {du:12.2e}")
    print("\nPASS if all < 1e-10 (these are exact algebraic rewrites).")
