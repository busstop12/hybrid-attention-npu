# wkv7 (GDN / RWKV-7 DPLR) — Verified Matrix Form

**Purpose.** This is the math/design foundation for an HMX kernel of the RWKV-7 / GDN
"DPLR" (Diagonal-Plus-Low-Rank, rank-1) `wkv7` scan. It states the computation
*correctly in matrix form* — first per-token, then chunked-parallel — with every
matmul tagged for the matrix engine (`[HMX]`) vs. the vector unit (`[HVX]`). It is the
written spec; the executable companion is
`wkv7_chunked_reference.py`, verified against the ground-truth scalar kernel.

**Status.** Both forms are numerically verified against the ground-truth scalar scan
(`wkv7_groundtruth.scalar_scan`, a line-for-line transcription of the validated C
kernel `htp-ops-lib-wkv7/src/dsp/ops/rwkv_wkv7.c`):

- Per-token matrix form (`matrix_scan`): **exact**, ~1e-15.
- Chunked-parallel form (`wkv7_chunked_reference.py`): machine precision across 16
  shape/regime cells × 5 seeds (incl. `L=1` decode, `L>T`, `L∤T`, single-chunk,
  `d=128`, multi-chunk; standard and big-delta `a,b~U(-0.3,0.3)` regimes). Worst
  case **5.29e-13**, seven orders of magnitude under the 1e-5 acceptance bound. An
  independent re-derivation reproduced the same result across a 520-case sweep
  (worst 6.25e-13).

---

## Notation and conventions

Single head, single sequence. (Multi-head / multi-sequence is independent replication
plus state reset at sequence boundaries, already validated on-device.)

| Symbol | Shape | Meaning |
|---|---|---|
| `d` | scalar | head size (= key dim = value dim). On the target SoC `d = 128`. |
| `T` | scalar | sequence length (chunk-parallel only matters for prefill, `T>1`). |
| `S` | `[d,d]` | recurrent state, `S[i,j]`: `i` = value/output dim, `j` = key dim. |
| `r_t,w_t,k_t,v_t,a_t,b_t` | `[d]` | per-token receptance, decay (gate), key, value, and the rank-1 DPLR pair `(a,b)`. |
| `L` | scalar | chunk length (design parameter, see roofline note). |

Stacking a chunk's `L` tokens row-wise gives `[L,d]` matrices (`R,W,K,V,A,B`, etc.).
`diag(w)` is the `d×d` diagonal matrix; `xᵀ` is transpose; `⊙` is elementwise (Hadamard).
`tril(·)` keeps the lower triangle (`k=-1` = strictly lower, drops the diagonal).

---

## (a) Per-token matrix recurrence — *verified exact*

The kernel's triple loop is exactly this linear recurrence in `S`:

```
M_t = diag(w_t) + a_t b_tᵀ          # d×d transition, acts on the KEY dim (right-multiply)
S_t = S_{t-1} M_t + v_t k_tᵀ        # state update
o_t = S_t r_t                       # readout with the query/receptance r_t
```

`M_t = diag(w_t) + a_t b_tᵀ` is **diagonal-plus-rank-1** — the "DPLR" structure. The
state is right-multiplied by `M_t` (the low-rank/decay acts on the key dim `j`), and a
fresh rank-1 `v_t k_tᵀ` is added each step. Verified to ~1e-15 (`matrix_scan` in
`wkv7_groundtruth.py`). This per-token form is correct but **serial** and made of
matrix–vector products — exactly what we want to convert to matrix–matrix products.

### The key rewrite: DPLR → 2-source GLA

Expanding `M_t` and naming the state-coupled vector
**`u_t := S_{t-1} a_t`** (this is the kernel's `sa` vector, `[d]`):

```
S_t = S_{t-1} diag(w_t) + u_t b_tᵀ + v_t k_tᵀ ,     o_t = S_t r_t
```

This is a **pure gated-linear-attention (GLA) recurrence with two outer-product
sources** per step: `(u_t, b_t)` and `(v_t, k_t)`. The diagonal gate `diag(w_t)`
multiplies `S_{t-1}` columnwise. The only remaining coupling to the running state is
through `u_t` — and the `u_t`'s within a chunk satisfy a single lower-triangular
linear system. That is what makes the chunk embarrassingly matmul-friendly.

---

## (b) Chunked-parallel (DPLR) form

Process the sequence in chunks of length `L`. `S_0` is the incoming chunk state
(`d×d`), tokens are indexed `t = 1..L` within the chunk. Only the `d×d` state crosses
chunk boundaries. All four blocks below are implemented in `dplr_chunk()`.

### (1) Cumulative decay and decay-normalization — `[HVX]`

Fold the per-step diagonal gate into a running product so each token can be expressed
relative to a common origin (the chunk start). With `W_0 = 1`:

```
W_t     = ∏_{u=1..t} w_u            # [L,d] cumulative decay (cumprod over time)   [HVX]
Wprev_t = W_{t-1}                    # decay accumulated BEFORE token t
khat_s  = k_s / W_s                  # decay-normalized key      [HVX, division]
bhat_s  = b_s / W_s                  # decay-normalized b        [HVX, division]
ahat_t  = W_{t-1} ⊙ a_t             # a_t multiplies S_{t-1} (decay up to t-1)     [HVX]
qhat_t  = W_t ⊙ r_t                 # decay-folded query        [HVX]
```

Intuition: a contribution deposited at step `s` and read at step `t>s` is attenuated
by `∏_{s<u≤t} w_u = W_t / W_s`. Splitting that ratio as `(1/W_s)` on the source side
(`khat,bhat`) and `W_t` on the read side (`qhat`) turns every pairwise decay into a
plain dot product — no per-pair exponentials. `cumprod` is the one inherently
sequential step here, but it is `O(L·d)` elementwise, not a matmul.

### (2) The `L×L` triangular system for `U = [u_t]` — solve is `[HVX]`, products `[HMX]`

Unroll `u_t = S_{t-1} a_t` over the recurrence back to `S_0`. Each earlier source
`(u_s,b_s)` and `(v_s,k_s)` with `s<t` contributes, weighted by the decay-normalized
dot products:

```
u_t = S_0 ahat_t
      + Σ_{s<t} (ahat_t · bhat_s) u_s
      + Σ_{s<t} (ahat_t · khat_s) v_s
```

Define the two **strictly-lower-triangular** `[L,L]` interaction matrices:

```
Ab[t,s] = ahat_t · bhat_s   for s<t   = tril(ahat @ bhatᵀ, -1)      [HMX] then mask
Ak[t,s] = ahat_t · khat_s   for s<t   = tril(ahat @ khatᵀ, -1)      [HMX] then mask
```

They are **strictly lower-triangular by causality**: token `t` can only "see" sources
deposited at earlier steps `s<t` (the diagonal/self term and all future terms `s≥t` are
masked to zero). In matrix form the recurrence above is

```
(I − Ab) U = ahat @ S0ᵀ + Ak @ V
       U   = (I − Ab)^{-1} ( ahat @ S0ᵀ + Ak @ V )           # [L,d]
```

**Why lower-triangular / why it's solvable:** `Ab` is strictly lower-triangular, hence
**nilpotent** (`Ab^L = 0`), so `(I − Ab)` is *unit* lower-triangular and always
invertible — no pivoting, no conditioning worry. Its inverse
`T_tri = (I − Ab)^{-1}` is built by DeltaNet forward substitution (`_tri_inv_fwd`):

```
T[i,:] = e_i + Σ_{j<i} Ab[i,j] · T[j,:]     # O(L^2) row recurrence, NO matmul   [HVX]
```

This forward-substitution inverse was checked against `np.linalg.inv` to 0–2e-16. The
matmuls in this block are `ahat@bhatᵀ`, `ahat@khatᵀ`, `ahat@S0ᵀ`, `Ak@V`, and
`T_tri@rhs` — all `[HMX]`; the triangular *solve itself* is `[HVX]`.

### (3) Outputs — inter-chunk + intra-chunk — `[HMX]`

The output of token `t` splits into a contribution from the incoming state `S_0`
(inter-chunk) and a contribution from sources deposited within this chunk (intra-chunk):

```
o_inter[t] = S_0 (W_t ⊙ r_t) = S_0 qhat_t      => o_inter = qhat @ S0ᵀ            [HMX]

o_intra[t] = Σ_{s≤t} (qhat_t · bhat_s) u_s + (qhat_t · khat_s) v_s
           = tril(qhat @ bhatᵀ) @ U + tril(qhat @ khatᵀ) @ V                       [HMX]
```

Here the `tril` **includes the diagonal** (`s ≤ t`): token `t` reads its *own*
freshly-deposited source plus all earlier ones (a token's output reflects the update
that just happened at its step). Total:

```
o = o_inter + Qb @ U + Qk @ V ,    Qb = tril(qhat@bhatᵀ),  Qk = tril(qhat@khatᵀ)
```

### (4) Chunk-end state update — `[HMX]`

The state to carry forward re-applies the full chunk decay `W_L = ∏_{u≤L} w_u` and
accumulates the two source streams over the whole chunk:

```
WL    = W_L                                  # [d] total chunk decay
Bfold = bhat ⊙ W_L,   Kfold = khat ⊙ W_L     # [HVX] re-decay the normalized sources
S_L   = S_0 ⊙ W_L  +  Uᵀ @ Bfold  +  Vᵀ @ Kfold        # [d,d]                     [HMX]
```

`S_L` (the only `d×d` quantity crossing chunks) becomes `S_0` for the next chunk.
The `S_0 ⊙ W_L` term decays the inherited state columnwise; `Uᵀ@Bfold` and `Vᵀ@Kfold`
fold in the chunk's `(u,b)` and `(v,k)` outer-product histories.

---

## (c) Roofline note — per-chunk matmul census and HMX mapping

**Matrix–matrix products (one per chunk, → matrix engine `[HMX]`):**

| Product | Operands | Shape | FLOPs |
|---|---|---|---|
| `Ab     = ahat @ bhatᵀ`        | `[L,d]@[d,L]` | `[L,L]` | `L²d` |
| `Ak     = ahat @ khatᵀ`        | `[L,d]@[d,L]` | `[L,L]` | `L²d` |
| `rhs_a  = ahat @ S0ᵀ`          | `[L,d]@[d,d]` | `[L,d]` | `Ld²` |
| `AkV    = Ak   @ V`            | `[L,L]@[L,d]` | `[L,d]` | `L²d` |
| `U      = T_tri @ (rhs_a+AkV)` | `[L,L]@[L,d]` | `[L,d]` | `L²d` |
| `o_inter= qhat @ S0ᵀ`          | `[L,d]@[d,d]` | `[L,d]` | `Ld²` |
| `Qb     = qhat @ bhatᵀ`        | `[L,d]@[d,L]` | `[L,L]` | `L²d` |
| `Qk     = qhat @ khatᵀ`        | `[L,d]@[d,L]` | `[L,L]` | `L²d` |
| `o_intra= Qb@U + Qk@V`         | `[L,L]@[L,d]` ×2 | `[L,d]` | `2L²d` |
| `Sb     = Uᵀ @ Bfold`          | `[d,L]@[L,d]` | `[d,d]` | `Ld²` |
| `Sk     = Vᵀ @ Kfold`          | `[d,L]@[L,d]` | `[d,d]` | `Ld²` |

Three matmul *archetypes*, all native HMX tiles:
`[L,d]@[d,L]→[L,L]`, `[L,L]@[L,d]→[L,d]`, and `[d,L]@[L,d]→[d,d]`.

**Total per-chunk matmul work** ≈ `4·Ld² + 7·L²d` FLOPs. Over `T/L` chunks the heavy
cost is `≈ 4Td² + 7TLd`. The decisive change vs. the per-token kernel: the dominant
`O(Ld²)` and `O(L²d)` work is now **matrix–matrix** (HMX-friendly, high arithmetic
intensity, reuses each tile across `L` or `d`), whereas the old scan did `T`
independent `O(d²)` **matrix–vector** products (`S@a`, `S@M`, `S@r`) — memory-bound,
no reuse, idle matrix engine.

**Remaining non-HMX / serial cost (the bottlenecks to watch):**

- **Cross-chunk `d×d` carry (serial in chunk index).** Chunks must run in order
  because `S_L → S_0`. Within a chunk everything is parallel; across chunks it is a
  sequential reduction of `T/L` steps. Fewer, larger chunks ⇒ shorter serial chain.
- **Triangular solve `T_tri=(I−Ab)^{-1}` (`[HVX]`, `O(L²)` per chunk).** Forward
  substitution is an inherently sequential row recurrence; it does not vectorize onto
  HMX. Cost grows as `L²` per chunk (`TL` total), so very large `L` makes the solve a
  growing share — this caps `L`.
- **`cumprod` for `W` (`[HVX]`, `O(Ld)`).** Sequential prefix product over time;
  cheap but serial within the chunk.
- Elementwise scalings/divisions (`k/W`, `b/W`, `Wprev⊙a`, `W⊙r`, `⊙W_L`) and the
  `tril` masks are `O(Ld)` / `O(L²)` `[HVX]`, negligible.

**Recommended chunk size: `L ∈ [16, 64]`, with `L = 32` a good default.**
- HMX operates on `128`-wide tiles. `d = head_size = 128` exactly fills one tile
  dimension, so the `d`-axis of every product is a perfect single-tile fit.
- `L` is the *other* tile dimension. `L < 16` leaves the matrix engine underutilized
  (the `[L,L]` and `[L,d]` operands are too thin) and lengthens the serial cross-chunk
  chain (`T/L` chunks). `L > 64` makes the `O(L²)` triangular solve and the `[L,L]`
  interaction matrices dominate, and the `1/W` amplification (see below) worsens with
  chunk length. `16–64` keeps both `[L,L]` and `[L,d]` operands well-shaped for HMX
  while bounding the serial solve and the dynamic range of `1/W`.

---

## (d) Open questions for the kernel-design step

1. **Precision / `1/W` dynamic range (the critical one).** HMX is `w16a32`
   (fp16 weights, fp32 accumulate). The decay-normalization divides by the cumulative
   product `W_s = ∏ w_u`, which decays toward 0, so `khat,bhat ∝ 1/W` and `ahat ∝
   W_{t-1}` span a *huge* dynamic range within a chunk. Measured `1/W`
   factors reach up to ~`1.5e11` for small decay (`w~U(0.5,0.9)`, `L=64`). In fp64 this is
   fine (results stay ~5e-15), but **fp16 max ≈ 6.5e4** — `1/W` will overflow fp16
   outright for realistic `L`. Open decisions:
   - Which operands actually need to live in fp16 (the HMX *weight* operands) vs. which
     can stay fp32/activation? `khat/bhat` are the dangerous ones.
   - Should `L` be capped tighter (e.g. `≤32`) when `w` is small, or chunk size made
     decay-adaptive, to bound `max(1/W)` under the fp16 ceiling?
   - Is a per-chunk (or per-block) rescaling / two-level decay origin needed so the
     normalized quantities stay in fp16 range, with the scale carried in fp32?
     (RWKV-7 reference kernels keep this part in higher precision for exactly this
     reason.) This is the make-or-break numerical question for an HMX port.
2. **Prefill-only vs. decode.** The chunked form pays off only for `T>1` (prefill).
   At decode (`L=1`) it degenerates to the per-token recurrence — `Ab,Ak` are empty,
   `T_tri=I`, no triangular solve. Plan: dispatch chunked-parallel for prefill and
   keep the existing scalar/per-token path for single-token decode (the reference
   already passes `L=1`), rather than forcing one code path to do both.
3. **Op plumbing for chunked intermediates.** How do the existing `wkv7` op plumbing
   and tensor descriptors carry the per-chunk intermediates (`W`, `khat/bhat/ahat/
   qhat`, the `[L,L]` matrices, `U`, `T_tri`) — scratch DSP/VTCM buffers, tiling of
   the `[L,L]` and `[L,d]` temporaries, and where the `d×d` state carry lives between
   chunks? Does the current host `htp_ops_support_op` / dispatch need a new op variant
   for the chunked path, or can it reuse the existing `wkv7` entry with a chunk-loop
   wrapper?
4. **HMX vs HVX split at the boundary.** The `[HMX]` matmuls and the `[HVX]`
   cumprod/divisions/triangular-solve interleave tightly within a chunk. What is the
   handoff cost (matrix-engine ↔ vector-unit) per chunk, and does it favor batching all
   `[L,L]` builds together, then all solves, then all output matmuls — or keeping the
   four blocks in sequence per chunk?

---

## Reference files

- **Math/design spec:** this document.
- **Executable reference (verified):**
  `wkv7_chunked_reference.py` — `chunked_scan()` / `dplr_chunk()`, self-test vs.
  `scalar_scan`. Re-ran: **OVERALL PASS = True**, worst diff 5.29e-13.
- **Ground truth (executable spec):**
  `wkv7_groundtruth.py` — `scalar_scan` (C-kernel transcription), `matrix_scan`
  (per-token matrix form, exact).
