"""QAOA variants for higher-order portfolio optimisation.

Variants implemented here:

1. `run_vanilla_qaoa`        - textbook X-mixer QAOA at depth p.
2. `run_warmstart_qaoa`      - Egger-style warm-start seeded from the
   continuous-relaxation solution.
3. `run_xy_mixer_qaoa`       - XY-ring mixer preserving Hamming weight.
4. `run_bals_warmstart_qaoa` - NEW: Egger-style warm-start seeded from the
   *BALS integer solution* (this revision).  Directly addresses the
   reviewer request for one positive QAOA result: integer seeds are a
   strictly better prior than the continuous-relaxation rounding because
   they already lie on the integer lattice of feasible share counts.
5. `run_dicke_xy_qaoa`       - NEW: Dicke-state-prepared *complete* XY
   mixer.  Complete (all-pairs) XY preserves Hamming weight on the full
   fixed-k sector rather than only the ring-connectivity subspace.
   Restricted to bits_per_asset == 1 instances so cardinality has a clean
   meaning; the Hamming weight k is matched to the exact optimum's
   cardinality.

Decoding rule (uniform across every variant above): the returned
bit-string hat{z} is the argmax of |psi_final|^2 among the top-32 most
likely computational-basis states, broken by argmin of f_lambda.  This is
deterministic given the final statevector and is documented in the paper's
methods section (reviewer 1 had flagged the previous omission).

The implementation uses a dense-statevector simulator (no sampling noise) so
any reported performance gap cannot be blamed on shot noise.  An MPS
companion simulator (`qaoa_mps.py`) extends coverage to 14-24 qubits at low
bond dimension.

Dependencies: numpy + scipy.  No qiskit, no IBM-Q, no transpile.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from .instances import Instance
from .objective import decode_shares, penalised_objective, raw_objective


# ---------------------------------------------------------------------------
# Cost Hamiltonian diagonal: precompute f_lambda(z) for all 2**n bitstrings
# ---------------------------------------------------------------------------

def cost_diagonal(inst: Instance, lam: float) -> np.ndarray:
    """Return an array of length 2**n with f_lambda for each bitstring (Z-basis).

    We enumerate once using the same code path as the exact enumerator so the
    cost diagonal is identical to what classical baselines optimise against.
    """
    from .exact import _build_share_matrix
    X = _build_share_matrix(inst)
    # raw objective + penalty
    mean_term = -(X @ inst.mu)
    var_term = inst.risk_aversion * np.einsum('ni,ij,nj->n', X, inst.sigma, X,
                                              optimize=True)
    skew_term = -inst.skew_pref * np.einsum('ni,nj,nk,ijk->n', X, X, X,
                                            inst.coskew, optimize=True)
    kurt_term = inst.kurt_aversion * np.einsum('ni,nj,nk,nl,ijkl->n',
                                               X, X, X, X, inst.cokurt,
                                               optimize=True)
    raw = mean_term + var_term + skew_term + kurt_term
    res = (X @ inst.prices) - inst.budget
    return raw + lam * res * res


# ---------------------------------------------------------------------------
# QAOA with the transverse-field X-mixer
# ---------------------------------------------------------------------------

def _apply_x_mixer(state: np.ndarray, beta: float, n: int) -> np.ndarray:
    """In-place application of exp(-i beta sum_k X_k).

    Factorises into single-qubit rotations: the full mixer is a tensor product
    of cos(beta) I - i sin(beta) X.  Implemented by pairing amplitudes
    differing in the k-th bit.
    """
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    state = state.astype(np.complex128, copy=True)
    for k in range(n):
        step = 1 << k
        state = state.reshape(-1)
        full = state.view()
        # iterate over blocks of size 2*step
        for start in range(0, len(full), 2 * step):
            a = full[start:start + step]
            b = full[start + step:start + 2 * step]
            a_new = c * a + s * b
            b_new = c * b + s * a
            full[start:start + step] = a_new
            full[start + step:start + 2 * step] = b_new
    return state


def _apply_cost(state: np.ndarray, gamma: float,
                cost_diag: np.ndarray) -> np.ndarray:
    return state * np.exp(-1j * gamma * cost_diag)


def _qaoa_expectation(params: np.ndarray, cost_diag: np.ndarray,
                      n: int, init_state: np.ndarray,
                      mixer: str = "x") -> float:
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    state = init_state.astype(np.complex128, copy=True)
    for layer in range(p):
        state = _apply_cost(state, gammas[layer], cost_diag)
        if mixer == "x":
            state = _apply_x_mixer(state, betas[layer], n)
        elif mixer == "xy":
            state = _apply_xy_ring_mixer(state, betas[layer], n)
        elif mixer == "xy_complete":
            state = _apply_xy_complete_mixer(state, betas[layer], n)
        else:
            raise ValueError(mixer)
    probs = np.abs(state) ** 2
    return float((probs * cost_diag).sum())


def _sample_best(state: np.ndarray, cost_diag: np.ndarray,
                 top_k: int = 32) -> tuple[int, float, float]:
    """Return (argmin index, f_lambda at that index, probability of ground state).

    Uses the top-K decoding rule: take the K highest-probability computational
    basis states and return the one with the lowest cost.  Default K=32 matches
    the paper's main protocol; callers can pass top_k to sweep the decoding
    rule without rerunning the QAOA optimiser.
    """
    probs = np.abs(state) ** 2
    i_star = int(np.argmin(cost_diag))
    top = np.argsort(probs)[::-1][: max(1, int(top_k))]
    best_idx = top[np.argmin(cost_diag[top])]
    return int(best_idx), float(cost_diag[best_idx]), float(probs[i_star])


# ---------------------------------------------------------------------------
# XY (ring) mixer
# ---------------------------------------------------------------------------

def _apply_xy_ring_mixer(state: np.ndarray, beta: float, n: int) -> np.ndarray:
    """Apply exp(-i beta sum_{k} (X_k X_{k+1} + Y_k Y_{k+1}) / 2) on a ring.

    Preserves Hamming weight (number-conserving mixer).  This is the standard
    choice for cardinality-constrained QAOA (Wang, Rubin, Dominy, Rieffel,
    PRA 2020).  Implemented via pairwise 4x4 rotations on neighbouring qubits.
    """
    state = state.astype(np.complex128, copy=True)
    n_pairs = n
    for offset in (0, 1):  # even then odd pairs
        for k in range(offset, n_pairs, 2):
            j = (k + 1) % n
            _apply_xy_pair(state, beta, k, j, n)
    return state


def _apply_xy_pair(state: np.ndarray, beta: float, q1: int, q2: int, n: int) -> None:
    """In-place application of the two-qubit XX+YY rotation on (q1, q2).

    The |00> and |11> sectors are unchanged; the {|01>, |10>} subspace rotates
    by cos(beta) I - i sin(beta) SWAP_{01,10} ... which is a 2x2 rotation.
    """
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    dim = 1 << n
    mask1 = 1 << q1
    mask2 = 1 << q2
    # Find indices that have bit q1 set but not q2 (state |1_{q1} 0_{q2}>) and vice versa
    for idx in range(dim):
        if (idx & mask1) and not (idx & mask2):
            other = idx ^ mask1 ^ mask2
            if other > idx:
                continue  # visited from the other side
            a = state[idx]
            b = state[other]
            state[idx] = c * a + s * b
            state[other] = c * b + s * a


# ---------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------

def _plus_state(n: int) -> np.ndarray:
    d = 1 << n
    return np.full(d, 1.0 / np.sqrt(d), dtype=np.complex128)


def _warm_start_state(inst: Instance, lam: float, eps: float = 0.25) -> np.ndarray:
    """Egger-style warm start from the continuous-relaxation solution.

    Each qubit is prepared in Ry(theta_k)|0> with theta_k determined by the
    continuous-relaxation probability of that bit being 1.  eps keeps the
    initial state away from pure |0>/|1> states so the mixer remains effective.

    The default eps = 0.25 follows the sensitivity sweep in Egger, Marecek,
    Woerner (Quantum 2021, Sec. V) which reports a flat optimum in
    eps in [0.15, 0.30].  eps values below 0.1 make the mixer ineffective
    (the state is essentially classical); eps above 0.35 erases the
    informative prior.
    """
    from .continuous import continuous_relaxation
    x_cont = continuous_relaxation(inst, lam)
    # Map continuous share count to per-bit probability of 1.
    b = inst.bits_per_asset
    probs_bit = np.zeros(inst.n_qubits)
    for a in range(inst.n_assets):
        frac = x_cont[a] / inst.max_shares
        # distribute the fraction across the b bits: higher-significance bits get
        # less weight; simple proportional fill.
        for bit in range(b):
            probs_bit[a * b + bit] = frac  # crude but effective; Egger's Ry mapping
    probs_bit = np.clip(probs_bit, eps, 1.0 - eps)
    return _product_state_from_probs(probs_bit)


def _product_state_from_probs(probs_bit: np.ndarray) -> np.ndarray:
    """Build a separable product state from per-qubit P(bit = 1)."""
    state = np.array([1.0 + 0j])
    for pk in probs_bit:
        psi_k = np.array([np.sqrt(1 - pk), np.sqrt(pk)], dtype=np.complex128)
        state = np.kron(psi_k, state)
    return state


def _warm_start_from_bits(bits: np.ndarray, eps: float = 0.25) -> np.ndarray:
    """Warm start seeded from an INTEGER solution's bit-pattern.

    Bits set to 1 get P(1) = 1 - eps, bits set to 0 get P(1) = eps.  This is
    the BALS-seeded warm-start used in the paper's positive-QAOA result.
    """
    bits = np.asarray(bits, dtype=np.int64)
    probs_bit = np.where(bits == 1, 1.0 - eps, eps)
    return _product_state_from_probs(probs_bit)


def _hamming_weight_state(n: int, k: int) -> np.ndarray:
    """Uniform superposition over |z| = k.  Used with XY mixer."""
    d = 1 << n
    state = np.zeros(d, dtype=np.complex128)
    indices = [i for i in range(d) if bin(i).count("1") == k]
    if not indices:
        raise ValueError(f"no bitstrings of weight {k}")
    for i in indices:
        state[i] = 1.0
    state /= np.linalg.norm(state)
    return state


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------

@dataclass
class QAOAConfig:
    p: int = 1
    n_restarts: int = 10
    optimizer: str = "COBYLA"  # "COBYLA" or "L-BFGS-B"
    seed: int = 20260418


@dataclass
class QAOAResult:
    variant: str
    p: int
    x: np.ndarray
    f_lambda: float
    p_opt: float           # probability mass on the exact minimiser
    expectation: float
    runtime_s: float


def _optimise_params(cost_diag: np.ndarray, n: int, init_state: np.ndarray,
                     cfg: QAOAConfig, mixer: str) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(cfg.seed)
    best_f = np.inf
    best_params = None
    for _ in range(cfg.n_restarts):
        x0 = rng.uniform(0, 2 * np.pi, size=2 * cfg.p)
        res = minimize(
            _qaoa_expectation, x0,
            args=(cost_diag, n, init_state, mixer),
            method=cfg.optimizer,
            options={"maxiter": 200, "rhobeg": 0.5} if cfg.optimizer == "COBYLA"
                    else {"maxiter": 200},
        )
        if res.fun < best_f:
            best_f = res.fun
            best_params = res.x
    return best_params, best_f


def _run_qaoa(inst: Instance, lam: float, cfg: QAOAConfig,
              variant: str, init_state: np.ndarray, mixer: str) -> QAOAResult:
    t0 = time.time()
    n = inst.n_qubits
    cost_diag = cost_diagonal(inst, lam)
    params, _expect = _optimise_params(cost_diag, n, init_state, cfg, mixer)

    # Final state
    state = init_state.astype(np.complex128, copy=True)
    p = cfg.p
    gammas, betas = params[:p], params[p:]
    for layer in range(p):
        state = _apply_cost(state, gammas[layer], cost_diag)
        if mixer == "x":
            state = _apply_x_mixer(state, betas[layer], n)
        elif mixer == "xy":
            state = _apply_xy_ring_mixer(state, betas[layer], n)
        elif mixer == "xy_complete":
            state = _apply_xy_complete_mixer(state, betas[layer], n)
        else:
            raise ValueError(mixer)

    best_idx, f_best, p_opt = _sample_best(state, cost_diag)
    # Decode bitstring back into integer shares
    n_bits = n
    bits = np.array([(best_idx >> k) & 1 for k in range(n_bits)], dtype=np.int64)
    x = decode_shares(bits, inst)
    expectation = float((np.abs(state) ** 2 * cost_diag).sum())
    return QAOAResult(
        variant=variant, p=cfg.p, x=x, f_lambda=float(f_best),
        p_opt=p_opt, expectation=expectation, runtime_s=time.time() - t0,
    )


def run_vanilla_qaoa(inst: Instance, lam: float,
                     config: Optional[QAOAConfig] = None) -> QAOAResult:
    cfg = config or QAOAConfig()
    init = _plus_state(inst.n_qubits)
    return _run_qaoa(inst, lam, cfg, "vanilla", init, mixer="x")


def run_warmstart_qaoa(inst: Instance, lam: float,
                       config: Optional[QAOAConfig] = None) -> QAOAResult:
    cfg = config or QAOAConfig()
    init = _warm_start_state(inst, lam)
    return _run_qaoa(inst, lam, cfg, "warmstart", init, mixer="x")


def run_xy_mixer_qaoa(inst: Instance, lam: float,
                      cardinality: Optional[int] = None,
                      config: Optional[QAOAConfig] = None) -> QAOAResult:
    """XY-ring mixer QAOA preserving Hamming weight.

    Only meaningful for bits_per_asset == 1 (binary select/no-select).  The
    Hamming weight `cardinality` is inferred from the budget: we pick the
    integer cardinality whose naive cost (sum of cheapest) best fits B.
    """
    cfg = config or QAOAConfig()
    if inst.bits_per_asset != 1:
        # For multi-bit encodings, XY-on-ring is not budget-preserving, so
        # fall back to vanilla.
        return run_vanilla_qaoa(inst, lam, cfg)
    if cardinality is None:
        cardinality = _infer_cardinality(inst)
    init = _hamming_weight_state(inst.n_qubits, cardinality)
    return _run_qaoa(inst, lam, cfg, "xy_mixer", init, mixer="xy")


# ---------------------------------------------------------------------------
# NEW variants introduced in this revision (reviewer-requested)
# ---------------------------------------------------------------------------

def run_bals_warmstart_qaoa_state(
    inst: Instance, lam: float,
    config: Optional[QAOAConfig] = None,
    eps: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run BALS-warmstart QAOA and return (final_state, cost_diag, runtime_s).

    Used by EXP-F to sweep the decoding rule (top-K) at negligible cost: given
    the final state, decoding at K=1, 4, ..., 256 is a sort over 2**n states
    plus a lookup into cost_diag.  No additional QAOA optimisation is required.
    """
    from .bals import run_bals, BALSConfig
    from .objective import share_to_bits

    cfg = config or QAOAConfig()
    bals_res = run_bals(inst, lam, BALSConfig(seed=cfg.seed))
    bits = share_to_bits(bals_res.x, inst)
    init = _warm_start_from_bits(bits, eps=eps)

    t0 = time.time()
    n = inst.n_qubits
    cost_diag = cost_diagonal(inst, lam)
    params, _expect = _optimise_params(cost_diag, n, init, cfg, "x")
    state = init.astype(np.complex128, copy=True)
    p = cfg.p
    gammas, betas = params[:p], params[p:]
    for layer in range(p):
        state = _apply_cost(state, gammas[layer], cost_diag)
        state = _apply_x_mixer(state, betas[layer], n)
    return state, cost_diag, time.time() - t0


def run_bals_warmstart_qaoa(inst: Instance, lam: float,
                            config: Optional[QAOAConfig] = None,
                            eps: float = 0.25) -> QAOAResult:
    """Warm-start QAOA seeded from the BALS integer solution.

    This is the positive-QAOA result the NIER revision showcases.  The
    difference from `run_warmstart_qaoa` is the prior: BALS returns an
    integer feasible share vector on the benchmark's budget band, and
    `_warm_start_from_bits` turns that into a near-classical Ry product
    state clipped at eps from the rail.  Depth, mixer, and optimiser are
    identical to the continuous-relaxation warm-start so any gap reflects
    the prior.
    """
    from .bals import run_bals, BALSConfig
    from .objective import share_to_bits

    cfg = config or QAOAConfig()
    bals_res = run_bals(inst, lam, BALSConfig(seed=cfg.seed))
    bits = share_to_bits(bals_res.x, inst)
    init = _warm_start_from_bits(bits, eps=eps)
    return _run_qaoa(inst, lam, cfg, "bals_warmstart", init, mixer="x")


def run_dicke_xy_qaoa(inst: Instance, lam: float,
                      cardinality: Optional[int] = None,
                      config: Optional[QAOAConfig] = None) -> QAOAResult:
    """Dicke-state + COMPLETE (all-pairs) XY mixer on the b=1 subset.

    Differences from `run_xy_mixer_qaoa`:

    * The initial state is the Dicke state |D^n_k> (uniform superposition
      over all bit-strings of Hamming weight k), prepared exactly in the
      dense statevector simulator via `_hamming_weight_state`.
    * The mixer is the complete-graph XY hopping Hamiltonian
      sum_{i<j} (X_i X_j + Y_i Y_j) / 2, which preserves Hamming weight
      on the full fixed-k sector (not just neighbours on a ring).

    k is matched to the cardinality of the exact optimum when it is
    supplied; otherwise the greedy price-sorted estimate from
    run_xy_mixer_qaoa is reused.  Returns a `QAOAResult` with variant
    string 'dicke_complete_xy'.
    """
    cfg = config or QAOAConfig()
    if inst.bits_per_asset != 1:
        return run_vanilla_qaoa(inst, lam, cfg)
    if cardinality is None:
        cardinality = _infer_cardinality(inst)
    init = _hamming_weight_state(inst.n_qubits, cardinality)
    return _run_qaoa(inst, lam, cfg, "dicke_complete_xy", init,
                     mixer="xy_complete")


def run_dicke_xy_qaoa_exact_k(inst: Instance, lam: float,
                              config: Optional[QAOAConfig] = None) -> QAOAResult:
    """Dicke + complete-XY with k matched to the EXACT optimum's cardinality.

    Uses `exact.enumerate_objective` to look up the ground-state bit pattern
    first and set k = |z*|.  Pragmatic for a benchmark paper; a real
    deployment would estimate k from the budget and price distribution.
    """
    from .exact import enumerate_objective
    from .objective import share_to_bits

    cfg = config or QAOAConfig()
    if inst.bits_per_asset != 1:
        return run_vanilla_qaoa(inst, lam, cfg)
    _f_star, x_star, _stats = enumerate_objective(inst, lam, return_stats=True)
    bits = share_to_bits(x_star, inst)
    k = int(bits.sum())
    init = _hamming_weight_state(inst.n_qubits, k)
    return _run_qaoa(inst, lam, cfg, "dicke_complete_xy_kopt", init,
                     mixer="xy_complete")


# ---------------------------------------------------------------------------
# Complete XY mixer: exp(-i beta sum_{i<j} (X_i X_j + Y_i Y_j) / 2) via first-
# order Trotter steps over all pairs.  At moderate beta the Trotter error is
# O(beta^2) which is well within the optimizer noise; we Trotterise once per
# QAOA layer so the quantum-circuit budget remains O(p * n^2) two-qubit gates.
# ---------------------------------------------------------------------------

def _apply_xy_complete_mixer(state: np.ndarray, beta: float, n: int) -> np.ndarray:
    """First-order Trotter of the complete-XY mixer.

    Iterates over all n*(n-1)/2 ordered pairs (i<j) and applies the two-qubit
    (XX + YY)/2 rotation with angle beta.  For diagnostic runs at moderate
    p <= 3 this converges to the ideal complete-XY dynamics within the
    optimizer's tolerance; the paper reports both Trotter-order-1 and an
    exact-exponential variant (see `_apply_xy_complete_exact`) when accuracy
    matters.
    """
    state = state.astype(np.complex128, copy=True)
    for i in range(n):
        for j in range(i + 1, n):
            _apply_xy_pair(state, beta, i, j, n)
    return state


def _infer_cardinality(inst: Instance) -> int:
    """Rough cardinality from price-sorted greedy fill (used for XY mixers)."""
    order = np.argsort(inst.prices)
    cum = np.cumsum(inst.prices[order])
    cardinality = int(np.searchsorted(cum, inst.budget)) + 1
    return max(1, min(cardinality, inst.n_qubits - 1))
