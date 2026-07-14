"""Projected Successive Over-Relaxation (PSOR) for the American-option LCP.

Early exercise turns each Crank-Nicolson time step into a Linear Complementarity
Problem (LCP):

    A v >= b,   v >= g,   (A v - b) . (v - g) = 0

where ``A`` is the tridiagonal implicit CN matrix, ``b`` the explicit RHS, and
``g`` the exercise payoff. PSOR runs an SOR sweep and projects each updated
component onto the constraint ``v_i >= g_i`` immediately, which enforces the free
(early-exercise) boundary.

The inner sweep is inherently sequential (Gauss-Seidel). If Numba is installed it
is JIT-compiled for a large speed-up; otherwise a pure-Python fallback is used so
the package has no hard compiled dependency.
"""
from __future__ import annotations

import numpy as np

try:  # optional acceleration
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - fallback path
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def wrap(fn):
            return fn

        return wrap if not args else args[0]


@njit(cache=True, fastmath=True)
def _psor_kernel(a, d, c, b, g, v, omega, tol, max_iter):
    """Constant-diagonal tridiagonal PSOR sweep (a, d, c are scalars)."""
    n = v.shape[0]
    for _ in range(max_iter):
        err = 0.0
        for i in range(n):
            lower = a * v[i - 1] if i > 0 else 0.0
            upper = c * v[i + 1] if i < n - 1 else 0.0
            gs = (b[i] - lower - upper) / d
            v_new = v[i] + omega * (gs - v[i])
            if v_new < g[i]:
                v_new = g[i]
            diff = v_new - v[i]
            if diff < 0.0:
                diff = -diff
            if diff > err:
                err = diff
            v[i] = v_new
        if err < tol:
            break
    return v


def psor_solve(
    a: float,
    d: float,
    c: float,
    b: np.ndarray,
    g: np.ndarray,
    v0: np.ndarray,
    omega: float = 1.2,
    tol: float = 1e-9,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Solve the constant-coefficient tridiagonal LCP via PSOR.

    Parameters
    ----------
    a, d, c : scalar sub-, main- and super-diagonal entries of ``A``.
    b : right-hand side (interior nodes, boundaries already folded in).
    g : lower obstacle / payoff on interior nodes.
    v0 : initial guess (warm-started from the previous time level).
    omega : relaxation parameter in (0, 2). ~1.2-1.5 is typically fastest here.
    """
    v = np.ascontiguousarray(v0, dtype=np.float64).copy()
    return _psor_kernel(
        float(a), float(d), float(c),
        np.ascontiguousarray(b, dtype=np.float64),
        np.ascontiguousarray(g, dtype=np.float64),
        v, float(omega), float(tol), int(max_iter),
    )


def numba_available() -> bool:
    return _HAS_NUMBA
