"""Crank-Nicolson finite-difference solver for the Black-Scholes PDE.

Under x = ln(S) and tau = T - t the Black-Scholes PDE becomes the
constant-coefficient equation

    dV/dtau = alpha V_xx + beta V_x - r V,
    alpha = 0.5 sigma^2,   beta = r - q - 0.5 sigma^2.

Crank-Nicolson (theta = 1/2) averages the spatial operator across the old and
new time levels, giving a scheme that is second-order accurate in both space and
time and unconditionally stable. For European contracts each step is a
tridiagonal solve (Thomas algorithm); for American contracts each step is a
Linear Complementarity Problem solved by PSOR to capture the early-exercise
boundary.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import solve_banded

from .grid import LogGrid, build_log_grid
from .psor import psor_solve


@dataclass
class PDESolution:
    grid: LogGrid
    values: np.ndarray   # option value at every node at t = 0
    price: float         # value at the spot node
    taus: Optional[np.ndarray] = None       # time-to-maturity samples
    boundary: Optional[np.ndarray] = None   # critical asset price S*(tau)


def _payoff(S: np.ndarray, K: float, option: str) -> np.ndarray:
    if option == "put":
        return np.maximum(K - S, 0.0)
    return np.maximum(S - K, 0.0)


def _boundary_values(grid: LogGrid, K, r, q, tau, option, american):
    """Dirichlet boundary values at the two ends for a given time to maturity."""
    S = grid.S
    if option == "put":
        if american:
            lo = K - S[0]                         # deep ITM: exercise now
        else:
            lo = K * math.exp(-r * tau) - S[0] * math.exp(-q * tau)
        hi = 0.0                                  # deep OTM
    else:  # call
        lo = 0.0                                  # deep OTM
        euro_hi = S[-1] * math.exp(-q * tau) - K * math.exp(-r * tau)
        hi = max(S[-1] - K, euro_hi) if american else euro_hi
    return lo, hi


def solve_pde(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option: str = "put",
    american: bool = True,
    q: float = 0.0,
    N: int = 400,
    M: int = 400,
    n_std: float = 6.0,
    omega: float = 1.2,
    psor_tol: float = 1e-9,
    record_boundary: bool = False,
) -> PDESolution:
    """Solve the (American or European) Black-Scholes PDE by Crank-Nicolson.

    Parameters
    ----------
    N : number of spatial intervals.
    M : number of time steps.
    n_std : spatial half-width in units of sigma*sqrt(T).
    omega : PSOR relaxation parameter (American only).
    """
    option = option.lower()
    grid = build_log_grid(S0, K, sigma, T, N, n_std=n_std)
    N = grid.N
    dx = grid.dx
    dtau = T / M

    alpha = 0.5 * sigma * sigma
    beta = r - q - 0.5 * sigma * sigma

    # Constant spatial-operator stencil L v_i = a v_{i-1} + b v_i + c v_{i+1}
    a_op = alpha / dx**2 - beta / (2 * dx)
    b_op = -2 * alpha / dx**2 - r
    c_op = alpha / dx**2 + beta / (2 * dx)

    h = 0.5 * dtau
    # Implicit (A) and explicit (B) tridiagonal coefficients
    lA, dA, uA = -h * a_op, 1 - h * b_op, -h * c_op
    lB, dB, uB = h * a_op, 1 + h * b_op, h * c_op

    n_int = N - 1  # interior nodes 1..N-1

    # Payoff / obstacle
    payoff = _payoff(grid.S, K, option)
    v = payoff.copy()  # terminal condition at tau = 0

    # Pre-build banded implicit matrix for the European (Thomas) path.
    # solve_banded expects ab[0]=super, ab[1]=diag, ab[2]=sub.
    ab = np.zeros((3, n_int))
    ab[0, 1:] = uA
    ab[1, :] = dA
    ab[2, :-1] = lA

    g_int = payoff[1:N]  # obstacle on interior nodes

    taus_rec = [] if record_boundary else None
    bdy_rec = [] if record_boundary else None

    for n in range(M):
        tau_new = (n + 1) * dtau
        lo_new, hi_new = _boundary_values(grid, K, r, q, tau_new, option, american)

        # RHS = B applied to current interior+boundary values
        rhs = lB * v[0:N - 1] + dB * v[1:N] + uB * v[2:N + 1]
        # Fold in implicit new-time boundary contributions
        rhs[0] -= lA * lo_new
        rhs[-1] -= uA * hi_new

        if american:
            v_int = psor_solve(
                a=lA, d=dA, c=uA,
                b=rhs,
                g=g_int,
                v0=v[1:N].copy(),
                omega=omega,
                tol=psor_tol,
            )
        else:
            v_int = solve_banded((1, 1), ab, rhs)

        v[1:N] = v_int
        v[0] = lo_new
        v[N] = hi_new

        if record_boundary and american:
            taus_rec.append(tau_new)
            bdy_rec.append(_critical_price(grid.S, v, payoff, option))

    price = float(v[grid.spot_index])
    taus = np.asarray(taus_rec) if record_boundary else None
    boundary = np.asarray(bdy_rec) if record_boundary else None
    return PDESolution(grid=grid, values=v, price=price, taus=taus, boundary=boundary)


def _critical_price(S, v, payoff, option, tol=1e-6):
    """Locate the early-exercise boundary S*(tau) from the value curve.

    Put:  exercise region is S <= S*, so S* is the largest S still on the
    obstacle. Call: exercise region is S >= S*, the smallest such S.
    """
    on_obstacle = (v - payoff) <= tol
    if option == "put":
        idx = np.where(on_obstacle & (payoff > 0))[0]
        return float(S[idx.max()]) if idx.size else float("nan")
    else:
        idx = np.where(on_obstacle & (payoff > 0))[0]
        return float(S[idx.min()]) if idx.size else float("nan")
