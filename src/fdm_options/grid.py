"""Uniform log-price spatial grid for the Black-Scholes PDE.

The Black-Scholes PDE has S-dependent coefficients. Under the change of
variables x = ln(S) it becomes a *constant-coefficient* convection-diffusion
equation, which is what yields clean second-order O(dx^2) behaviour on a
uniform grid. The grid is centred on ln(S0) with an even number of intervals so
that the spot price sits exactly on a node index N/2 -- the option value is then
read off directly with no spatial interpolation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class LogGrid:
    x: np.ndarray        # log-price nodes, shape (N+1,)
    S: np.ndarray        # asset-price nodes exp(x), shape (N+1,)
    dx: float            # uniform spacing in x
    spot_index: int      # index i with S[i] == S0

    @property
    def N(self) -> int:
        return len(self.x) - 1


def build_log_grid(
    S0: float,
    K: float,
    sigma: float,
    T: float,
    N: int,
    n_std: float = 6.0,
) -> LogGrid:
    """Construct a log-price grid centred on ln(S0).

    Parameters
    ----------
    N : number of spatial intervals (forced even so the spot is a node).
    n_std : half-width of the domain in units of sigma*sqrt(T). The domain is
        also widened, if necessary, to keep the strike comfortably interior so
        the Dirichlet boundary values remain accurate.
    """
    if N % 2 != 0:
        N += 1  # keep spot on a node

    x0 = math.log(S0)
    # Ensure both a generous diffusion halo AND the strike sit inside the domain.
    half_width = max(n_std * sigma * math.sqrt(T), abs(math.log(K / S0)) + 0.5)

    i0 = N // 2
    dx = half_width / i0
    idx = np.arange(N + 1)
    x = x0 + (idx - i0) * dx
    S = np.exp(x)

    return LogGrid(x=x, S=S, dx=dx, spot_index=i0)
