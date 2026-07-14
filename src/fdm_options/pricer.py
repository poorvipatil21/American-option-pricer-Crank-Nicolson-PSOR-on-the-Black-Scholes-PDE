"""High-level pricing interface.

Wraps the Crank-Nicolson / PSOR engine in a small, self-documenting API and adds
greeks. Delta and gamma are read directly off the converged value curve (the FDM
gives the whole term structure in S for free); theta, vega and rho are computed
by central bump-and-revalue.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .black_scholes import bs_price
from .crank_nicolson import PDESolution, solve_pde


@dataclass
class PriceResult:
    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    vega: Optional[float] = None
    rho: Optional[float] = None


class AmericanOption:
    """A vanilla American (or European) option priced by finite differences.

    Examples
    --------
    >>> opt = AmericanOption(S0=100, K=100, r=0.05, sigma=0.2, T=1.0, option='put')
    >>> round(opt.price(), 4)
    6.0894
    """

    def __init__(
        self,
        S0: float,
        K: float,
        r: float,
        sigma: float,
        T: float,
        option: str = "put",
        american: bool = True,
        q: float = 0.0,
    ):
        self.S0 = S0
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.option = option.lower()
        self.american = american
        self.q = q

    # -- pricing ----------------------------------------------------------
    def solve(self, N: int = 400, M: int = 400, **kwargs) -> PDESolution:
        return solve_pde(
            self.S0, self.K, self.r, self.sigma, self.T,
            option=self.option, american=self.american, q=self.q,
            N=N, M=M, **kwargs,
        )

    def price(self, N: int = 400, M: int = 400, **kwargs) -> float:
        return self.solve(N=N, M=M, **kwargs).price

    # -- greeks -----------------------------------------------------------
    def greeks(self, N: int = 400, M: int = 400, **kwargs) -> PriceResult:
        sol = self.solve(N=N, M=M, **kwargs)
        i = sol.grid.spot_index
        S = sol.grid.S
        V = sol.values

        # Non-uniform-in-S central differences (grid is uniform in x = ln S).
        h_up = S[i + 1] - S[i]
        h_dn = S[i] - S[i - 1]
        delta = (V[i + 1] - V[i - 1]) / (h_up + h_dn)
        gamma = 2.0 * (
            V[i + 1] * h_dn - V[i] * (h_up + h_dn) + V[i - 1] * h_up
        ) / (h_up * h_dn * (h_up + h_dn))

        theta = self._theta(N, M, **kwargs)
        # dV/dsigma per 1 vol point (1%); dV/dr per 1% rate.
        vega = self._deriv("sigma", 0.01, N, M, **kwargs) * 0.01
        rho = self._deriv("r", 1e-4, N, M, **kwargs) * 0.01

        return PriceResult(
            price=sol.price, delta=delta, gamma=gamma,
            theta=theta, vega=vega, rho=rho,
        )

    def _theta(self, N, M, **kwargs) -> float:
        dt = min(1.0 / 365.0, 0.25 * self.T)
        base = self.price(N=N, M=M, **kwargs)
        shorter = AmericanOption(
            self.S0, self.K, self.r, self.sigma, self.T - dt,
            self.option, self.american, self.q,
        ).price(N=N, M=M, **kwargs)
        return (shorter - base) / dt

    def _deriv(self, attr, h, N, M, **kwargs) -> float:
        """Central first derivative of price w.r.t. ``attr`` (per unit)."""
        up = self._clone(**{attr: getattr(self, attr) + h}).price(N=N, M=M, **kwargs)
        dn = self._clone(**{attr: getattr(self, attr) - h}).price(N=N, M=M, **kwargs)
        return (up - dn) / (2.0 * h)

    def _clone(self, **overrides) -> "AmericanOption":
        params = dict(
            S0=self.S0, K=self.K, r=self.r, sigma=self.sigma, T=self.T,
            option=self.option, american=self.american, q=self.q,
        )
        params.update(overrides)
        return AmericanOption(**params)

    # -- convenience ------------------------------------------------------
    def european_analytic(self) -> float:
        """Closed-form European value (sanity reference)."""
        return bs_price(self.S0, self.K, self.r, self.sigma, self.T, self.option, self.q)

    def early_exercise_premium(self, N: int = 400, M: int = 400) -> float:
        """American price minus the European analytic value."""
        return self.price(N=N, M=M) - self.european_analytic()
