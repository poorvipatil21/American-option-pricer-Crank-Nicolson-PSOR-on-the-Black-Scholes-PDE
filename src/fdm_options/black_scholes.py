"""Closed-form Black-Scholes-Merton pricing for European options.

Used as an exact reference solution to validate the finite-difference solver
(European mode) and to verify second-order spatial convergence, since the PDE
discretisation error can be isolated cleanly against an analytic value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via the error function (no SciPy dependency here)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(S: float, K: float, r: float, sigma: float, T: float, q: float):
    vsqrt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vsqrt
    d2 = d1 - vsqrt
    return d1, d2


def bs_price(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option: str = "put",
    q: float = 0.0,
) -> float:
    """European Black-Scholes-Merton price.

    Parameters
    ----------
    S : spot price
    K : strike
    r : continuously-compounded risk-free rate
    sigma : volatility
    T : time to maturity (years)
    option : 'put' or 'call'
    q : continuous dividend yield
    """
    option = option.lower()
    if T <= 0.0:
        intrinsic = max(K - S, 0.0) if option == "put" else max(S - K, 0.0)
        return intrinsic

    d1, d2 = _d1_d2(S, K, r, sigma, T, q)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    if option == "call":
        return S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    elif option == "put":
        return K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)
    raise ValueError(f"option must be 'put' or 'call', got {option!r}")


@dataclass
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def bs_greeks(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option: str = "put",
    q: float = 0.0,
) -> Greeks:
    """Analytic European greeks (per year for theta, per unit vol for vega)."""
    option = option.lower()
    d1, d2 = _d1_d2(S, K, r, sigma, T, q)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    pdf = _norm_pdf(d1)

    gamma = disc_q * pdf / (S * sigma * math.sqrt(T))
    vega = S * disc_q * pdf * math.sqrt(T)

    if option == "call":
        delta = disc_q * _norm_cdf(d1)
        theta = (
            -S * disc_q * pdf * sigma / (2 * math.sqrt(T))
            - r * K * disc_r * _norm_cdf(d2)
            + q * S * disc_q * _norm_cdf(d1)
        )
        rho = K * T * disc_r * _norm_cdf(d2)
    else:
        delta = -disc_q * _norm_cdf(-d1)
        theta = (
            -S * disc_q * pdf * sigma / (2 * math.sqrt(T))
            + r * K * disc_r * _norm_cdf(-d2)
            - q * S * disc_q * _norm_cdf(-d1)
        )
        rho = -K * T * disc_r * _norm_cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
