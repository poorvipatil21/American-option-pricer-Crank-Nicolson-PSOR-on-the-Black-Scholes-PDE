"""Cox-Ross-Rubinstein (CRR) binomial-tree pricer.

Serves as the independent benchmark for the finite-difference American prices.
Implemented with a backward vectorised sweep so that trees with tens of
thousands of steps run in well under a second.
"""
from __future__ import annotations

import math

import numpy as np


def crr_price(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    option: str = "put",
    american: bool = True,
    steps: int = 2000,
    q: float = 0.0,
) -> float:
    """Price a European or American option on a CRR binomial tree.

    Parameters
    ----------
    steps : number of time steps in the tree. 1000-5000 gives a tight,
        essentially exact-for-benchmarking value for American options.
    american : if True, apply the early-exercise (max with intrinsic) test at
        every node; otherwise price the European contract.
    """
    option = option.lower()
    if option not in ("put", "call"):
        raise ValueError("option must be 'put' or 'call'")

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)

    if not (0.0 <= p <= 1.0):
        raise ValueError(
            "Risk-neutral probability outside [0,1]; reduce dt (increase steps)."
        )

    # Terminal asset prices: S * u^j * d^(steps-j), j = 0..steps
    j = np.arange(steps + 1)
    ST = S * u ** j * d ** (steps - j)

    if option == "put":
        values = np.maximum(K - ST, 0.0)
    else:
        values = np.maximum(ST - K, 0.0)

    # Backward induction
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            j = np.arange(n + 1)
            St = S * u ** j * d ** (n - j)
            intrinsic = (K - St) if option == "put" else (St - K)
            np.maximum(values, np.maximum(intrinsic, 0.0), out=values)

    return float(values[0])
