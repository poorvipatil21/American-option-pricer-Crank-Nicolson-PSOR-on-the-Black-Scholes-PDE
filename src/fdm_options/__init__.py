"""fdm_options -- American option pricing via finite-difference methods.

Public API
----------
AmericanOption : high-level pricer with greeks.
solve_pde      : Crank-Nicolson PDE solver (returns full grid solution).
crr_price      : Cox-Ross-Rubinstein binomial benchmark.
bs_price       : closed-form European Black-Scholes value.
"""
from .black_scholes import bs_greeks, bs_price
from .binomial import crr_price
from .crank_nicolson import PDESolution, solve_pde
from .grid import LogGrid, build_log_grid
from .pricer import AmericanOption, PriceResult
from .psor import numba_available, psor_solve

__version__ = "1.0.0"

__all__ = [
    "AmericanOption",
    "PriceResult",
    "solve_pde",
    "PDESolution",
    "crr_price",
    "bs_price",
    "bs_greeks",
    "build_log_grid",
    "LogGrid",
    "psor_solve",
    "numba_available",
]
