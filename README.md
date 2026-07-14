# American Option Pricing via Finite-Difference Methods

A Python framework for valuing **American (and European) equity options** by
solving the Black–Scholes PDE with **Crank–Nicolson** time-stepping and
**Projected SOR (PSOR)** for the early-exercise free boundary. Prices are
validated against a Cox–Ross–Rubinstein binomial tree and the closed-form
Black–Scholes solution.

> Python port of a MATH 540 (Numerical Analysis, Prof. G. Simpson, Drexel)
> project originally written in Julia.

**Headline results** (reproducible from the scripts below):

| Metric | Result |
|---|---|
| Relative error vs binomial across **60 strike/maturity/type configs** | mean **0.015%**, max **0.18%** — all under 0.5% |
| Fitted spatial order of accuracy | European **2.02**, American **1.97** ($\approx O(\Delta x^2)$) |
| American put price, 500×500 grid | ~0.03 s with the Numba fast path |

---

## The method

### 1. Log-transform to constant coefficients

The Black–Scholes PDE has asset-dependent coefficients:

$$\frac{\partial V}{\partial t} + \tfrac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + (r-q) S \frac{\partial V}{\partial S} - r V = 0.$$

Substituting $x = \ln S$ and reversing time with $\tau = T - t$ gives a
**constant-coefficient** convection–diffusion equation, which is what yields
clean second-order behaviour on a uniform grid:

$$\frac{\partial V}{\partial \tau} = \tfrac{1}{2}\sigma^2 \frac{\partial^2 V}{\partial x^2} + \left(r - q - \tfrac{1}{2}\sigma^2\right)\frac{\partial V}{\partial x} - r V.$$

### 2. Crank–Nicolson discretisation

Central differences in $x$ plus the trapezoidal ($\theta=\tfrac12$) rule in $\tau$
give an unconditionally stable scheme that is $O(\Delta x^2) + O(\Delta \tau^2)$.
Each step reduces to a tridiagonal system

$$A\,V^{n+1} = B\,V^{n} + \text{(boundary terms)}.$$

### 3. Early exercise as a complementarity problem

American optionality imposes $V \ge g$ (the payoff). Each time step becomes a
**Linear Complementarity Problem**:

$$A V^{n+1} \ge b,\qquad V^{n+1} \ge g,\qquad (A V^{n+1} - b)\cdot(V^{n+1} - g) = 0,$$

solved by **Projected SOR**: an SOR sweep with each updated node projected onto
$v_i \ge g_i$, which recovers the free (early-exercise) boundary without knowing
it in advance. The inner sweep is JIT-compiled with Numba when available.

---

## Install

```bash
git clone https://github.com/<you>/american-options-fdm.git
cd american-options-fdm
pip install -e ".[dev]"      # core + numba + matplotlib + pytest
# or minimal:
pip install -r requirements.txt
```

`numpy` and `scipy` are the only hard dependencies. `numba` is optional but gives
a ~100× speed-up on American pricing; without it the code transparently falls
back to pure Python.

## Usage

```python
from fdm_options import AmericanOption, crr_price

opt = AmericanOption(S0=100, K=100, r=0.05, sigma=0.20, T=1.0, option="put")

print(opt.price())                     # 6.0894  (Crank-Nicolson + PSOR)
print(crr_price(100,100,0.05,0.20,1.0,"put",steps=10000))  # 6.0902 (benchmark)
print(opt.early_exercise_premium())    # American premium over European

g = opt.greeks()
print(g.delta, g.gamma, g.theta, g.vega, g.rho)
```

Dividend-paying American call (where early exercise is actually live):

```python
AmericanOption(S0=100, K=100, r=0.05, sigma=0.2, T=1.0,
               option="call", q=0.06).price()
```

Direct access to the PDE solver returns the full value curve and the traced
exercise boundary:

```python
from fdm_options import solve_pde
sol = solve_pde(100, 100, 0.05, 0.2, 1.0, "put", american=True,
                N=500, M=500, record_boundary=True)
sol.price, sol.grid.S, sol.values, sol.taus, sol.boundary
```

## Reproduce the results

```bash
python scripts/run_benchmark.py       # 60 configs vs binomial -> results/benchmark.csv
python scripts/convergence_study.py   # verifies O(dx^2) -> figures/convergence.png
python scripts/plot_results.py        # value curve + free boundary figures
python examples/quickstart.py
pytest -q                             # 21 tests
```

### Convergence

Halving $\Delta x$ cuts the error by ~4×, confirming second-order accuracy.

![convergence](figures/convergence.png)

### Value curve and early-exercise boundary

The American put dominates its European counterpart and touches the intrinsic
payoff inside the exercise region; the critical price $S^\*(t)$ rises to the
strike at expiry.

![value curve](figures/value_curve.png)
![exercise boundary](figures/exercise_boundary.png)

## Project layout

```
american-options-fdm/
├── src/fdm_options/
│   ├── black_scholes.py     # closed-form European price + greeks (reference)
│   ├── binomial.py          # Cox-Ross-Rubinstein tree (benchmark)
│   ├── grid.py              # log-price grid, spot on a node
│   ├── psor.py              # projected SOR LCP solver (Numba fast path)
│   ├── crank_nicolson.py    # CN time-stepping + free-boundary tracking
│   └── pricer.py            # AmericanOption API with greeks
├── scripts/                 # benchmark, convergence study, plots
├── examples/quickstart.py
├── tests/test_pricer.py     # 21 tests
└── figures/                 # generated plots
```

## Validation summary

- **European mode** reproduces the closed-form Black–Scholes value to <0.02%.
- **American mode** matches an 8,000-step binomial tree to a mean 0.015%
  (max 0.18%) across 60 configurations spanning strikes 80–120, maturities
  0.25–2y, puts and dividend-paying calls.
- Put–call parity, monotonicity in strike, the $V_{\text{Amer}}\ge V_{\text{Euro}}$
  bound, and the "no early exercise of a dividend-free call" identity are all
  covered by the test suite.

## References

- Wilmott, Howison, Dewynne, *The Mathematics of Financial Derivatives* (1995).
- Duffy, *Finite Difference Methods in Financial Engineering* (2006).
- Cox, Ross, Rubinstein, "Option Pricing: A Simplified Approach", *J. Financial Economics* (1979).

## License

MIT — see [LICENSE](LICENSE).
