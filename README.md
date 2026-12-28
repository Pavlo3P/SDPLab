# SDPLab

A library for building semidefinite and conic programs and solving them
through their **smoothed dual**. Problem data, spectral regularizers, and the
dual functional use SpaceCore spaces and operators. The first-order solvers use
[spacecore-optimize](https://pypi.org/project/spacecore-optimize/).

## Install

```bash
pip install sdplab
```

The JAX backend and the optax optimizer are optional:

```bash
pip install "sdplab[jax]"
```

## The problem

$$
\begin{aligned}
\min_{X \in \mathrm{dom}(\mathcal{A})}\quad
    & \langle C, X\rangle \\
\text{s.t.}\quad
    & \mathcal{A}X = b, \\
    & X \succeq 0.
\end{aligned}
$$

| symbol | code | meaning |
| --- | --- | --- |
| $\mathrm{dom}(\mathcal{A})$ | `problem.dom` | space of $X$ and $C$ |
| $\mathrm{cod}(\mathcal{A})$ | `problem.cod` | space of $\mathcal{A}X$, $b$, and the dual $y$ |
| $\mathcal{A}$ | `problem.A` | linear constraint operator, a spacecore `LinOp` |
| $\mathcal{A}^\dagger y - C$ | `problem.dual_slack(y)` | dual slack |

`SDPProblem` accepts arrays or elements for the cost and right-hand side.
Solvers return SpaceCore `Element` objects. The primal belongs to `problem.dom`
and the dual to `problem.cod`. Use `X.value` or `y.value` to read the array or tree.

```python
import numpy as np
from spacecore import Context, DenseLinOp, DenseVectorSpace, HermitianSpace, NumpyOps
from sdplab import SDPProblem

ctx = Context(NumpyOps(), dtype=np.float64)
n, m = 2, 1
C = np.diag([1., 2.])
A_mats = np.eye(n)[None]                   # trace constraint
b = np.ones(m)
dom = HermitianSpace(n, ctx=ctx)            # X and C live here
cod = DenseVectorSpace((m,), ctx=ctx)       # A X, b, and the dual y live here

A = DenseLinOp(A_mats, dom, cod, ctx=ctx)
problem = SDPProblem(C, A, b, ctx=ctx)
```

Solve it directly with the CVXPY reference backend:

```python
from sdplab.solvers import run_cvxpy_solver

X, y = run_cvxpy_solver(problem, solver="CLARABEL")
```

## The smoothed dual

Penalize the primal with a superlinear convex $\varphi$ at strength
$\varepsilon > 0$:

$$
\min_X\ \langle C, X\rangle + \varepsilon\,\mathrm{Tr}[\varphi(X)]
\quad\text{s.t.}\quad \mathcal{A}X = b,\ X \succeq 0.
$$

Its dual is unconstrained and differentiable:

$$
\max_{y}\ D_\varepsilon(y) = \langle b, y\rangle - \varepsilon\,
\mathrm{Tr}\!\left[\psi\!\left(\frac{\mathcal{A}^\dagger y - C}{\varepsilon}\right)\right],
$$

with $\psi$ the Legendre transform of $\varphi$. Gradient methods apply, and the
primal is read back off the eigenvalues $s_i$ of the dual slack:
$\lambda_i(X) = \psi'(s_i/\varepsilon)$.

`dual.bind(eps)` uses the free-trace conjugate. For a primal constrained to
unit trace, `dual.bind(eps, normalized=True)` uses the unit-trace conjugate.
Recover the primal from the same bound functional to keep that choice.

```python
from sdplab import EntropyReg, RegularizedSDPDualFunctional, run_regularized_solver
from sdplab.examples import generate_max_cut

problem = generate_max_cut(8, seed=0, unit_trace=True)
dual = RegularizedSDPDualFunctional(problem, EntropyReg(problem.dom))

bound = dual.bind(0.1, normalized=True)
result = run_regularized_solver(bound, verbose=0)
X = bound.primal_from_dual(result.dual)

problem.primal_objective(X)
```

$\varepsilon$ is a per-call argument, so a continuation schedule can lower it
without rebuilding anything; `bind(eps)` fixes it and yields a standard
single-argument `spacecore.Functional`.

The theoretical basis for the regularized SDP formulation — the smoothed dual,
the primal recovery map, and the $\varepsilon \downarrow 0$ limit — is developed
in [arXiv:2602.23144](https://arxiv.org/abs/2602.23144).

## Regularizers

| class | $\varphi(t)$ |
| --- | --- |
| `EntropyReg` | $t(\log t - 1)$ |
| `QuadraticReg` | $t^2/2$ |

## Examples

`sdplab.examples` ships three instances, chosen to differ in the structure of
$\mathcal{A}$:

- `generate_max_cut` — real, diagonal extraction. `unit_trace=True` rescales the
  variable so $\mathrm{Tr}\,X = 1$.
- `generate_random_qot` — quantum optimal transport: complex, with a stacked
  Hermitian-block codomain. The dual element holds an array of shape `(N, d, d)`.
- `generate_qubit_tomography` — zero cost, so pure feasibility.

## Backends

Everything is written against spacecore's backend contract, so NumPy, JAX, and
torch contexts all work. `run_regularized_solver` picks
`spacecore_optimize.minimize_optax` on a JAX backend and `spacecore_optimize.minimize_scipy`
otherwise.
