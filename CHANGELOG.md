# Changelog

## [0.0.4] - 2026-12-28

Requires `spacecore >= 0.6.1, < 0.7` and `spacecore-optimize >= 0.0.3`.

### Changed

- Problem methods take `Element` objects, and solver outputs are read through `.value`.
  Problem construction still accepts array data.
- QOT and tomography use SpaceCore's dtype-dependent Hermitian tolerances. Pass zero for
  both tolerances to require exact symmetry.
- `BoundDualFunctional.primal_from_dual` follows the form the dual was bound with. It
  defaulted to `normalized=True` while `bind` defaults to `normalized=False`, so the default
  bind, solve and recover path returned a unit-trace primal for a problem of another trace.
  An explicit `normalized=` still selects either form.
- `RegularizedSDPDualFunctional` and `BoundDualFunctional` implement `_value_core`,
  `_grad_core` and `_value_and_grad_core`. SpaceCore refuses a public override of `value` or
  `grad`, so a subclass overrides the cores.

### Fixed

- Matrix-free CVXPY export and dual recovery account for the codomain metric.
- A sparse constraint or cost held as JAX BCOO or Torch COO reaches CVXPY. It failed on
  array conversion before. The solve returns its results on the input backend.
- A fixed-trace QOT dual keeps its mass when the spectrum is shifted.
- A `BoundDualFunctional` rebuilt from its pytree keeps its codomain, so `jax.jit` of a
  negated bound QOT loss no longer raises `AttributeError`.
- A QOT dual compiled with `torch.compile` can be reused after the number of sites changes.
- The CVXPY solver handles nested spaces on both sides, complex scalar PSD blocks, and
  tree-valued leaves in the cost and the right-hand side.

### Tests

- A constructed entropy problem with a known solution runs through NumPy with SciPy, JAX
  with SciPy, and JAX with Optax on a weighted tree.

## [0.0.3] - 2026-10-18

### Fixed

- `sdplab.examples`, `sdplab.special`, `sdplab.linalg` and `sdplab.solvers` are
  reachable as attributes after a bare `import sdplab` (resolved lazily, so
  CVXPY still loads only on first use).
- `sdplab.special` exposes its `pauli` and `qot` submodules.

## [0.0.2] - 2026-10-17

Ported to `spacecore >= 0.5, < 0.6`; the optimizer adapters now come from the
separate `spacecore-optimize` package.

### Changed

- Pytree registration uses SpaceCore's `PyTreeNode` base instead of the removed
  `jax_pytree_class` decorator; `minimize_scipy`/`minimize_optax` are imported
  from `spacecore_optimize`.
- Validation policy is per object, not per `Context`: the example builders build
  under `use_check_level("none")`, eigenvalue spaces inherit the check level of
  the space they describe, and `QOTConstraintOp.convert` keeps its level.
- `ConstraintOp.dual_from_cvxpy` casts the solver's real vector to the codomain
  dtype before `unflatten`, which now checks it.

### Removed

- `solvers._common.loop_functional`: SpaceCore 0.5 turns checks off while a
  backend traces, which was its purpose under `jax.jit`.

## [0.0.1] - 2026-08-16

Initial release, built on `spacecore >= 0.4.2, < 0.5`. Problem data, spectral
regularizers, and the smoothed dual are the package; every first-order
optimization loop is delegated to `spacecore.optimize`.

### Added

- **Problem data** (`sdplab.problem`) — `SDPProblem` holding `(C, A, b)` over any
  Euclidean Jordan algebra domain, including `TreeSpace`. Costs are operators
  (`Cost`, `ElementCost`, `HermitianCost` and dense/sparse variants), not just
  stored elements, so a Hermitian cost also acts on vectors. Constraint operators
  (`ConstraintOp`) carry an explicit cvxpy encoding: `to_cvxpy` returns
  per-constraint matrices in the `Re Tr[A_i X] = b_i` convention, with
  `rhs_to_cvxpy`/`dual_from_cvxpy` inverting the row layout. `DenseConstraintOp`
  and `SparseConstraintOp` read the `A_i` from storage; `MatrixFreeConstraintOp`
  materializes them through the adjoint; `WrappedConstraintOp` adapts an arbitrary
  `LinOp` without densifying it.

- **Spectral regularizers** (`sdplab.regularization`) — `Regularizer` applies a
  scalar convex `φ` spectrally over the domain, with `EntropyReg` and
  `QuadraticReg`. Every `phi` carries the domain indicator: `+inf` below a small negative tolerance, the limit value
  inside it, so `phi` is the Fenchel partner of the `phi_star` beside it.

- **Unit-trace primal recovery** — the trace constraint's multiplier enters
  additively in the argument of `ψ'`, not as a division, so the softmax
  `g_i / Σ g_j` is the fixed-trace primal only where `log ψ'` is affine — which
  holds for the entropy family. The smoothed dual route assumes a unit-trace
  primal.

- **Smoothed dual** (`sdplab.regularization`) — `RegularizedSDPDualFunctional`
  evaluates `D_ε(y) = ⟨b,y⟩ − ε Tr[ψ((A†y − C)/ε)]` and recovers the primal from
  the dual slack. ε is a per-call argument, so a continuation schedule varies it
  without rebuilding; `bind(eps)` fixes it and yields a standard single-argument
  `Functional`.

- **Solvers** (`sdplab.solvers`) — `run_regularized_solver` takes a
  `BoundDualFunctional` and dispatches to `spacecore.minimize_scipy` or
  `spacecore.minimize_optax`, translating results into `OptimizeResult`.
  `run_cvxpy_solver` is the reference backend.

- **Examples** (`sdplab.examples`) — `generate_max_cut` (with `unit_trace` for the
  rescaled variable), `generate_random_qot`, `generate_qubit_tomography`, plus the
  operators and the Erdős–Rényi sampler behind them.

- **Domain-specific** (`sdplab.special`) — QOT partial-trace operator with a sparse
  materialization and a reduced Hermitian-generator cvxpy encoding, a dedicated QOT
  dual solver, and Pauli string/sum algebra. `sdplab.linalg` carries the Kronecker
  and partial-trace kernels.

### Notes

- Top-level solver entry points resolve lazily (PEP 562), so `import sdplab` does
  not pull in CVXPY.
- `RegularizedSDPDualFunctional` always reports the *maximization* objective;
  negate through the spacecore functional algebra (`-bound`) for a minimizer.
