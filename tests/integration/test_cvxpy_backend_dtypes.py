"""Solve in NumPy coordinates and restore the caller's backend and dtype."""

import numpy as np
import pytest
from spacecore import Context, NumpyOps

from sdplab.examples import generate_max_cut, generate_random_qot
from sdplab.solvers import run_cvxpy_solver
from sdplab.special.pauli import PauliSum
from sdplab.special.qot import solve_qot_dual


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_solver_result_context(backend, dtype):
    if backend == "torch":
        pytest.importorskip("torch")
        from spacecore import TorchOps
        ops = TorchOps()
    elif backend == "jax":
        pytest.importorskip("jax")
        from spacecore import JaxOps
        ops = JaxOps()
    else:
        ops = NumpyOps()
    ctx = Context(ops, dtype=dtype)
    solvers = [run_cvxpy_solver]
    if dtype.startswith("complex"):
        p, _ = generate_random_qot(2, 2, (0.6, 0.4), seed=3, ctx=ctx)
        solvers.append(solve_qot_dual)
    else:
        p = generate_max_cut(4, seed=3, ctx=ctx)
    for solve in solvers:
        x, y = solve(p, solver="SCS", eps=1e-7)
        assert x.space == p.dom and y.space == p.cod
        assert isinstance(x.value, type(p.b.value)) and isinstance(y.value, type(p.b.value))
        assert x.value.dtype == y.value.dtype == ctx.dtype
        assert float(p.cod.norm(p.feasibility_gap(x))) < 1e-4
        assert abs(float(p.primal_objective(x) - p.dual_objective(y))) < 1e-4
        assert np.linalg.eigvalsh(np.asarray(x.value)).min() >= -1e-4


def test_pauli_expansion_torch_mixed_dtype():
    pytest.importorskip("torch")
    from spacecore import TorchOps

    M = np.array([[0., -1j], [1j, 0.]])
    for dtype in ("float32", "float64", "complex64", "complex128"):
        ctx = Context(TorchOps(), dtype=dtype)
        np.testing.assert_allclose(PauliSum.from_matrix(M, ctx=ctx).materialize(), M)
