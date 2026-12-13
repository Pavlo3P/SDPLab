"""A one-dimensional Hermitian block has no off-diagonal coordinates."""

import cvxpy as cp
import numpy as np
from spacecore import Context, HermitianSpace, MatrixFreeLinOp, NumpyOps, TreeSpace

from sdplab.problem import SDPProblem
from sdplab.solvers import run_cvxpy_solver


def test_complex_scalar_psd_block_and_matrix():
    ctx = Context(NumpyOps(), dtype="complex128")
    H = HermitianSpace(2, ctx)
    S = HermitianSpace(1, ctx)
    V = TreeSpace((0, 0), (H, S), ctx=ctx)
    A = MatrixFreeLinOp(lambda x: x, lambda y: y, V, V)
    b = (ctx.asarray([[1., 0.5j], [-0.5j, 1.]]), ctx.asarray([[2.]]))
    p = SDPProblem(b, A, b, ctx)
    X, z = cp.Variable((2, 2), hermitian=True), cp.Variable(nonneg=True)
    ref = cp.Problem(cp.Minimize(cp.real(cp.trace(b[0] @ X)) + 2 * z),
                     [X >> 0, X == b[0], z == 2])
    value = ref.solve(solver="SCS", eps=1e-7)
    x, y = run_cvxpy_solver(p, solver="SCS", eps=1e-7)
    assert float(V.norm(p.feasibility_gap(x))) < 1e-5
    assert np.max(V.spectrum(p.dual_slack(y))) < 1e-5
    np.testing.assert_allclose([p.primal_objective(x), p.dual_objective(y)], value, atol=1e-5)
