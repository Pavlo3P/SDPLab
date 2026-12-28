"""Recover a prescribed positive definite state and its entropy-regularized value."""

import numpy as np
import pytest
import spacecore as sc

from sdplab import EntropyReg, RegularizedSDPDualFunctional, SDPProblem, run_regularized_solver
from sdplab.special.qot import QOTConstraintOp


@pytest.mark.parametrize("backend,method", [("numpy", "scipy"), ("jax", "scipy"), ("jax", "optax")])
def test_known_entropy_solution_on_weighted_tree(backend, method):
    """Use a non-unit trace and a nonzero dual so neither normalization nor a cold start can pass."""
    if backend == "jax":
        pytest.importorskip("jax")
    ctx = sc.Context(sc.JaxOps() if backend == "jax" else sc.NumpyOps(), dtype=np.float64)
    H = sc.HermitianSpace(2, ctx)
    weights = np.array([2., 3.])
    Y = sc.TreeSpace(tuple(
        sc.DenseCoordinateSpace((1,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([w])))
        for w in weights
    ))

    # Split the diagonal into two leaves. SpaceCore supplies the metric correction.
    A = sc.MatrixFreeLinOp(
        lambda x: (x[:1, 0], x[1:, 1]), None, H, Y,
        euclidean_rapply=lambda y: ctx.ops.diag(ctx.ops.concatenate(y, axis=0)),
    )
    eps = 0.4
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    spectrum = np.array([0.3, 1.2])
    expected = (rotation * spectrum) @ rotation.T
    log_expected = (rotation * np.log(spectrum)) @ rotation.T
    multiplier = weights * np.array([0.12, -0.08])
    # Compute b and C independently of the operator and its adjoint.
    b = tuple(ctx.asarray([v]) for v in expected.diagonal())
    problem = SDPProblem(ctx.asarray(np.diag(multiplier) - eps * log_expected), A, b)
    bound = RegularizedSDPDualFunctional(problem, EntropyReg(H)).bind(eps)
    assert problem.ctx == bound.ctx == ctx
    options = dict(opt=pytest.importorskip("optax").lbfgs()) if method == "optax" else {}
    result = run_regularized_solver(bound, method=method, tol=1e-11, max_iter=100, verbose=0, **options)
    assert result.converged and result.num_iters > 0
    assert result.dual.space == Y
    assert all(isinstance(leaf, type(ctx.asarray([0.]))) for leaf in result.dual.value)
    recovered = bound.primal_from_dual(result.dual)
    assert recovered.space == H
    assert float(H.norm(recovered - H.element(ctx.asarray(expected)))) < 1e-6
    value = multiplier @ expected.diagonal() - eps * spectrum.sum()
    assert result.final_loss == pytest.approx(value, abs=1e-9)


@sc.use_check_level("standard")
def test_qot_honors_default_and_explicit_hermitian_tolerances():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.complex128)
    rounded = ctx.asarray(np.eye(4) + 1e-14 * np.eye(4, k=1))
    op = QOTConstraintOp(d=2, N=2, ctx=ctx)
    assert op.apply(op.dom.element(rounded)).space == op.cod
    exact = QOTConstraintOp(d=2, N=2, ctx=ctx, atol=0., rtol=0.)
    with pytest.raises(sc.SpaceValidationError):
        exact.dom.element(rounded)
