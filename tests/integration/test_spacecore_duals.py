"""Exercise SDPLab duals through SpaceCore algebra and compiled solver calls."""

import numpy as np
import pytest
import spacecore as sc

from sdplab.examples import generate_random_qot
from sdplab.problem import SDPProblem
from sdplab.regularization import EntropyReg, QuadraticReg, RegularizedSDPDualFunctional
from sdplab.solvers import run_regularized_solver
from sdplab.special.qot import QOTConstraintOp


@sc.use_check_level("none")
def test_jit_negated_dual_accepts_new_strengths():
    jax = pytest.importorskip("jax")
    p, _ = generate_random_qot(2, 2, (0.7, 0.3), seed=0)
    p = p.convert(sc.Context(sc.JaxOps(), dtype="complex128"))
    dual = RegularizedSDPDualFunctional(p, EntropyReg(p.dom))
    evaluate = jax.jit(lambda loss, y: loss.value_and_grad(y))
    y = p.cod.zeros()
    for eps in (0.9, 0.5):
        loss = -dual.bind(eps, normalized=True)
        # Rebuilding the negation reads the child's scalar codomain.
        value, grad = evaluate(loss, y)
        expected, direction = dual.value_and_grad(y, eps, True)
        np.testing.assert_allclose(value, -expected, atol=1e-12)
        np.testing.assert_allclose(grad.value, -direction.value, atol=1e-12)


@pytest.mark.parametrize("backend,dtype", [
    ("numpy", "complex64"), ("jax", "complex64"),
    ("torch", "complex64"), ("torch", "complex128"),
])
@pytest.mark.parametrize("reg", [EntropyReg, QuadraticReg])
@sc.use_check_level("none")
def test_uniform_qot_is_stationary_after_a_common_potential_shift(backend, dtype, reg):
    pytest.importorskip(backend)
    ops = getattr(sc, {"numpy": "NumpyOps", "jax": "JaxOps", "torch": "TorchOps"}[backend])
    ctx = sc.Context(ops(), dtype=dtype)
    A = QOTConstraintOp(d=2, N=2, ctx=ctx)
    state = A.dom.element(ctx.asarray(np.eye(4) / 4))
    p = SDPProblem(A.domain.zeros(), A, A.apply(state), ctx=ctx)
    eps = 1e-6
    bound = RegularizedSDPDualFunctional(p, reg(p.dom)).bind(eps, normalized=True)
    y = p.cod.element(ctx.asarray(np.stack([10 * np.eye(2)] * 2)))
    # Both marginals are I/2. The primal cost is just the penalty at I/4.
    expected = eps * (-np.log(4) - 1 if reg is EntropyReg else 1 / 8)

    def evaluate(z):
        value, grad = bound.value_and_grad(z)
        return value, grad, bound.primal_from_dual(z)

    if backend == "torch":
        import torch

        evaluate = torch.compile(evaluate, fullgraph=True, backend="eager")
    value, grad, recovered = evaluate(y)
    np.testing.assert_allclose(recovered.value, state.value, atol=2e-7)
    np.testing.assert_allclose(grad.value, 0, atol=2e-7)
    np.testing.assert_allclose(value, expected, rtol=2e-6)
    np.testing.assert_allclose(bound.value(y), expected, rtol=2e-6)
    if backend == "jax":
        optax = pytest.importorskip("optax")
        result = run_regularized_solver(
            bound, init_dual=y, method="optax", opt=optax.sgd(eps),
            max_iter=2, tol=1e-5, verbose=0,
        )
        assert result.converged and result.num_iters == 0
        np.testing.assert_allclose(result.final_loss, expected, rtol=2e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@sc.use_check_level("none")
def test_recovery_uses_bound_normalization_unless_overridden(backend):
    module = pytest.importorskip(backend)
    ops = getattr(sc, {"numpy": "NumpyOps", "jax": "JaxOps", "torch": "TorchOps"}[backend])
    ctx = sc.Context(ops(), dtype="complex64")
    A = QOTConstraintOp(d=2, N=2, ctx=ctx)
    eye = ctx.asarray(np.eye(4))
    p = SDPProblem(A.domain.zeros(), A, A.apply(A.dom.element(eye)), ctx=ctx)
    dual = RegularizedSDPDualFunctional(p, EntropyReg(p.dom))
    free = dual.bind(1.0)
    fixed = dual.bind(1.0, normalized=True)

    def recover(y):
        return (free.primal_from_dual(y), fixed.primal_from_dual(y),
                free.primal_from_dual(y, True), fixed.primal_from_dual(y, normalized=False))

    if backend == "jax":
        recover = module.jit(recover)
    if backend == "torch":
        recover = module.compile(recover, fullgraph=True, backend="eager")
    for x, target in zip(recover(p.cod.zeros()), (eye, eye / 4, eye / 4, eye)):
        np.testing.assert_allclose(x.value, target, atol=1e-6)
