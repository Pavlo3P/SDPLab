"""Check leading copy axes on matrix-free constraints and Hermitian costs."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from sdplab.examples import generate_max_cut, generate_random_qot
from sdplab.problem import SparseHermitianCost


def test_maxcut_blocks_and_materialization():
    op = generate_max_cut(6, seed=0).A
    xs = np.arange(72.0).reshape(2, 6, 6)
    xs = xs + xs.transpose(0, 2, 1)
    ys = np.stack([np.diag(x) for x in xs])
    np.testing.assert_array_equal(op.vapply(op.dom.stacked(len(xs)).element(xs)).value, ys)
    adjoints = op.rvapply(op.cod.stacked(len(ys)).element(ys))
    np.testing.assert_array_equal(adjoints.value, np.stack([np.diag(y) for y in ys]))
    np.testing.assert_array_equal(op.to_matrix(), op.to_dense().reshape(6, 36))


def test_qot_blocks_keep_batch_and_site_axes_separate():
    p, state = generate_random_qot(2, 2, (0.6, 0.4), seed=3)
    op = p.A
    xs = np.stack([state.value, p.C.element.value, -state.value])
    ys = np.stack([op.apply(p.dom.element(x)).value for x in xs])
    assert ys.shape == op.cod.stacked(3).shape == (3, 2, 2, 2)
    np.testing.assert_allclose(op.vapply(op.dom.stacked(len(xs)).element(xs)).value, ys)
    adjoints = op.rvapply(op.cod.stacked(len(ys)).element(ys))
    expected = np.stack([op.rapply(p.cod.element(y)).value for y in ys])
    np.testing.assert_allclose(adjoints.value, expected)
    np.testing.assert_allclose((op.H @ op).apply(state).value, op.rapply(p.b).value)
    assert op.vapply(p.dom.stacked(0).element(xs[:0])).value.shape == ys[:0].shape
    assert op.rvapply(p.cod.stacked(0).element(ys[:0])).value.shape == xs[:0].shape


def test_cost_preserves_leading_axes():
    p, _ = generate_random_qot(2, 2, (1.0,), seed=0)
    matrix = p.C.element.value
    xs = np.arange(24).reshape(2, 3, 4).astype(matrix.dtype)
    for cost in (p.C, SparseHermitianCost(csr_matrix(matrix), p.dom)):
        np.testing.assert_allclose(cost.matvec_batch(xs), xs @ matrix.T)
        with pytest.raises(ValueError):
            cost.matvec_batch(xs.reshape(3, 4, 2))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_compiled_kron_sum_handles_a_change_of_site_count(backend):
    module = pytest.importorskip(backend)
    import spacecore as sc
    from sdplab.linalg.dense import kron_sum

    ops = getattr(sc, {"numpy": "NumpyOps", "jax": "JaxOps", "torch": "TorchOps"}[backend])
    ctx = sc.Context(ops(), dtype="complex128")

    def adjoint(y):
        return kron_sum(ctx, y)

    # Reuse one callable so Torch sees a symbolic site count on the second trace.
    if backend == "torch":
        adjoint = module.compile(adjoint, fullgraph=True, backend="eager")
    elif backend == "jax":
        adjoint = module.jit(adjoint)
    for n, d in [(3, 2), (2, 3), (1, 2)]:
        u = np.arange(n * d * d).reshape(n, d, d)
        blocks = u + u.transpose(0, 2, 1) + 1j * (u - u.transpose(0, 2, 1))
        expected = sum(
            np.kron(np.kron(np.eye(d**i), block), np.eye(d**(n - 1 - i)))
            for i, block in enumerate(blocks)
        )
        np.testing.assert_array_equal(adjoint(ctx.asarray(blocks)), expected)
