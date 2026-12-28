"""Small independent SCS models for the generic CVXPY solver."""

import cvxpy as cp
import numpy as np
import pytest
from scipy import sparse
from spacecore import (
    BlockMatrixLinOp, Context, DenseCoordinateSpace, DenseLinOp, DenseVectorSpace,
    EuclideanElementwiseJordanSpace, HermitianSpace, MatrixFreeLinOp, NumpyOps,
    SparseLinOp, TreeSpace,
)

from sdplab.examples import generate_max_cut, generate_random_qot
from sdplab.problem import SDPProblem
from sdplab.solvers import run_cvxpy_solver


TOL = 2e-5
SCS = dict(solver="SCS", eps=1e-7)


def _check(p, objective, constraints):
    """Compare the value to a separate model and certify the returned pair."""
    ref = cp.Problem(cp.Minimize(objective), constraints)
    value = ref.solve(**SCS)
    assert ref.status == cp.OPTIMAL

    x, y, model = run_cvxpy_solver(p, return_problem=True, **SCS)
    assert model.status == cp.OPTIMAL
    assert x.space == p.dom
    p.dom.check_member(x.payload)
    assert y.space == p.cod
    p.cod.check_member(y.payload)
    assert float(p.cod.norm(p.feasibility_gap(x))) < TOL
    assert np.min(p.dom.spectrum(x)) >= -TOL
    # SDPLab defines slack as A* y - C.
    assert np.max(p.dom.spectrum(p.dual_slack(y))) <= TOL
    primal = float(p.primal_objective(x))
    dual = float(p.dual_objective(y))
    assert abs(primal - dual) < TOL
    assert primal == pytest.approx(value, abs=TOL)
    assert model.value == pytest.approx(primal, abs=TOL)


@pytest.mark.parametrize("orthant", [False, True], ids=["two-psd", "psd-and-orthant"])
def test_coupled_block_cost(np_ctx, orthant):
    H = HermitianSpace(2, np_ctx)
    V = DenseVectorSpace((2,), np_ctx)
    left = DenseLinOp(np.stack([np.eye(2), np.diag([1., 0.])]), H, V)
    C = np.array([[1., -0.6], [-0.6, 0.]])
    X = cp.Variable((2, 2), symmetric=True)
    if orthant:
        D = np.array([0.1, -0.4, 0.3])
        G = EuclideanElementwiseJordanSpace((3,), np_ctx)
        right = DenseLinOp(np.array([[1., 1., 1.], [0., 1., 0.]]), G, V)
        z = cp.Variable(3, nonneg=True)
        total, entry, cost = cp.sum(z), z[1], D @ z
    else:
        D = np.array([[0.2, 0., 0.3], [0., -0.4, 0.], [0.3, 0., 0.1]])
        G = HermitianSpace(3, np_ctx)
        right = DenseLinOp(np.stack([np.eye(3), np.diag([0., 1., 0.])]), G, V)
        Z = cp.Variable((3, 3), PSD=True)
        total, entry, cost = cp.trace(Z), Z[1, 1], cp.trace(D @ Z)
    op = BlockMatrixLinOp(((left, right),))
    p = SDPProblem((C, D), op, np.array([2., 0.6]), np_ctx)
    _check(p, cp.trace(C @ X) + cost,
           [X >> 0, cp.trace(X) + total == 2, X[0, 0] + entry == 0.6])


def test_stacked_hermitian_matrix_free():
    ctx = Context(NumpyOps(), dtype="complex128")
    dom = HermitianSpace(2, ctx).stacked(2)
    cod = DenseVectorSpace((2,), ctx)
    A = MatrixFreeLinOp(lambda x: np.trace(x, axis1=-2, axis2=-1),
                        lambda y: y.real[:, None, None] * np.eye(2, dtype=complex),
                        dom, cod)
    C = np.array([[[0., -1j], [1j, 0.]], [[2., 1.], [1., 0.]]])
    p = SDPProblem(C, A, ctx.asarray([0.25, 0.75]), ctx)
    X, Z = [cp.Variable((2, 2), hermitian=True) for _ in range(2)]
    _check(p, cp.real(cp.trace(C[0] @ X) + cp.trace(C[1] @ Z)),
           [X >> 0, Z >> 0, cp.trace(X) == 0.25, cp.trace(Z) == 0.75])


@pytest.mark.parametrize("kind", ["composition", "sum", "adjoint", "tree-output"])
def test_operator_algebra(np_ctx, kind):
    H = HermitianSpace(2, np_ctx)
    V = DenseVectorSpace((2,), np_ctx)
    A1 = DenseLinOp(np.stack([np.diag([1., 0.]), np.diag([0., 1.])]), H, V)
    A2 = DenseLinOp(np.array([[2., 1.], [0., 3.]]), V, V)
    off = np.array([[0., 0.5], [0.5, 0.]])
    A3 = DenseLinOp(np.stack([off, -off]), H, V)
    C = np.array([[0.25, -1.], [-1., 0.5]])
    X = cp.Variable((2, 2), symmetric=True)
    constraints = [X >> 0]
    if kind == "sum":
        A, b = A1 + 2 * A3, np.array([1., 2.])
        constraints += [X[0, 0] + 2*X[0, 1] == 1, X[1, 1] - 2*X[0, 1] == 2]
    elif kind == "tree-output":
        row = DenseLinOp(off[None], H, DenseVectorSpace((1,), np_ctx))
        A, b = BlockMatrixLinOp(((A1,), (row,))), (np.array([1., 2.]), np.array([0.3]))
        constraints += [cp.diag(X) == [1., 2.], X[0, 1] == 0.3]
    else:
        A, b = A2 @ A1, np.array([4., 6.])
        if kind == "adjoint":
            A, b = A1.H @ A, np.diag(b)
        constraints += [cp.diag(X) == [1., 2.]]
    _check(SDPProblem(C, A, b, np_ctx), cp.trace(C @ X), constraints)


@pytest.mark.parametrize("storage", ["dense", "coo", "csr"])
@pytest.mark.parametrize("entry", [0j, 0.1 - 0.2j])
def test_complex_entry(storage, entry):
    ctx = Context(NumpyOps(), dtype="complex128")
    H, V = HermitianSpace(2, ctx), DenseVectorSpace((2,), ctx)
    rows = ctx.asarray([np.eye(2), [[0, 1], [0, 0]]])
    if storage == "dense":
        A = DenseLinOp(rows, H, V)
    else:
        mat = sparse.coo_matrix(rows.reshape(2, 4)).asformat(storage)
        A = SparseLinOp(mat, H, V)
    C = ctx.asarray([[0., -1j], [1j, 0.5]])
    p = SDPProblem(C, A, ctx.asarray([1., entry]), ctx)
    X = cp.Variable((2, 2), hermitian=True)
    _check(p, cp.real(cp.trace(C @ X)), [X >> 0, cp.trace(X) == 1, X[0, 1] == entry])


def test_matrix_shaped_outputs(np_ctx):
    H = HermitianSpace(2, np_ctx)
    W = DenseCoordinateSpace((2, 2), np_ctx)
    rows = np.stack([np.eye(2), np.diag([1., 0.]), np.diag([0., 1.]),
                     [[0., 0.5], [0.5, 0.]]])
    A = DenseLinOp(rows.reshape(2, 2, 2, 2), H, W)
    C = np.array([[1., -1.], [-1., -0.25]])
    p = SDPProblem(C, A, np.array([[3., 1.], [2., 0.4]]), np_ctx)
    X = cp.Variable((2, 2), symmetric=True)
    _check(p, cp.trace(C @ X), [X >> 0, cp.diag(X) == [1., 2.], X[0, 1] == 0.4])


def test_maxcut_diagonal():
    p = generate_max_cut(5, p=0.7, seed=3)
    X = cp.Variable((5, 5), symmetric=True)
    _check(p, cp.trace(p.C.element.value @ X), [X >> 0, cp.diag(X) == np.ones(5)])


def test_qot_partial_trace():
    p, _ = generate_random_qot(2, 2, (0.6, 0.4), seed=3)
    X = cp.Variable((4, 4), hermitian=True)
    _check(p, cp.real(cp.trace(p.C.element.value @ X)),
           [X >> 0, cp.partial_trace(X, (2, 2), axis=1) == p.b.value[0],
            cp.partial_trace(X, (2, 2), axis=0) == p.b.value[1]])


def test_forward_compilation_ignores_inconsistent_adjoint(np_ctx):
    H = HermitianSpace(2, np_ctx)
    V = DenseVectorSpace((1,), np_ctx)
    C = np.diag([1., 2.])
    X = cp.Variable((2, 2), PSD=True)
    ref = cp.Problem(cp.Minimize(cp.trace(C @ X)), [cp.trace(X) == 1])
    assert ref.solve(**SCS) == pytest.approx(1., abs=TOL)
    # The doubled adjoint alone would encode a trace of 1/2.
    A = MatrixFreeLinOp(lambda x: np.array([np.trace(x)]),
                        lambda y: 2 * y[0] * np.eye(2), H, V)
    p = SDPProblem(C, A, np.ones(1), np_ctx)
    x, y = run_cvxpy_solver(p, **SCS)
    assert float(p.primal_objective(x)) == pytest.approx(ref.value, abs=TOL)
    assert float(p.dual_objective(y)) == pytest.approx(ref.value, abs=TOL)
    assert np.linalg.eigvalsh(x.value).min() >= -TOL
    assert float(p.cod.norm(p.feasibility_gap(x))) < TOL
    # The true slack uses the trace adjoint, independently of the supplied one.
    assert np.linalg.eigvalsh(C - y.value[0] * np.eye(2)).min() >= -TOL


def test_nested_spaces_on_both_sides(np_ctx):
    H = HermitianSpace(2, np_ctx)
    T = TreeSpace({"left": H, "right": H})
    V = TreeSpace((H, T))
    A = MatrixFreeLinOp(lambda x: x, lambda y: y, V, V)
    eye = np.eye(2)
    b = (eye, {"left": 2 * eye, "right": 3 * eye})
    C = (3 * eye, {"left": 2 * eye, "right": eye})
    X, Y, Z = [cp.Variable((2, 2), PSD=True) for _ in range(3)]
    _check(SDPProblem(C, A, b, np_ctx), cp.trace(3 * X + 2 * Y + Z),
           [X == eye, Y == 2 * eye, Z == 3 * eye])


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_single_precision_cancelling_rows(dtype):
    ctx = Context(NumpyOps(), dtype=dtype)
    H, V = HermitianSpace(2, ctx), DenseVectorSpace((2,), ctx)
    D = np.array([[3., -1.], [-1., -4.]])
    A = DenseLinOp(ctx.asarray([np.eye(2), D]), H, V)
    C = np.diag([1., 2.])
    p = SDPProblem(ctx.asarray(C), A, ctx.asarray([2., -1.]), ctx)
    X = cp.Variable((2, 2), symmetric=dtype == "float32", hermitian=dtype == "complex64")
    objective = cp.trace(C @ X)
    _check(p, cp.real(objective) if dtype == "complex64" else objective,
           [X >> 0, cp.trace(X) == 2, cp.trace(D @ X) == -1])
