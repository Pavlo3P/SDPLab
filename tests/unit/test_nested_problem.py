"""The same three blocks with a nested space and with a nested layout."""

import numpy as np
from spacecore import Factors, HermitianSpace, MatrixFreeLinOp, TreeSpace

from sdplab.problem import SDPProblem, SparseHermitianCost


def test_tree_valued_leaf_in_cost_and_rhs(np_ctx):
    H = HermitianSpace(2, np_ctx)
    T = TreeSpace({"left": H, "right": H})
    flat = TreeSpace((H, {"left": H, "right": H}))
    nested = TreeSpace((H, T))
    eye = np.eye(2)
    b = (eye, {"left": 2 * eye, "right": 3 * eye})
    for space in (flat, nested):
        op = MatrixFreeLinOp(lambda x: x, lambda y: y, space, space)
        for value in (b, space.element(b)):
            p = SDPProblem(value, op, value, np_ctx)
            np.testing.assert_array_equal(p.C.element.value[1]["right"], 3 * eye)
            np.testing.assert_array_equal(p.b.value[1]["left"], 2 * eye)
            assert p.primal_objective(space.element(b)) == 28
            assert p.cod.norm(p.feasibility_gap(space.element(b))) == 0


def test_factored_cost_stays_factored_until_materialized(np_ctx):
    H = HermitianSpace(2, np_ctx)
    op = MatrixFreeLinOp(lambda x: x, lambda y: y, H, H)
    cost = H.element((np.array([[1.0], [2.0]]), np.array([3.0])))
    p = SDPProblem(cost, op, np.eye(2), np_ctx)

    assert p.primal_objective(p.b) == 15
    assert isinstance(p.C.element.payload, Factors)
    np.testing.assert_array_equal(p.C.to_dense(), [[3, 6], [6, 12]])
    np.testing.assert_array_equal(p.C.to_cvxpy(), p.C.to_dense())


def test_sparse_cost_pairs_with_factored_primal():
    from scipy.sparse import csr_matrix
    from spacecore import Context

    H = HermitianSpace(2, Context("numpy", dtype=np.complex128))
    matrix = np.array([[1., 2j], [-2j, 3.]])
    cost = SparseHermitianCost(csr_matrix(matrix), H)
    x = H.element((np.array([[1.], [2j]]), np.array([3.])))
    assert cost.inner(x) == np.trace(matrix @ H.densify(x).value).real
