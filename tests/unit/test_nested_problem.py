"""The same three blocks with a nested space and with a nested layout."""

import numpy as np
from spacecore import HermitianSpace, MatrixFreeLinOp, TreeSpace

from sdplab.problem import SDPProblem


def test_tree_valued_leaf_in_cost_and_rhs(np_ctx):
    H = HermitianSpace(2, np_ctx)
    T = TreeSpace({"left": 0, "right": 0}, (H, H), ctx=np_ctx)
    flat = TreeSpace((0, {"left": 0, "right": 0}), (H, H, H), ctx=np_ctx)
    nested = TreeSpace((0, 0), (H, T), ctx=np_ctx)
    I = np.eye(2)
    b = (I, {"left": 2 * I, "right": 3 * I})
    for space in (flat, nested):
        op = MatrixFreeLinOp(lambda x: x, lambda y: y, space, space)
        for value in (b, space.element(b)):
            p = SDPProblem(value, op, value, np_ctx)
            np.testing.assert_array_equal(p.C.element[1]["right"], 3 * I)
            np.testing.assert_array_equal(p.b[1]["left"], 2 * I)
            assert p.primal_objective(b) == 28
            assert p.cod.norm(p.feasibility_gap(b)) == 0
