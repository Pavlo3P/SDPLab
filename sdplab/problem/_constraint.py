# Copyright 2026 Pavlo Pelikh
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Constraint operators with an explicit cvxpy encoding.

The reference solver in :mod:`sdplab.solvers._cvxpy` compiles the forward
action on a real basis. For direct use with Hermitian matrix variables,
constraint operators also expose a per-constraint encoding.

    :meth:`ConstraintOp.to_cvxpy` returns ``[A_0, ..., A_{m-1}]`` such that the
    ``i``-th scalar equality of the SDP is

    .. math::

        \operatorname{Re}\operatorname{Tr}[A_i\, X] = b_i,

    where ``b = rhs_to_cvxpy(problem.b)`` is the matching real right-hand side
    and ``X`` is the primal cone variable in :attr:`dom`.

This ``trace`` convention is what cvxpy consumes natively (it accepts a sparse
``A_i`` in ``cp.trace(A_i @ X)``), and it is the convention the QOT partial-trace
operator already builds its Hermitian generators in.

For equality constraints written with the left side minus the right side,
pass the negated CVXPY multipliers to :meth:`ConstraintOp.dual_from_cvxpy`.
It reassembles the dual element in the codomain geometry.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from spacecore import (
    Context,
    NumpyOps,
    LinOp,
    DenseLinOp,
    SparseLinOp,
    EuclideanJordanAlgebraSpace,
    InnerProductSpace,
    DenseArray,
    SparseArray,
)


class ConstraintOp(LinOp[EuclideanJordanAlgebraSpace, InnerProductSpace]):
    r"""Linear constraint operator :math:`\mathcal{A}: \operatorname{dom} \to \operatorname{cod}` with a cvxpy encoding.

    Beyond the :class:`~spacecore.LinOp` action, a constraint operator knows how
    to present itself to cvxpy as a list of per-constraint matrices (see the
    module docstring). Concrete backends:

    - :class:`DenseConstraintOp` / :class:`SparseConstraintOp` wrap a stored
      operator tensor and derive the ``A_i`` from it.
    - :class:`MatrixFreeConstraintOp` is defined only by ``apply``/``rapply``
      and materializes the ``A_i`` through the adjoint; the QOT operator extends
      it and overrides :meth:`to_cvxpy` with a cheaper Hermitian-generator form.
    - :class:`WrappedConstraintOp` adapts an arbitrary :class:`~spacecore.LinOp`
      by delegation, keeping it matrix-free.
    """

    @abstractmethod
    def to_cvxpy(self) -> list[DenseArray | SparseArray]:
        r"""Return the per-constraint matrices ``[A_0, ..., A_{m-1}]``.

        Each ``A_i`` lives in the domain matrix space and is oriented so that
        the ``i``-th equality reads :math:`\operatorname{Re}\operatorname{Tr}[A_i X] = b_i`.
        """

    def rhs_to_cvxpy(self, b: Any) -> DenseArray:
        r"""Return the real right-hand side matching the rows of :meth:`to_cvxpy`.

        The default flattens ``b`` into ``cod`` coordinates and takes the real
        part -- correct when the codomain is a real coordinate space of ``m``
        scalar constraints. Operators with a structured codomain (e.g. QOT's
        Hermitian marginals reduced to real generators) override this.
        """
        return self.ops.real(self.cod.flatten(b))

    def dual_from_cvxpy(self, y: DenseArray) -> Any:
        r"""Reassemble a per-constraint value vector into a :attr:`cod` element.

        The solver supplies signed multipliers in the coordinates used by
        :meth:`rhs_to_cvxpy`. The inverse Riesz map turns that covector into
        a dual variable for the declared inner product.
        """
        coords = self.cod.ctx.asarray(y)
        if self.cod.is_euclidean:
            return self.cod.unflatten(coords)
        return self.cod.riesz_inverse(self.cod._unflatten_core(coords))

    @classmethod
    def from_linop(cls, op: LinOp) -> ConstraintOp:
        raise NotImplementedError()


class MatrixFreeConstraintOp(ConstraintOp):
    r"""Constraint operator defined only by ``apply``/``rapply`` (no stored matrix).

    The default :meth:`to_cvxpy` materializes each constraint matrix as
    :math:`A_i = \mathcal{A}^\dagger R_{\rm cod}^{-1} e_i`, the adjoint applied
    to the representative of the ``i``-th coordinate functional. For a Hermitian
    domain this is exactly the matrix for
    which :math:`\operatorname{Tr}[A_i X] = (\mathcal{A}X)_i`. Subclasses with a
    cheaper or reduced encoding (e.g. :class:`~sdplab.special.qot.QOTConstraintOp`)
    override :meth:`to_cvxpy`, :meth:`rhs_to_cvxpy`, and :meth:`dual_from_cvxpy`.

    The default assumes a real coordinate codomain, so that the unit vectors
    ``e_i`` are valid codomain members.
    """

    def to_cvxpy(self) -> list[DenseArray]:
        """Materialize one constraint per codomain coordinate."""
        m = self.cod.size
        eye = self.ops.eye(m, dtype=self.dtype)
        # A row reads one coordinate, so lift the unit covector before taking the adjoint.
        lift = self.cod.unflatten if self.cod.is_euclidean else self.dual_from_cvxpy
        return [self.rapply(lift(eye[i])).value for i in range(m)]


class WrappedConstraintOp(MatrixFreeConstraintOp):
    r"""Adapt an arbitrary :class:`~spacecore.LinOp` into a constraint operator.

    This is the fallback used by :func:`sdplab.problem._base._dispatch_constraint`
    for a user-supplied operator that is neither a
    :class:`~spacecore.DenseLinOp` nor a :class:`~spacecore.SparseLinOp` -- a
    hand-written matrix-free operator, an algebra expression, and so on. The
    wrapper only forwards ``apply``/``rapply``, so the operator stays
    matrix-free for the first-order solvers; the per-constraint matrices are
    built lazily by the inherited :meth:`MatrixFreeConstraintOp.to_cvxpy` and
    only if the cvxpy backend is actually called.

    As for every :class:`MatrixFreeConstraintOp`, the default cvxpy encoding
    assumes a real coordinate codomain. Wrap a structured-codomain operator in a
    subclass that overrides :meth:`~ConstraintOp.to_cvxpy`,
    :meth:`~ConstraintOp.rhs_to_cvxpy`, and :meth:`~ConstraintOp.dual_from_cvxpy`.
    """

    def __init__(self, op: LinOp, ctx: Context | str | None = None):
        """Wrap ``op``, converting it (and its spaces) onto the resolved context."""
        if not isinstance(op, LinOp):
            raise TypeError(
                f"WrappedConstraintOp requires a LinOp; got {type(op).__name__}."
            )
        super().__init__(op.dom, op.cod, ctx)
        self.op = op.convert(self.ctx)

    def _apply_core(self, x: Any) -> Any:
        """Delegate raw payloads after the outer operator checks membership."""
        return self.op._apply_core(x)

    def _rapply_core(self, y: Any) -> Any:
        """Apply the adjoint of the wrapped operator."""
        return self.op._rapply_core(y)

    def _vapply_core(self, xs: Any) -> Any:
        return self.op._vapply_core(xs)

    def _rvapply_core(self, ys: Any) -> Any:
        return self.op._rvapply_core(ys)

    def to_dense(self) -> DenseArray:
        """Delegate dense materialization, keeping any efficient override."""
        return self.op.to_dense()

    def to_matrix(self) -> DenseArray:
        """Delegate flat-matrix materialization, keeping any efficient override."""
        return self.op.to_matrix()

    def tree_flatten(self):
        """Return children and auxiliary data for JAX PyTree flattening."""
        return (self.op,), ()

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Rebuild the wrapper from JAX PyTree data."""
        (op,) = children
        return cls(op)

    def _convert(self, new_ctx) -> "WrappedConstraintOp":
        return type(self)(self.op.convert(new_ctx), new_ctx)

    @classmethod
    def from_linop(cls, op: LinOp) -> "WrappedConstraintOp":
        """Wrap any :class:`~spacecore.LinOp` without materializing it."""
        return cls(op)


class DenseConstraintOp(ConstraintOp, DenseLinOp):
    r"""Constraint operator backed by a dense coordinate tensor.

    The stored tensor ``T`` of shape ``cod.shape + dom.shape`` acts by
    :math:`(\mathcal{A}X)_i = \sum_{jk} T_{i,jk} X_{jk}` (a Frobenius pairing,
    no conjugation). To present the ``trace`` convention
    :math:`\operatorname{Tr}[A_i X] = (\mathcal{A}X)_i`, the ``i``-th constraint
    matrix is the **transpose** of the ``i``-th tensor slice, ``A_i = T_i^{T}``.

    Note the conjugation carefully: for a genuinely complex Hermitian slice the
    transpose already equals the conjugate, ``T_i^{T} = \overline{T_i}``, and
    that is the correct Hermitian matrix for which ``Tr[A_i X]`` reproduces the
    operator. A conjugate-*transpose* ``T_i^{H}`` would instead return ``T_i``
    itself and break the identity. The transpose is a no-op only for the real
    symmetric constraint matrices of a real SDP.
    """

    def to_cvxpy(self) -> list[DenseArray]:
        T = self.to_dense()
        return [self.ops.transpose(T[i]) for i in range(self.cod.size)]

    def _convert(self, new_ctx) -> "DenseConstraintOp":
        return type(self).from_linop(DenseLinOp._convert(self, new_ctx))

    @classmethod
    def from_linop(cls, op: DenseLinOp) -> "DenseConstraintOp":
        """Wrap an existing :class:`~spacecore.DenseLinOp` as a constraint operator."""
        return cls(op.A, op.dom, op.cod, op.ctx)


def _scipy_sparse(ops: Any, matrix: SparseArray) -> SparseArray:
    """Move a sparse matrix to the CVXPY host without forming a dense array."""
    if ops.family == "jax":
        return ops._to_scipy_sparse(NumpyOps(), matrix)
    if ops.family == "torch":
        from scipy.sparse import coo_matrix

        coo = matrix.detach().cpu().to_sparse_coo().coalesce()
        return coo_matrix((coo.values().numpy(), tuple(coo.indices().numpy())), shape=coo.shape)
    if ops.family == "cupy":
        return matrix.get()
    return matrix


class SparseConstraintOp(ConstraintOp, SparseLinOp):
    r"""Constraint operator backed by a sparse coordinate matrix.

    :attr:`~spacecore.SparseLinOp.A` stores the flattened ``(m, dom.size)``
    matrix whose ``i``-th row, reshaped to ``dom.shape``, is the operator tensor
    slice ``T_i``. :meth:`to_cvxpy` returns each ``A_i = T_i^{T}`` as a sparse
    ``(n, n)`` matrix (the ``trace`` convention). As for the dense case the map
    is a plain transpose, which for a complex Hermitian slice equals its
    conjugate ``\overline{T_i}`` -- the correct Hermitian matrix -- and is a
    no-op only for a real symmetric SDP; it keeps large constraints sparse.

    :meth:`to_cvxpy` reads SciPy storage through CSR so COO and DIA inputs
    support row slicing without densifying the constraints.
    """

    def to_cvxpy(self) -> list[SparseArray]:
        shape = self.dom.shape
        A = _scipy_sparse(self.ops, self.A).tocsr()
        return [A[i:i + 1, :].reshape(shape).T for i in range(self.cod.size)]

    def _convert(self, new_ctx) -> "SparseConstraintOp":
        if new_ctx.ops.family == "numpy":
            matrix = new_ctx.assparse(_scipy_sparse(self.ops, self.A))
            return type(self)(matrix, self.dom, self.cod, new_ctx)
        return type(self).from_linop(SparseLinOp._convert(self, new_ctx))

    @classmethod
    def from_linop(cls, op: SparseLinOp) -> "SparseConstraintOp":
        """Wrap an existing :class:`~spacecore.SparseLinOp` as a constraint operator."""
        return cls(op.A, op.dom, op.cod, op.ctx)
