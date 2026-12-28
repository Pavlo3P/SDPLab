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


r"""CVXPY reference backend for any :class:`~sdplab.problem.SDPProblem`.

The single public entry point is :func:`run_cvxpy_solver`.

Encoding
--------
Every space is read in *real coordinates*:

- a Hermitian (or real symmetric) block: its diagonal, then
  :math:`\sqrt2\operatorname{Re}X_{jk}` and, if complex,
  :math:`\sqrt2\operatorname{Im}X_{jk}` for :math:`j<k`;
- any other coordinate block: the real parts of its entries and, if complex,
  their imaginary parts;
- stacks and trees: the coordinates of their copies and leaves, in order.

With domain coordinates :math:`t`, domain basis :math:`e_j` and codomain
coordinates :math:`\operatorname{coords}`, the problem becomes

.. math::

    \min_{t \in K}\ c^\top t
    \quad\text{s.t.}\quad
    M t = \beta,
    \qquad
    c_j = \langle C, e_j\rangle,\quad
    M_{\cdot j} = \operatorname{coords}(\mathcal{A} e_j),\quad
    \beta = \operatorname{coords}(b),

where :math:`K` has one PSD cone per Hermitian block, one nonnegative
orthant per real elementwise Jordan block, and is free elsewhere. Only
``A.apply`` (batched through ``vapply``) and ``C.inner`` are used, so any
operator and any inner product on either space compile alike.

Dual
----
CVXPY's equality multiplier :math:`\lambda` prices the coordinates of
:math:`\mathcal{A}X - b`. The dual :math:`y` is its Riesz representer in the
codomain: :math:`G z = \lambda` with
:math:`G_{ik} = \operatorname{Re}\langle f_i, f_k\rangle` for the codomain
basis :math:`f_i`, and :math:`y = \sum_i z_i f_i`. For a Euclidean codomain
:math:`G` is the identity.
"""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple, Tuple

import numpy as np
import scipy.sparse as sps
import cvxpy as cp

from spacecore import (
    Context,
    DenseCoordinateSpace,
    ElementwiseJordanSpace,
    HermitianSpace,
    JordanAlgebraSpace,
    NumpyOps,
    StackedSpace,
    TreeSpace,
)

from ..problem import SDPProblem, as_member

_CHUNK = 256  # basis elements per batched apply


class _Block(NamedTuple):
    """One leaf array: ``copies`` stacked copies of a ``shape`` block."""

    herm: bool
    shape: Tuple[int, ...]
    copies: Tuple[int, ...]
    complex: bool
    cone: str  # "psd", "nonneg" or "free"

    @property
    def count(self) -> int:
        return int(np.prod(self.copies))

    @property
    def size(self) -> int:
        """Real coordinates of one copy."""
        if self.herm:
            n = self.shape[0]
            return n * n if self.complex else n * (n + 1) // 2
        return int(np.prod(self.shape)) * (2 if self.complex else 1)


def _blocks(space: Any, copies: Tuple[int, ...] = ()) -> list[_Block]:
    """The leaf blocks of ``space`` in flattening order."""
    if isinstance(space, TreeSpace):
        return [b for leaf in space.leaf_spaces for b in _blocks(leaf, copies)]
    if isinstance(space, StackedSpace):
        return _blocks(space.base, copies + (space.count,))
    is_complex = space.field == "complex"
    if isinstance(space, HermitianSpace):
        return [_Block(True, (space.n, space.n), copies, is_complex, "psd")]
    if isinstance(space, ElementwiseJordanSpace) and not is_complex:
        return [_Block(False, tuple(space.shape), copies, False, "nonneg")]
    if isinstance(space, DenseCoordinateSpace) and not isinstance(space, JordanAlgebraSpace):
        return [_Block(False, tuple(space.shape), copies, is_complex, "free")]
    raise NotImplementedError(f"The cvxpy backend cannot encode {space!r}.")


def _mul(a: np.ndarray, S: Any) -> np.ndarray:
    """``a @ S`` over the last axis of ``a`` for a sparse ``S``."""
    return np.asarray(a.reshape(-1, a.shape[-1]) @ S).reshape(a.shape[:-1] + (S.shape[1],))


def _herm_maps(n: int, is_complex: bool) -> Tuple[sps.csr_matrix, sps.csr_matrix]:
    """Coordinates from the row-major ``vec`` of ``Re X`` and of ``Im X``."""
    upper = [j * n + k for j in range(n) for k in range(j + 1, n)]
    s = np.sqrt(2.0)
    re = sps.csr_matrix(
        ([1.0] * n + [s] * len(upper), (range(n + len(upper)), [j * (n + 1) for j in range(n)] + upper)),
        shape=(n + len(upper), n * n),
    )
    k = len(upper) if is_complex else 0
    im = sps.csr_matrix(([s] * k, (range(k), upper[:k])), shape=(k, n * n))
    return re, im


def _size(space: Any) -> int:
    return sum(b.count * b.size for b in _blocks(space))


def _coords(space: Any, x: Any) -> np.ndarray:
    """Coordinates of a batch of elements (leading axis on every leaf): ``(k, size)``."""
    if isinstance(space, TreeSpace):
        return np.concatenate(
            [_coords(s, leaf) for s, leaf in zip(space.leaf_spaces, space.flatten_tree(x))], axis=1
        )
    (block,) = _blocks(space)
    a = np.asarray(x)
    a = a.reshape((a.shape[0], block.count, -1))  # (k, copies, entries)
    if block.herm:
        re, im = _herm_maps(block.shape[0], block.complex)
        parts = [_mul(np.real(a), re.T)] + ([_mul(np.imag(a), im.T)] if block.complex else [])
    else:
        parts = [np.real(a)] + ([np.imag(a)] if block.complex else [])
    return np.concatenate(parts, axis=-1).reshape(a.shape[0], -1)


def _from_coords(space: Any, T: np.ndarray) -> Any:
    """The batch of elements with coordinate rows ``T`` (shape ``(k, size)``)."""
    if isinstance(space, TreeSpace):
        cuts = np.cumsum([_size(s) for s in space.leaf_spaces])[:-1]
        parts = np.split(T, cuts, axis=1)
        return space.unflatten_tree(tuple(_from_coords(s, t) for s, t in zip(space.leaf_spaces, parts)))
    (block,) = _blocks(space)
    k = T.shape[0]
    t = T.reshape(k, block.count, block.size)
    if block.herm:
        n = block.shape[0]
        re, im = _herm_maps(n, block.complex)
        R = _mul(t[..., :re.shape[0]], re).reshape(k, block.count, n, n)
        X = (R + np.swapaxes(R, -1, -2)) / 2
        if im.shape[0]:
            Y = _mul(t[..., re.shape[0]:], im).reshape(k, block.count, n, n)
            X = X + 0.5j * (Y - np.swapaxes(Y, -1, -2))
    else:
        half = block.size // 2 if block.complex else block.size
        X = t[..., :half] + (1j * t[..., half:] if block.complex else 0)
    X = X.reshape((k,) + block.copies + block.shape)
    return space.ctx.asarray(X.astype(space.dtype, copy=False))


def _item(space: Any, x: Any, i: Any = 0) -> Any:
    """Element ``i`` of a batch; ``i=None`` adds a batch axis instead."""
    if isinstance(space, TreeSpace):
        return space.unflatten_tree(
            tuple(_item(s, leaf, i) for s, leaf in zip(space.leaf_spaces, space.flatten_tree(x)))
        )
    return np.asarray(x)[i]


def run_cvxpy_solver(
    sdp: SDPProblem,
    solver: str = "SCS",
    verbose: bool = False,
    return_problem: bool = False,
    *args,
    **kwargs,
) -> Tuple[Any, Any] | Tuple[Any, Any, cp.Problem]:
    r"""Solve an :class:`~sdplab.problem.SDPProblem` through CVXPY.

    Args:
        sdp: Problem data ``(C, A, b)``. Each leaf of the domain must be a
            Hermitian space (PSD cone) or a real elementwise Jordan space
            (nonnegative orthant), possibly stacked and arranged in trees;
            codomain leaves may also be any dense coordinate space. Inner
            products may be non-Euclidean on either side. ``A`` is used only
            through ``apply``/``vapply`` and ``C`` only through ``inner``.
        solver: CVXPY solver name.
        verbose: Whether CVXPY prints solver progress.
        return_problem: Also return the ``cvxpy.Problem``.
        *args: Extra positional arguments passed to ``Problem.solve``.
        **kwargs: Extra keyword arguments passed to ``Problem.solve``.

    Returns:
        ``(X, y)`` in the original problem context: the primal element of
        ``dom`` and the equality dual in ``cod``. With ``return_problem`` the
        ``cvxpy.Problem`` is appended.

    Raises:
        TypeError: If ``sdp`` is not an :class:`~sdplab.problem.SDPProblem`.
        NotImplementedError: If a space has no coordinate encoding here.
        ValueError: If the solver does not return an optimal solution.
    """
    if not isinstance(sdp, SDPProblem):
        raise TypeError(
            f"run_cvxpy_solver expects an SDPProblem, got {type(sdp).__name__}."
        )

    dtype = np.complex128 if sdp.ops.is_complex_dtype(sdp.dtype) else np.float64
    sdp_np = sdp.convert(Context(ops=NumpyOps(), dtype=dtype))
    dom, cod, A = sdp_np.dom, sdp_np.cod, sdp_np.A
    n, m = _size(dom), _size(cod)

    # 1) the problem in real coordinates, from the forward action only
    # ponytail: dense M of size m x n; go sparse/structured if this backend meets large problems
    M = np.empty((m, n))
    c = np.empty(n)
    for j0 in range(0, n, _CHUNK):
        count = min(_CHUNK, n - j0)
        E = _from_coords(dom, np.eye(count, n, j0))
        with warnings.catch_warnings():  # a looped vapply is still exact here
            warnings.filterwarnings("ignore", ".*vapply falls back", RuntimeWarning)
            AE = A.vapply(dom.stacked(count).element(E))
        M[:, j0:j0 + _CHUNK] = _coords(cod, AE.value).T
        for j in range(count):
            c[j0 + j] = float(sdp_np.C.inner(dom._wrap(_item(dom, E, j))))
    beta = _coords(cod, _item(cod, sdp_np.b.value, None))[0]

    # 2) one cvxpy variable per domain block copy, in its cone
    parts, cones = [], []
    for block in _blocks(dom):
        for _ in range(block.count):
            if block.herm and block.shape[0] == 1:
                parts.append(cp.Variable(1, nonneg=True))
            elif block.herm:
                k = block.shape[0]
                X = cp.Variable((k, k), hermitian=block.complex, symmetric=not block.complex)
                cones.append(X >> 0)
                re, im = _herm_maps(k, block.complex)
                parts.append(re @ cp.vec(cp.real(X) if block.complex else X, order="C"))
                if block.complex:
                    parts.append(im @ cp.vec(cp.imag(X), order="C"))
            else:
                X = cp.Variable(int(np.prod(block.shape)), nonneg=block.cone == "nonneg")
                parts.append(X)
    t = cp.hstack(parts)

    equality = M @ t == beta
    prob = cp.Problem(cp.Minimize(c @ t), [equality, *cones])
    prob.solve(solver=solver, verbose=verbose, *args, **kwargs)

    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(f"{solver} solver did not return a solution ({prob.status}).")

    # 3) primal from coordinates; dual as the Riesz representer of the multiplier
    lam = -np.asarray(equality.dual_value, dtype=float)
    if not cod.is_euclidean:
        F = [cod.element(_item(cod, _from_coords(cod, row[None]))) for row in np.eye(m)]
        G = np.array([[float(np.real(cod.inner(f, g))) for g in F] for f in F])
        lam = np.linalg.solve(G, lam)
    X_np = _item(dom, _from_coords(dom, np.asarray(t.value)[None]))
    y_np = _item(cod, _from_coords(cod, lam[None]))
    X_val = as_member(sdp.dom, X_np, sdp.ctx)
    y_val = as_member(sdp.cod, y_np, sdp.ctx)

    if return_problem:
        return X_val, y_val, prob
    return X_val, y_val
