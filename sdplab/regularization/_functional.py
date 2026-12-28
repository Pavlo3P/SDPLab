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

from __future__ import annotations

from typing import Any, Self, Tuple

from spacecore import Context, Functional

from ._base import Regularizer
from ..problem import SDPProblem


class RegularizedSDPDualFunctional(Functional):
    r"""Smooth regularized dual objective of a conic problem as a :class:`Functional`.

    For a base problem with cost :math:`C \in \operatorname{dom}(\mathcal{A})`,
    operator :math:`\mathcal{A}`, and RHS :math:`b`, coupled to a spectral
    penalty with Legendre transform :math:`\psi`, this evaluates

    .. math::

        D_\varepsilon(y) =
        \langle b, y\rangle
        - \varepsilon \operatorname{Tr}\!\left[
            \psi\!\left(\tfrac{\mathcal{A}^\dagger y - C}{\varepsilon}\right)
          \right],
        \qquad y \in \operatorname{cod}(\mathcal{A}).

    Iterates and gradients are :class:`~spacecore.Element` objects of the
    constraint codomain. This always reports the
    *maximization* objective; sign handling for minimizing optimizers lives on
    the bound view. :math:`\varepsilon` is supplied per call so a continuation
    schedule can vary it without rebuilding the functional; :meth:`bind` fixes
    it and yields a standard single-argument functional.
    """

    def __init__(
        self,
        problem: SDPProblem,
        regularizer: Regularizer,
        ctx: Context | str | None = None,
    ):
        super(RegularizedSDPDualFunctional, self).__init__(problem.cod, ctx)
        self.problem = problem.convert(self.ctx)
        self.regularizer = regularizer.convert(self.ctx)
        # Shared cores exchange payloads directly, so their spaces must agree.
        if self.regularizer.space != self.problem.dom:
            raise ValueError("The regularizer must act on the primal domain.")

    def slack(self, y: Any) -> Any:
        r"""Return the dual slack :math:`\mathcal{A}^\dagger y - C` in ``dom``."""
        return self.problem.dual_slack(y)

    def _value_core(
        self, y: Any, eps_val: float, normalized: bool = False, *args: Any, **kwargs: Any
    ) -> Any:
        r"""Return :math:`D_\varepsilon(y)` for strength ``eps_val``.

        ``normalized`` selects the fixed-trace conjugate, so it changes the
        objective itself and not only the recovered primal -- it must match the
        flag used for :meth:`grad`/:meth:`value_and_grad`, which is what
        :meth:`bind` guarantees. The trailing ``*args``/``**kwargs`` keep this
        compatible with :class:`~spacecore.Functional` (``__call__``).
        """
        dual_val = self.problem._dual_objective_core(y)
        shift, value, _ = self.regularizer._legendre_parts(
            self.problem._dual_slack_core(y), eps_val, normalized, gradient=False
        )
        # Cancel the common shift before subtracting the small regularization term.
        return (dual_val - shift) - value

    def _value_and_grad_core(
        self, y: Any, eps_val: float, normalized: bool = False, *args: Any, **kwargs: Any
    ) -> Tuple[Any, Any]:
        r"""Return :math:`(D_\varepsilon(y), \nabla_y D_\varepsilon(y))`.

        The gradient is
        :math:`b - \mathcal{A}\,\psi'\!\big((\mathcal{A}^\dagger y - C)/\varepsilon\big)`:
        the Legendre gradient lives in :math:`\operatorname{dom}(\mathcal{A})`
        and is pushed through :math:`\mathcal{A}` before combining with ``b``.
        """
        cod = self.problem.cod
        dual_val = self.problem._dual_objective_core(y)
        shift, reg_val, reg_grad = self.regularizer._legendre_parts(
            self.problem._dual_slack_core(y), eps_val, normalized, gradient=True
        )
        val = (dual_val - shift) - reg_val
        grad = cod._axpy_core(-1.0, self.problem.A._apply_core(reg_grad), self.problem.b.payload)
        return val, grad

    def _grad_core(
        self, y: Any, eps_val: float, normalized: bool = False, *args: Any, **kwargs: Any
    ) -> Any:
        r"""Return :math:`\nabla_y D_\varepsilon(y)` alone."""
        return self._value_and_grad_core(y, eps_val, normalized, *args, **kwargs)[1]

    def primal_from_dual(self, y: Any, eps_val: float, normalized: bool = True) -> Any:
        r"""Recover the primal element from a dual iterate.

        With :math:`\mathcal{A}^\dagger y - C = V \operatorname{diag}(s) V^\dagger`
        the eigenvalues are :math:`\lambda_i = \psi'(s_i / \varepsilon)` (or, when
        ``normalized``, their unit-trace normalization), giving
        :math:`X = V \operatorname{diag}(\lambda) V^\dagger` as a plain ``dom``
        element -- the first-order map used to read a primal certificate off a
        dual optimum.
        """
        return self.regularizer.phi_star_prime_matrix(
            self.slack(y), eps_val, normalized
        )

    def bind(
        self,
        eps_val: float,
        *,
        normalized: bool = False,
    ) -> BoundDualFunctional:
        """Return a single-argument functional with ``eps_val`` baked in.

        The result satisfies the plain :class:`~spacecore.Functional` contract
        and can be handed to :func:`spacecore_optimize.minimize_scipy` /
        :func:`spacecore_optimize.minimize_optax`. To hand this maximization objective to
        a minimizer, negate through the functional algebra: ``-problem.bind(eps)``.
        """
        return BoundDualFunctional(self, eps_val, normalized=normalized)

    def _convert(self, new_ctx: Context) -> "RegularizedSDPDualFunctional":
        """Return this functional represented in ``new_ctx``."""
        return RegularizedSDPDualFunctional(
            self.problem, self.regularizer, ctx=new_ctx
        )

    def tree_flatten(self) -> tuple[tuple[Any, ...], Any]:
        """Children are the array-bearing problem and regularizer; ctx is static."""
        return (self.problem, self.regularizer), (self.ctx, )

    @classmethod
    def tree_unflatten(cls, aux: Any, children: Any) -> Self:
        """Rebuild the functional from JAX PyTree data."""
        problem, regularizer = children
        (ctx, ) = aux
        # Rebuild the scalar codomain too. A negated loss reads it during JAX unflatten.
        return cls(problem, regularizer, ctx=ctx)


class BoundDualFunctional(Functional):
    r"""A :class:`RegularizedSDPDualFunctional` with ε fixed.

    Satisfies the single-argument :class:`~spacecore.Functional` contract
    expected by the ``spacecore_optimize`` adapters, reporting the same
    maximization objective as its base (use ``-bound`` for a minimization
    view). ``eps_val`` is a pytree leaf, so continuation schedules can rebuild
    bound functionals per ε without retriggering ``jax.jit`` compilation.
    """

    def __init__(
        self,
        base: RegularizedSDPDualFunctional,
        eps_val: float,
        *,
        normalized: bool = False,
    ):
        super(BoundDualFunctional, self).__init__(base.domain, base.ctx)
        self.base = base
        self.eps_val = eps_val
        self.normalized = normalized

    def _value_core(self, y: Any, *args: Any, **kwargs: Any) -> Any:
        return self.base._value_core(y, self.eps_val, self.normalized)

    def _grad_core(self, y: Any, *args: Any, **kwargs: Any) -> Any:
        return self.base._grad_core(y, self.eps_val, self.normalized)

    def _value_and_grad_core(self, y: Any, *args: Any, **kwargs: Any) -> Tuple[Any, Any]:
        return self.base._value_and_grad_core(y, self.eps_val, self.normalized)

    def primal_from_dual(self, y: Any, normalized: bool | None = None) -> Any:
        """Recover the bound problem's primal unless the caller selects the other form."""
        if normalized is None:
            normalized = self.normalized
        return self.base.primal_from_dual(y, self.eps_val, normalized)

    def _convert(self, new_ctx: Context) -> "BoundDualFunctional":
        return BoundDualFunctional(
            self.base.convert(new_ctx), self.eps_val, normalized=self.normalized
        )

    def tree_flatten(self) -> tuple[tuple[Any, ...], Any]:
        """Children are the base functional and ε; the normalization flag is static."""
        return (self.base, self.eps_val), (self.normalized,)

    @classmethod
    def tree_unflatten(cls, aux: Any, children: Any) -> Self:
        base, eps_val = children
        (normalized,) = aux
        return cls(base, eps_val, normalized=normalized)
