Quantum optimal transport
=========================

SDPLab includes helpers for dense quantum optimal transport (QOT) problems.
For local dimension :math:`d` and :math:`N` subsystems, the coupling is a
positive semidefinite matrix

.. math::

   \Gamma \in \operatorname{Herm}(d^N),
   \qquad
   \Gamma \succeq 0.

The one-body marginals are denoted by :math:`\gamma_k`. SDPLab uses
:math:`\operatorname{Tr}^k` for the partial trace that keeps subsystem
:math:`k` and traces out all other subsystems:

.. math::

   \gamma_k = \operatorname{Tr}^k[\Gamma].

QOT SDP
-------

The dense QOT problem has the form

.. math::

   \min_\Gamma \quad \langle C, \Gamma\rangle
   \quad \text{s.t.} \quad
   \operatorname{Tr}^k[\Gamma] = \gamma_k,\quad
   k = 0,\ldots,N-1,\quad
   \Gamma \succeq 0.

The constraint operator is

.. math::

   \mathcal{A}\Gamma
   =
   (\operatorname{Tr}^0[\Gamma], \ldots,
   \operatorname{Tr}^{N-1}[\Gamma]).

Its adjoint maps block variables :math:`U = (U_0,\ldots,U_{N-1})` back to the
global space. This adjoint is a Kronecker sum, denoted by :math:`\oplus`:

.. math::

   \mathcal{A}^\dagger U
   =
   U_0 \oplus \cdots \oplus U_{N-1}
   =
   \sum_k I \otimes \cdots \otimes U_k \otimes \cdots \otimes I.

Building an instance
--------------------

:func:`~sdplab.examples.generate_random_qot` derives the marginals from a
reference coupling, so the returned ``state`` is feasible by construction:

.. code-block:: python

   import numpy as np
   from sdplab.examples import generate_random_qot
   from sdplab.solvers import run_cvxpy_solver

   qot, state = generate_random_qot(d=2, N=2, proportions=(0.6, 0.4), seed=0)

   qot.cod.norm(qot.feasibility_gap(state))

   X, y = run_cvxpy_solver(qot, solver="CLARABEL")

``state`` belongs to ``qot.dom``. To construct your own instance, compute
marginals by applying the operator to a domain element.

.. code-block:: python

   from spacecore import Context, NumpyOps
   from sdplab.problem import SDPProblem
   from sdplab.special.qot import QOTConstraintOp

   ctx = Context(NumpyOps(), dtype=np.complex128)
   op = QOTConstraintOp(d=2, N=2, ctx=ctx)
   rho = op.dom.element(ctx.asarray(np.eye(4) / 4))
   gamma = op.apply(rho)
   H = ctx.asarray(np.diag([0., 1., 1., 0.]))
   sdp = SDPProblem(H, op, gamma)

A dedicated dual solver, :func:`~sdplab.special.qot.solve_qot_dual`, models the
dual directly in CVXPY instead of going through the per-constraint encoding.

What makes QOT the structured case
----------------------------------

The dual belongs to a stack of Hermitian spaces. Its ``value`` has shape
``(N, d, d)``. This affects the choice of solver and the comparison of solutions.

* The scipy route rejects it. :func:`spacecore_optimize.minimize_scipy` needs a real
  codomain, and this one is complex, so
  :func:`~sdplab.solvers.run_regularized_solver` raises rather than failing
  inside SciPy. Either use the optax route on a JAX backend, or wrap the bound
  functional with :func:`spacecore_optimize.realify`, which
  returns it unchanged on a real domain and otherwise presents it over stacked
  real coordinates:

  .. code-block:: python

     from spacecore_optimize import minimize_scipy, realify
     from sdplab import EntropyReg, RegularizedSDPDualFunctional

     dual = RegularizedSDPDualFunctional(qot, EntropyReg(qot.dom))
     F = realify(-dual.bind(0.1, normalized=True))
     result = minimize_scipy(F, F.domain.zeros())

* The adjoint has a gauge direction. Shifting :math:`U_0` by :math:`cI` and
  :math:`U_1` by :math:`-cI` leaves :math:`\mathcal{A}^\dagger U` unchanged, so
  the dual optimum is not unique -- compare recovered primals, not duals.
