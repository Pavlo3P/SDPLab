Release notes
=============

Version 0.0.4
-------------

SDPLab 0.0.4 requires SpaceCore 0.6.1 or later, below 0.7, and
spacecore-optimize 0.0.3 or later.

SpaceCore migration
~~~~~~~~~~~~~~~~~~~

* Pass ``Element`` objects to problem methods and read solver outputs through
  ``.value``. Problem construction still accepts array data.
* QOT and tomography use SpaceCore's dtype-dependent Hermitian tolerances.
  Pass zero for both tolerances to require exact symmetry.
* A subclass of a dual functional overrides ``_value_core``, ``_grad_core``
  and ``_value_and_grad_core``.

Changed
~~~~~~~

* ``BoundDualFunctional.primal_from_dual`` follows the form the dual was bound
  with. The old default returned a unit-trace primal after a default ``bind``.
  An explicit ``normalized=`` still selects either form.

Fixed
~~~~~

* Matrix-free CVXPY export and dual recovery account for the codomain metric.
* A sparse constraint or cost held as JAX BCOO or Torch COO reaches CVXPY, and
  the solve returns its results on the input backend.
* A fixed-trace QOT dual keeps its mass when the spectrum is shifted.
* A ``BoundDualFunctional`` rebuilt from its pytree keeps its codomain, so
  ``jax.jit`` of a negated bound QOT loss works.
* A QOT dual compiled with ``torch.compile`` can be reused after the number of
  sites changes.
* The CVXPY solver handles nested spaces on both sides, complex scalar PSD
  blocks, and tree-valued leaves in the cost and the right-hand side.

Documentation site
------------------

* Added a Sphinx documentation site with tutorial, design, API, and release
  note layers.
* Added rendered mathematical explanations for core SDP objects,
  regularization, CVXPY/Optax solver entry points, tomography, Pauli helpers,
  and quantum optimal transport.
* Adopted QOT notation where :math:`\Gamma` is the coupling,
  :math:`\gamma_k` is the :math:`k`-th one-body marginal, and
  :math:`\operatorname{Tr}^k` is the partial trace that keeps subsystem
  :math:`k`.
