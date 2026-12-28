Release notes
=============

Unreleased
----------

SpaceCore migration
~~~~~~~~~~~~~~~~~~~

* SDPLab requires SpaceCore 0.6.1 and spacecore-optimize 0.0.3 or later.
  Pass ``Element`` objects to problem methods and read solver outputs through
  ``.value``. Problem construction still accepts array data.
* QOT and tomography use SpaceCore's dtype-dependent Hermitian tolerances.
  Pass zero for both tolerances to require exact symmetry.
* Matrix-free CVXPY export and dual recovery account for the codomain metric.

Documentation
~~~~~~~~~~~~~

* Added a Sphinx documentation site with tutorial, design, API, and release
  note layers.
* Added rendered mathematical explanations for core SDP objects,
  regularization, CVXPY/Optax solver entry points, tomography, Pauli helpers,
  and quantum optimal transport.
* Adopted QOT notation where :math:`\Gamma` is the coupling,
  :math:`\gamma_k` is the :math:`k`-th one-body marginal, and
  :math:`\operatorname{Tr}^k` is the partial trace that keeps subsystem
  :math:`k`.
