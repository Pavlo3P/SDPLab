"""Regression controls for observable and example construction."""

import numpy as np
import pytest
from spacecore import Context, NumpyOps

from sdplab.examples import generate_max_cut, generate_qubit_tomography, generate_random_qot
from sdplab.regularization import EntropyReg
from sdplab.special.pauli import PauliString, PauliSum


def test_qot_probabilities_are_a_vector():
    w = np.array([0.7, 0.3, 0., 0.])
    for invalid in (w[None, :], w[:, None], w + 0.1j):
        with pytest.raises(ValueError):
            generate_random_qot(2, 2, invalid)
    p, state = generate_random_qot(2, 2, w)
    np.testing.assert_allclose(np.linalg.eigvalsh(state.value), np.sort(w), atol=1e-12)
    np.testing.assert_allclose(p.A.apply(state).value, p.b.value)


def test_tomography_respects_both_hermitian_tolerances():
    M = np.array([[[0., -1j], [1.000009j, 0.]]])
    with pytest.raises(ValueError, match="Hermitian"):
        generate_qubit_tomography(M, [1.], rtol=0, atol=0)
    for tol in (dict(atol=1e-5), dict(rtol=1e-5)):
        p = generate_qubit_tomography(M, [1.], **tol)
        assert p.dom.is_hermitian(M[0])


def test_pauli_hermitian_flag_and_zero_expansion():
    A = np.array([[0., 1.], [0., 0.]])
    with pytest.raises(ValueError, match="Hermitian"):
        PauliSum.from_matrix(A)
    np.testing.assert_allclose(PauliSum.from_matrix(A, check_hermitian=False).materialize(), A)
    with pytest.raises(ValueError, match="Hermitian"):
        PauliSum.from_matrix(0.1 * A, tol=0.5)
    PauliSum.from_matrix(np.eye(2) + 1e-14 * A, tol=0.)
    for bad_tol in (-1., np.nan, np.inf):
        with pytest.raises(ValueError, match="tol"):
            PauliSum.from_matrix(np.eye(2), tol=bad_tol)
    for scale in (0., 1e-15):
        zero = PauliSum.from_matrix(scale * np.eye(4), tol=1e-12)
        assert zero.n_qubits == 2
        np.testing.assert_array_equal(zero.materialize(), np.zeros((4, 4)))


def test_distinct_objects_do_not_compare_equal():
    a, b = generate_max_cut(3, seed=0), generate_max_cut(4, seed=0)
    assert a != b and EntropyReg(a.dom) != EntropyReg(b.dom)
    assert PauliString("X") != PauliString("Z")
    assert PauliString("X") != PauliString("X", phase=-1)
    assert PauliSum(["X"]) != PauliSum(["Z"])


def test_pauli_jit_uses_dynamic_coefficients_and_static_labels():
    jax = pytest.importorskip("jax")
    from spacecore import JaxOps

    dst = Context(JaxOps(), dtype="complex64")
    src = Context(NumpyOps(), dtype="complex128")
    x = dst.asarray([1, 0])
    a = PauliSum(["X", "Y"], [1., 2.], ctx=src).convert(dst)
    b = PauliSum(["X", "Y"], [3., 4.], ctx=dst)
    c = PauliSum(["X", "Z"], [3., 4.], ctx=dst)
    assert a.ctx == dst and all(t.ctx == dst for t in a.terms)
    assert isinstance(a.coeffs, jax.Array) and a.coeffs.dtype == x.dtype
    assert isinstance(a.materialize(), jax.Array)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    assert jax.tree.structure(b) != jax.tree.structure(c)
    apply = jax.jit(lambda op, v: op.matvec(v))
    np.testing.assert_allclose(apply(a, x), [0, 1 + 2j])
    np.testing.assert_allclose(apply(b, x), [0, 3 + 4j])
    np.testing.assert_allclose(apply(c, x), [4, 3])
    np.testing.assert_allclose(apply(jax.tree.map(lambda u, v: u + v, a, b), x), [0, 4 + 6j])
