"""Unit tests for the OpenMolcas <-> PySCF RDM convention layer (run with pytest)."""

import numpy as np
import pytest
from pyscf import ao2mo, fci

from omq import conventions as mc


def random_problem(norb, nelec, ms2, seed):
    rng = np.random.default_rng(seed)
    h1 = rng.normal(size=(norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    eri = ao2mo.restore(1, ao2mo.restore(8, rng.normal(size=(norb,) * 4), norb), norb)
    return mc.ActiveSpaceProblem(norb, nelec, ms2, [1] * norb, 0, h1, eri, ecore=rng.normal())


@pytest.mark.parametrize("norb,nelec,ms2,seed", [(4, 4, 0, 1), (5, 4, 2, 2), (6, 6, 0, 3), (6, 5, 1, 4), (7, 6, 4, 5)])
def test_pack_reproduces_energy_and_identities(norb, nelec, ms2, seed):
    prob = random_problem(norb, nelec, ms2, seed)
    e, civec = fci.direct_spin1.kernel(prob.h1, prob.eri, norb, prob.nelec_ab, ecore=prob.ecore)
    dm1, dm2 = fci.direct_spin1.make_rdm12(civec, norb, prob.nelec_ab)

    # identities of the spin-free RDMs in PySCF convention
    assert np.isclose(np.trace(dm1), nelec)
    assert np.allclose(dm1, dm1.T)
    assert np.allclose(np.einsum("pqrr->pq", dm2), (nelec - 1) * dm1)
    assert np.allclose(dm2, dm2.transpose(2, 3, 0, 1))  # Gamma_tuvx = Gamma_vxtu
    assert np.allclose(dm2, dm2.transpose(1, 0, 3, 2))  # real wavefunction: Gamma_tuvx = Gamma_utxv
    e_full = prob.ecore + np.einsum("pq,pq", prob.h1, dm1) + 0.5 * np.einsum("pqrs,pqrs", prob.eri, dm2)
    assert np.isclose(e_full, e)

    dmat, psmat, pamat = mc.pack_spinfree_rdms(dm1, dm2)
    assert dmat.size == mc.n_tri(norb) and psmat.size == mc.n_tri(mc.n_tri(norb))
    assert np.isclose(mc.energy_from_packed(prob, dmat, psmat), e, atol=1e-10)
    assert np.allclose(mc.unpack_dmat(dmat, norb), dm1)
    for t in range(1, norb + 1):  # PA vanishes whenever t == u or v == x
        for v in range(1, t + 1):
            assert pamat[mc.itri(mc.itri(t, t), mc.itri(v, v)) - 1] == 0.0


def test_rdm_file_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.normal(size=210)
    mc.write_rdm_file(tmp_path / "PSMAT.1", arr)
    assert np.allclose(mc.read_rdm_file(tmp_path / "PSMAT.1", 210), arr, rtol=1e-15, atol=0)


def test_itri_matches_openmolcas():
    # OpenMolcas iTri(i,j) = i(i-1)/2 + j for i >= j, symmetric in its arguments
    assert [mc.itri(1, 1), mc.itri(2, 1), mc.itri(2, 2), mc.itri(3, 1), mc.itri(1, 3)] == [1, 2, 3, 4, 4]


def test_fortran_numbers_with_three_digit_exponents(tmp_path):
    """Fortran E/ES output drops the exponent letter for |exponent| >= 100 (NECI wrote '-8.0162430574411623-107' in a
    determinant vector, and np.loadtxt failed)."""
    assert mc.fortran_float("-8.0162430574411623-107") == -8.0162430574411623e-107
    assert mc.fortran_float(" 1.0550747287717852+127") == 1.0550747287717852e127
    assert mc.fortran_float("1.5D-03") == 1.5e-3
    assert mc.fortran_float("-2.25E+00") == -2.25
    assert mc.fortran_float("42") == 42.0
    path = tmp_path / "vector"
    path.write_text("    1   -0.97\n    2   -8.0162430574411623-107\n    3    1.2E-02\n")
    np.testing.assert_array_equal(mc.loadtxt_fortran(path, ndmin=2),
                                  [[1, -0.97], [2, -8.0162430574411623e-107], [3, 1.2e-2]])
