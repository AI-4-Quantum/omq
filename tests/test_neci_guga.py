"""NECI GUGA subspace solver (CSF basis throughout) against PySCF FCI and internal consistency."""

import numpy as np
import pytest

from omq import conventions as mc
from omq.solvers import make_solver
from omq.solvers.neci_guga import NECIGUGASubspaceSolver, find_executable

GUGA_EXE = find_executable()
HAVE_GUGA = GUGA_EXE is not None and GUGA_EXE.exists()
from test_solvers import random_problem

pytestmark = pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")


def test_unpack_inverts_pack():
    prob = random_problem(norb=5, nelec=6, ms2=2, seed=11)
    r = make_solver("pyscf-fci").solve(prob)
    dm1, dm2 = mc.unpack_spinfree_rdms(*mc.pack_spinfree_rdms(r.dm1[0], r.dm2[0]), 5)
    assert np.allclose(dm1, r.dm1[0]) and np.allclose(dm2, r.dm2[0])


def test_fcidump_roundtrip(tmp_path):
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=3, orbsym=[1, 2, 1, 2], isym=0)
    mc.write_fcidump(tmp_path / "F", prob)
    back = mc.read_molcas_fcidump(tmp_path / "F")
    assert np.allclose(back.h1, prob.h1, atol=1e-15) and np.allclose(back.eri, prob.eri, atol=1e-15)
    assert back.ecore == pytest.approx(prob.ecore, abs=1e-15) and back.orbsym == prob.orbsym


@pytest.mark.parametrize("case", [
    dict(norb=5, nelec=4, ms2=0, seed=1),
    dict(norb=5, nelec=5, ms2=1, seed=2),
    dict(norb=6, nelec=6, ms2=2, seed=5, orbsym=[1, 2, 3, 1, 4, 2], isym=3),
])
def test_full_space_matches_pyscf(case):
    prob = random_problem(**case)
    ref = make_solver("pyscf-fci").solve(prob)
    res = make_solver("neci-guga").solve(prob)
    assert res.energies[0] == pytest.approx(ref.energies[0], abs=1e-9)
    assert res.metadata["e_eigenvalue"] == pytest.approx(ref.energies[0], abs=1e-9)
    assert np.allclose(res.dm1[0], ref.dm1[0], atol=1e-7)
    assert np.allclose(res.dm2[0], ref.dm2[0], atol=1e-7)


def test_truncated_space_rdms_are_exact_for_the_subspace_state():
    prob = random_problem(norb=6, nelec=6, ms2=0, seed=9)
    rng = np.random.default_rng(0)
    full = [c for c in np.ndindex(*(3,) * 6) if sum(c) == 6]
    confs = np.array([full[i] for i in rng.choice(len(full), size=40, replace=False)])
    res = make_solver("neci-guga", configurations=confs).solve(prob)
    full_res = make_solver("neci-guga").solve(prob)
    n = 6
    assert res.energies[0] == pytest.approx(res.metadata["e_eigenvalue"], abs=1e-10)  # RDMs belong to the eigenvector
    assert np.trace(res.dm1[0]) == pytest.approx(6.0, abs=1e-10)
    assert np.allclose(np.einsum("pqrr->pq", res.dm2[0]), 5 * res.dm1[0], atol=1e-10)
    assert res.energies[0] > full_res.energies[0]  # variational
    assert res.metadata["n_configurations"] == 40 and res.metadata["n_csfs"] < full_res.metadata["n_csfs"]


def _full_hamiltonian(prob):
    from pyscf import fci
    from pyscf.fci import cistring

    n, (na, nb) = prob.norb, prob.nelec_ab
    sa = np.asarray(cistring.make_strings(range(n), na))
    sb = np.asarray(cistring.make_strings(range(n), nb))
    h2e = fci.direct_spin1.absorb_h1e(prob.h1, prob.eri, n, (na, nb), 0.5)
    dim = len(sa) * len(sb)
    ham = np.zeros((dim, dim))
    for k in range(dim):
        e = np.zeros(dim)
        e[k] = 1
        ham[:, k] = fci.direct_spin1.contract_2e(h2e, e.reshape(len(sa), len(sb)), n, (na, nb)).ravel()
    return sa, sb, ham + prob.ecore * np.eye(dim)


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_determinant_mode_matches_dense_and_rdms_use_pyscf_phase():
    from pyscf import fci

    from omq.solvers.base import energy_from_rdms
    from omq.solvers.neci_guga import determinant_rdms

    prob = random_problem(norb=6, nelec=6, ms2=0, seed=7)
    sa, sb, ham = _full_hamiltonian(prob)
    g = NECIGUGASubspaceSolver(irrep_filter=False)
    rng = np.random.default_rng(3)
    pick = rng.choice(len(ham), size=60, replace=False)
    ia, ib = np.divmod(pick, len(sb))
    e, (a, b, c) = g.solve_determinants(prob, sa[ia], sb[ib])
    assert np.isclose(e, np.linalg.eigvalsh(ham[np.ix_(pick, pick)])[0], atol=1e-10)
    d1, d2 = determinant_rdms(prob, a, b, c)
    assert np.isclose(energy_from_rdms(prob, d1, d2), e, atol=1e-10)
    e_full, (a, b, c) = g.solve_determinants(prob, np.repeat(sa, len(sb)), np.tile(sb, len(sa)))
    w, v = np.linalg.eigh(ham)
    assert np.isclose(e_full, w[0], atol=1e-10)
    r1, r2 = fci.direct_spin1.make_rdm12(v[:, 0].reshape(len(sa), len(sb)), 6, (3, 3))
    d1, d2 = determinant_rdms(prob, a, b, c)
    assert np.abs(d1 - r1).max() < 1e-9 and np.abs(d2 - r2).max() < 1e-9


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
@pytest.mark.parametrize("ms2", [0, 2])
def test_determinant_space_rdms_occupations_and_spin_square(ms2):
    from omq.solvers.base import energy_from_rdms, spin_square_from_rdms
    from omq.solvers.neci_guga import determinant_rdms, determinant_spin_square

    prob = random_problem(norb=6, nelec=6, ms2=ms2, seed=11)
    sa, sb, ham = _full_hamiltonian(prob)
    g = NECIGUGASubspaceSolver(irrep_filter=False)
    pick = np.random.default_rng(5).choice(len(ham), size=50, replace=False)
    ia, ib = np.divmod(pick, len(sb))
    r = g.solve_determinant_space(prob, sa[ia], sb[ib], nroots=2)
    assert np.allclose(r.energies, np.linalg.eigvalsh(ham[np.ix_(pick, pick)])[:2], atol=1e-9)
    assert r.metadata["n_determinants"] == 50
    assert np.isclose(energy_from_rdms(prob, r.dm1[1], r.dm2[1]), r.energies[1])
    _, (a, b, c) = g.solve_determinants(prob, sa[ia], sb[ib])
    d1, d2 = determinant_rdms(prob, a, b, c)  # PySCF's RDM code on the same vector
    assert np.abs(r.dm1[0] - d1).max() < 1e-9 and np.abs(r.dm2[0] - d2).max() < 1e-9
    bits = np.arange(prob.norb)
    assert np.allclose(r.metadata["occupancies_alpha"][0], c**2 @ ((a[:, None] >> bits) & 1), atol=1e-10)
    assert np.allclose(r.metadata["occupancies_beta"][0], c**2 @ ((b[:, None] >> bits) & 1), atol=1e-10)
    s2 = determinant_spin_square(prob, a, b, c)  # PySCF's spin_square; the subspace is not spin-complete
    assert s2 > ms2 / 2 * (ms2 / 2 + 1) + 1e-3
    assert np.isclose(r.metadata["spin_squares"][0], s2, atol=1e-9)
    assert np.isclose(spin_square_from_rdms(d2, prob.nelec), s2, atol=1e-9)


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_configuration_weights_equal_determinant_weights():
    from omq.solvers.pyscf_fci import spin_fci
    from pyscf.fci import cistring

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    g = NECIGUGASubspaceSolver(configurations="full", rdms=False, configuration_weights=True)
    g.solve(prob)
    confs, w = g.last_configuration_weights
    assert np.isclose(w.sum(), 1.0)
    _, _, vecs = spin_fci(prob)
    c = np.asarray(vecs[0])
    strs = np.asarray(cistring.make_strings(range(5), 2))
    occ = (strs[:, None] >> np.arange(5)) & 1
    ref = {}
    for i in range(len(strs)):
        for j in range(len(strs)):
            key = tuple(occ[i] + occ[j])
            ref[key] = ref.get(key, 0.0) + c[i, j] ** 2
    for conf, wc in zip(confs, w):
        assert np.isclose(wc, ref[tuple(conf)], atol=1e-8)
