"""VQE and VarQITE solvers against FCI on small molecular active spaces (PySCF integrals, C1)."""

import numpy as np
import pytest
from pyscf import ao2mo, gto, mcscf, scf

from omq.conventions import ActiveSpaceProblem
from omq.solvers import energy_from_rdms, make_solver


def molecular_problem(atom, basis, ncas, nelecas):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, ncas, nelecas)
    h1, ecore = mc.get_h1eff()
    eri = ao2mo.restore(1, mc.get_h2eff(), ncas)
    return ActiveSpaceProblem(ncas, nelecas, 0, [1] * ncas, 0, h1, eri, float(ecore))


@pytest.fixture(scope="module")
def h2():
    return molecular_problem("H 0 0 0; H 0 0 0.74", "sto-3g", 2, 2)


@pytest.fixture(scope="module")
def h4():
    return molecular_problem("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", "sto-3g", 4, 4)


def check_rdms(prob, res):
    """RDM energy = state energy; trace(D) = N; Gamma_ppqq summed = N(N-1)."""
    dm1, dm2 = res.dm1[0], res.dm2[0]
    assert abs(energy_from_rdms(prob, dm1, dm2) - res.metadata["e_state"]) < 1e-10
    assert abs(np.trace(dm1) - prob.nelec) < 1e-10
    assert abs(np.einsum("ppqq", dm2) - prob.nelec * (prob.nelec - 1)) < 1e-9


@pytest.mark.parametrize("solver,kw", [("vqe", dict(ansatz="uccsd")), ("vqe", dict(ansatz="lucj", n_reps=1)),
                                       ("varqite", dict(ansatz="uccsd")), ("varqite", dict(ansatz="lucj", n_reps=1))])
def test_h2_exact(h2, solver, kw):
    ref = make_solver("pyscf-fci").solve(h2)
    res = make_solver(solver, **kw).solve(h2)
    assert abs(res.energies[0] - ref.energies[0]) < 1e-9
    assert np.allclose(res.dm1[0], ref.dm1[0], atol=1e-4)
    check_rdms(h2, res)


def test_h4_vqe_lucj_reaches_fci(h4):
    ref = make_solver("pyscf-fci").solve(h4)
    res = make_solver("vqe", ansatz="lucj", n_reps=2).solve(h4)
    assert abs(res.energies[0] - ref.energies[0]) < 1e-6
    assert res.metadata["spin_square"] < 1e-6
    check_rdms(h4, res)


def test_h4_uccsd_vqe_and_varqite_agree(h4):
    """UCCSD is not exact for stretched H4 (1.4 mEh); VQE minimum and VarQITE end point coincide."""
    ref = make_solver("pyscf-fci").solve(h4)
    vqe = make_solver("vqe", ansatz="uccsd").solve(h4)
    ite = make_solver("varqite", ansatz="uccsd").solve(h4)
    assert 0 < vqe.energies[0] - ref.energies[0] < 2e-3
    assert abs(ite.energies[0] - vqe.energies[0]) < 1e-7
    assert ite.metadata["converged"]
    check_rdms(h4, ite)


def test_warm_start(h4):
    s = make_solver("vqe", ansatz="uccsd")
    first = s.solve(h4)
    second = s.solve(h4)
    assert second.metadata["start"] == "previous parameters"
    assert abs(second.energies[0] - first.energies[0]) < 1e-9


def test_estimator_path_matches_exact(h2):
    from qiskit.primitives import StatevectorEstimator

    ref = make_solver("pyscf-fci").solve(h2)
    res = make_solver("vqe", ansatz="lucj", n_reps=1, estimator=StatevectorEstimator()).solve(h2)
    assert res.metadata["estimator"] == "StatevectorEstimator"
    assert abs(res.energies[0] - ref.energies[0]) < 1e-7
    assert np.allclose(res.dm2[0], ref.dm2[0], atol=1e-4)


def test_unsupported_cases_raise(h2):
    with pytest.raises(NotImplementedError):
        make_solver("vqe", ansatz="uccsd").solve(h2, nroots=2)
    triplet = ActiveSpaceProblem(h2.norb, h2.nelec, 2, h2.orbsym, 0, h2.h1, h2.eri, h2.ecore)
    with pytest.raises(NotImplementedError):
        make_solver("varqite", ansatz="uccsd").solve(triplet)


def test_align_orbitals_undoes_signs_and_degenerate_rotations():
    from omq.solvers.variational import align_orbitals

    rng = np.random.default_rng(3)
    c_prev = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    energies = np.array([-2.0, -1.0, -1.0, 0.5, 0.5, 1.0])  # degenerate pairs (1, 2) occupied and (3, 4) virtual
    theta = 0.7
    rot = np.eye(6)
    rot[1:3, 1:3] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    rot[3:5, 3:5] = [[0, 1], [1, 0]]  # swap within the virtual pair
    c = c_prev @ rot @ np.diag([-1, 1, -1, 1, -1, -1])  # plus sign flips
    aligned = align_orbitals(c, c_prev, energies, nocc=3)
    assert np.allclose(aligned, c_prev, atol=1e-12)
    # never mixes occupied and virtual orbitals, even if degenerate across the Fermi level
    e_cross = np.array([-2.0, -1.0, 0.0, 0.0, 0.5, 1.0])
    out = align_orbitals(c_prev @ np.diag([1, 1, 1, -1, 1, 1]), c_prev, e_cross, nocc=3)
    assert np.allclose(out, c_prev, atol=1e-12)
