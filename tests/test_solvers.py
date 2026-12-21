"""Qiskit statevector solver (JW mapping + Estimator-measured RDMs) must reproduce PySCF FCI."""

import numpy as np
import pytest
from pyscf import ao2mo

from omq.conventions import ActiveSpaceProblem
from omq.solvers import make_solver


def random_problem(norb, nelec, ms2, seed, orbsym=None, isym=0):
    rng = np.random.default_rng(seed)
    h1 = rng.normal(size=(norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    eri = ao2mo.restore(1, ao2mo.restore(8, rng.normal(size=(norb,) * 4), norb), norb)
    if orbsym is None:
        orbsym = [1] * norb
    g = np.asarray(orbsym) - 1  # impose point-group selection rules (XOR group)
    h1 *= (g[:, None] ^ g[None, :]) == 0
    eri *= (g[:, None, None, None] ^ g[None, :, None, None] ^ g[None, None, :, None] ^ g[None, None, None, :]) == 0
    return ActiveSpaceProblem(norb, nelec, ms2, list(orbsym), isym, h1, eri, ecore=float(rng.normal()))


CASES = [
    dict(norb=4, nelec=4, ms2=0, seed=1),
    dict(norb=4, nelec=3, ms2=1, seed=2),
    dict(norb=5, nelec=4, ms2=2, seed=3),
    dict(norb=5, nelec=6, ms2=0, seed=4, orbsym=[1, 2, 1, 3, 4], isym=1),
    dict(norb=6, nelec=6, ms2=2, seed=5, orbsym=[1, 2, 3, 1, 4, 2], isym=3),
]


@pytest.mark.parametrize("case", CASES)
def test_qiskit_statevector_matches_pyscf(case):
    prob = random_problem(**case)
    ref = make_solver("pyscf-fci").solve(prob)
    qsv = make_solver("qiskit-statevector").solve(prob)
    assert np.allclose(qsv.energies, ref.energies, atol=1e-9)
    assert np.allclose(qsv.metadata["e_hamiltonian_expectation"], ref.energies, atol=1e-9)
    assert np.allclose(qsv.dm1[0], ref.dm1[0], atol=1e-8)
    assert np.allclose(qsv.dm2[0], ref.dm2[0], atol=1e-8)


def test_two_roots():
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=7)
    ref = make_solver("pyscf-fci").solve(prob, nroots=2)
    qsv = make_solver("qiskit-statevector").solve(prob, nroots=2)
    assert np.allclose(qsv.energies, ref.energies, atol=1e-9)
    for k in range(2):
        assert np.allclose(qsv.dm2[k], ref.dm2[k], atol=1e-8)


def test_pyscf_fci_warm_start_gives_the_same_result():
    """A warm-started solve (previous CI vector as Davidson start) equals a cold one, also after a small orbital
    rotation as between CASSCF iterations."""
    import dataclasses

    from scipy.linalg import expm

    prob = random_problem(6, 6, 0, seed=7)
    rng = np.random.default_rng(8)
    k = rng.normal(scale=0.05, size=(6, 6))
    u = expm(k - k.T)
    rotated = dataclasses.replace(prob, h1=u.T @ prob.h1 @ u,
                                  eri=np.einsum("pqrs,pi,qj,rk,sl->ijkl", prob.eri, u, u, u, u, optimize=True))
    warm = make_solver("pyscf-fci", warm_start=True)
    first = warm.solve(prob)
    assert not first.metadata["warm_start"]
    second = warm.solve(rotated)
    assert second.metadata["warm_start"]
    cold = make_solver("pyscf-fci").solve(rotated)
    assert abs(second.energies[0] - cold.energies[0]) < 1e-9
    assert np.allclose(second.dm1[0], cold.dm1[0], atol=1e-7)
    assert np.allclose(second.dm2[0], cold.dm2[0], atol=1e-7)
