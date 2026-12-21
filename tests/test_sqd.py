"""Spin-adapted SQD building blocks."""

import numpy as np
import pytest

from omq.solvers import make_solver
from omq.solvers.neci_guga import find_executable

GUGA_EXE = find_executable()
HAVE_GUGA = GUGA_EXE is not None and GUGA_EXE.exists()
from omq.sqd import ExactStateSampler, LUCJSampler, SQDCSFSolver, configurations_from_strings
from test_solvers import random_problem


def test_configurations_from_strings():
    confs, counts = configurations_from_strings([0b011, 0b101, 0b011], [0b001, 0b001, 0b010], 3)
    assert confs.tolist() == [[1, 2, 0], [2, 0, 1], [2, 1, 0]] or sorted(confs.tolist()) == sorted([[2, 1, 0], [2, 0, 1], [1, 2, 0]])
    assert counts.sum() == 3


def test_lucj_state_is_expressed_in_problem_orbitals():
    import ffsim
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=2)
    prob.h1[:] = prob.h1 - 3 * np.eye(4) * np.arange(4)  # make a sensible closed-shell reference
    s = LUCJSampler()
    vec = s.state(prob)
    ham = ffsim.linear_operator(ffsim.MolecularHamiltonian(prob.h1, prob.eri, prob.ecore), 4, (2, 2))
    e_fci = make_solver("pyscf-fci").solve(prob).energies[0]
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert s.last_energy >= e_fci - 1e-9  # variational in the problem's orbital basis


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_is_variational_and_monotone_in_shots():
    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    full = make_solver("neci-guga").solve(prob)
    energies = []
    for shots in (5, 50, 500, 20000):
        r = SQDCSFSolver(ExactStateSampler(), shots=shots, seed=1).solve(prob)
        energies.append(r.energies[0])
        assert r.energies[0] >= full.energies[0] - 1e-10
    assert all(e1 >= e2 - 1e-10 for e1, e2 in zip(energies, energies[1:]))


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_with_all_configurations_equals_full_space():
    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    full = make_solver("neci-guga").solve(prob)
    sqd = SQDCSFSolver(ExactStateSampler(), shots=10, seed=0, accumulate=True)
    sqd.solve(prob)
    sqd._pool = np.array([c for c in np.ndindex(*(3,) * 5) if sum(c) == 4])  # seed the pool with everything
    r = sqd.solve(prob)
    assert r.energies[0] == pytest.approx(full.energies[0], abs=1e-9)


qf = pytest.importorskip("qiskit_fermions")


def _n2_like_problem():
    # small closed-shell problem with a clear aufbau reference
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=21)
    prob.h1[:] = 0.3 * prob.h1 + np.diag([-3.0, -2.5, 0.5, 1.0])
    prob.eri[:] = 0.2 * prob.eri
    return prob


def test_sqdrift_ffsim_simulation_matches_qiskit_statevector():
    import ffsim
    from omq.sqd import SqDRIFTSampler

    prob = _n2_like_problem()
    s = SqDRIFTSampler(num_groups=6, num_randomizations=3, time=1.0, seed=3)
    for fcirc in s.drawn_circuits(prob):
        vec = s.simulate_ffsim(fcirc, prob)
        full = ffsim.qiskit.ffsim_vec_to_qiskit_vec(vec, prob.norb, prob.nelec_ab)
        p_ffsim = np.abs(full) ** 2
        p_qiskit = s.simulate_qiskit_probabilities(fcirc, prob)
        assert np.allclose(p_ffsim, p_qiskit, atol=1e-10)


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqdrift_sqd_is_variational():
    from omq.sqd import SqDRIFTSampler

    prob = _n2_like_problem()
    full = make_solver("neci-guga").solve(prob).energies[0]
    r = SQDCSFSolver(SqDRIFTSampler(num_groups=8, num_randomizations=10, seed=1), shots=500, seed=1).solve(prob)
    assert r.energies[0] >= full - 1e-10
    assert r.metadata["n_configurations"] >= 1


def test_sqdrift_krylov_powers():
    """Krylov powers: num_randomizations circuits per k, each with num_groups drawn gates (depth independent of k)
    of step lambda * k * t / num_groups; ffsim and Qiskit simulations agree for k = 2; electron numbers conserved;
    k = 1 alone draws exactly what the sampler drew before the option existed."""
    import ffsim
    from omq.sqd import SqDRIFTSampler, draw_samples

    prob = _n2_like_problem()
    s = SqDRIFTSampler(num_groups=5, num_randomizations=3, time=0.7, seed=4, krylov_powers=2)
    circs = s.drawn_circuits(prob)
    steps = [[float(ins.operation.params[0]) for ins in c._inner.data if ins.operation.name == "Evolution"]
             for c in circs]
    assert len(circs) == 6 and all(len(x) == 5 for x in steps)
    assert np.allclose(steps[:3], steps[0][0]) and np.allclose(steps[3:], 2 * steps[0][0])
    for fcirc in circs[3:]:
        full = ffsim.qiskit.ffsim_vec_to_qiskit_vec(s.simulate_ffsim(fcirc, prob), prob.norb, prob.nelec_ab)
        assert np.allclose(np.abs(full) ** 2, s.simulate_qiskit_probabilities(fcirc, prob), atol=1e-10)
    a, b = draw_samples(s, prob, 600, np.random.default_rng(0))
    assert len(a) == 600 and all(bin(x).count("1") == 2 for x in a) and all(bin(x).count("1") == 2 for x in b)
    assert s.last_info["krylov_powers"] == [1, 2] and s.last_info["n_circuits"] == 6
    old = SqDRIFTSampler(num_groups=5, num_randomizations=3, time=0.7, seed=4)
    new = SqDRIFTSampler(num_groups=5, num_randomizations=3, time=0.7, seed=4, krylov_powers=[1])
    for c_old, c_new in zip(old.drawn_circuits(prob), new.drawn_circuits(prob)):
        assert np.allclose(old.simulate_ffsim(c_old, prob), new.simulate_ffsim(c_new, prob))


def test_sqdrift_lanczos_exponential_matches_expm_multiply():
    """expm="lanczos": the same vectors as expm_multiply on whole circuits (plain and rotated start, k = 1 and 3,
    long steps lambda k t / N), few products per group, and the same samples; lanczos_expm on a random vector and a
    dense matrix; the draws depend only on the seed (a parallel driver redraws them in every process)."""
    import scipy.linalg as la

    from omq.sqd import SqDRIFTSampler, draw_samples, lanczos_expm
    from test_variational import molecular_problem

    prob = molecular_problem("H 0 0 0; H 0 0 1.0; H 0 0 4.0; H 0 0 5.0", "sto-3g", 4, 4)
    rot = np.linalg.qr(np.random.default_rng(5).normal(size=(4, 4)))[0]
    for ref, u in ((None, None), ([1, 1, 0, 0, 0, 0, 1, 1], rot)):
        kw = dict(num_groups=3, num_randomizations=3, filter_trivial=False, seed=6, krylov_powers=[1, 3],
                  reference=ref, reference_rotation=u)
        old, new = SqDRIFTSampler(**kw), SqDRIFTSampler(**kw, expm="lanczos")
        for c_old, c_new in zip(old.drawn_circuits(prob), new.drawn_circuits(prob)):
            v_old, v_new = old.simulate_ffsim(c_old, prob), new.simulate_ffsim(c_new, prob)
            assert np.linalg.norm(v_old - v_new) < 1e-10 and np.isclose(np.linalg.norm(v_new), 1.0)
            assert 3 <= new.last_products <= 3 * 6 and old.last_products is None
        a0, b0 = draw_samples(SqDRIFTSampler(**kw), prob, 300, np.random.default_rng(1))
        a1, b1 = draw_samples(SqDRIFTSampler(**kw, expm="lanczos"), prob, 300, np.random.default_rng(1))
        assert np.array_equal(a0, a1) and np.array_equal(b0, b1)
    rng = np.random.default_rng(2)
    h = rng.normal(size=(30, 30)) + 1j * rng.normal(size=(30, 30))
    h = h + h.conj().T
    v = rng.normal(size=30) + 1j * rng.normal(size=30)
    x, m = lanczos_expm(h, v, 0.3)
    assert np.linalg.norm(x - la.expm(-0.3j * h) @ v) < 1e-10 and m <= 30
    one, two = SqDRIFTSampler(num_groups=4, num_randomizations=2, seed=9, krylov_powers=2), \
        SqDRIFTSampler(num_groups=4, num_randomizations=2, seed=9, krylov_powers=2)
    for c1, c2 in zip(one.drawn_circuits(prob), two.drawn_circuits(prob)):
        assert np.allclose(one.simulate_ffsim(c1, prob), two.simulate_ffsim(c2, prob), atol=1e-14)
    with pytest.raises(ValueError):
        SqDRIFTSampler(expm="pade")


def _z2_problem(seed=31):
    """Random 4-orbital problem with an imposed Z2 symmetry (orbital parities 0, 1, 0, 1)."""
    prob = _sensible_problem(4, 4, 0, seed=seed)
    par = np.array([0, 1, 0, 1])
    prob.h1[(par[:, None] ^ par[None, :]) != 0] = 0.0
    x = par[:, None, None, None] ^ par[None, :, None, None] ^ par[None, None, :, None] ^ par[None, None, None, :]
    prob.eri[x != 0] = 0.0
    return prob, par


def test_z2_symmetry_labels_and_sectors():
    from omq.sqd import configuration_sectors, z2_symmetry_labels

    prob, par = _z2_problem()
    labels, broken = z2_symmetry_labels(prob)
    assert broken == 0.0 and len(set(labels.tolist())) == 2  # one Z2 (particle-number parity removed)
    assert np.array_equal(labels == labels[0], par == par[0])  # same partition of the orbitals
    assert configuration_sectors([[2, 2, 0, 0], [1, 1, 1, 1], [1, 2, 1, 0], [2, 1, 0, 1]], labels).tolist()[:3] == [0, 0, 0]
    assert configuration_sectors([[2, 1, 0, 1]], labels)[0] == 0 and configuration_sectors([[1, 1, 2, 0]], labels)[0] != 0
    prob.h1[0, 1] = prob.h1[1, 0] = 1e-3  # breaks it
    labels, _ = z2_symmetry_labels(prob)
    assert not labels.any()
    full, _ = z2_symmetry_labels(_sensible_problem(4, 4, 0, seed=3))
    assert not full.any()  # a generic Hamiltonian has none


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_sector_filter_keeps_the_energy():
    prob, _ = _z2_problem()
    ref = SQDCSFSolver(ExactStateSampler(), shots=20000, seed=1).solve(prob)
    low = SQDCSFSolver(ExactStateSampler(), shots=20000, seed=1, sector="lowest").solve(prob)
    assert abs(low.energies[0] - ref.energies[0]) < 1e-9
    assert low.metadata["n_csfs"] <= ref.metadata["n_csfs"]
    assert low.metadata["sector"]["n_configurations_kept"] <= low.metadata["sector"]["n_configurations_all"]


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_freezes_the_subspace():
    """freeze_tol: after freeze_after consecutive energy changes below freeze_tol, no new samples and no pruning."""
    prob = _n2_like_problem()
    s = SQDCSFSolver(ExactStateSampler(), shots=40, seed=3, accumulate=True, prune=1e-3, freeze_tol=1.0, freeze_after=2)
    calls = [s.solve(prob).metadata for _ in range(5)]
    assert [m["frozen"] for m in calls] == [False, False, False, True, True]
    assert [m["n_sampled_configurations"] for m in calls[3:]] == [0, 0]
    assert calls[2]["n_configurations"] == calls[3]["n_configurations"] == calls[4]["n_configurations"]
    assert calls[3]["n_pruned"] == calls[4]["n_pruned"] == 0
    never = SQDCSFSolver(ExactStateSampler(), shots=40, seed=3, accumulate=True, freeze_tol=0.0)
    assert not any(never.solve(prob).metadata["frozen"] for _ in range(4))


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_in_natural_orbitals_returns_rdms_in_the_given_orbitals():
    """natural_orbitals: solved in the NOs of the previous solution; energy and RDMs are those of the given orbitals."""
    from pyscf import fci

    from omq.localize import rotate
    from omq.solvers.base import energy_from_rdms
    from omq.solvers.pyscf_fci import spin_fci

    import itertools

    class AllConfigurations:  # every configuration once: the subspace is the full space in any orbitals
        name = "all"

        def sample_configurations(self, problem, shots, rng, weights=None):
            confs = np.array([c for c in itertools.product((0, 1, 2), repeat=problem.norb) if sum(c) == problem.nelec])
            return confs, np.ones(len(confs), int)

    base = _n2_like_problem()
    rot = np.linalg.qr(np.random.default_rng(5).normal(size=(4, 4)))[0]
    prob = rotate(base, rot)  # far from natural orbitals
    _, e, v = spin_fci(prob, nroots=1)
    dm1_exact = fci.direct_spin1.make_rdm1(np.asarray(v[0]), 4, prob.nelec_ab)
    s = SQDCSFSolver(AllConfigurations(), shots=1, natural_orbitals=True)
    for call in range(2):
        r = s.solve(prob)
        assert abs(r.energies[0] - e[0]) < 1e-8
        assert abs(energy_from_rdms(prob, r.dm1[0], r.dm2[0]) - r.energies[0]) < 1e-8
        assert np.allclose(r.dm1[0], dm1_exact, atol=1e-6)
    assert r.metadata["natural_orbitals"]["change"] < 1e-6  # same working orbitals in the second call
    sampled = SQDCSFSolver(ExactStateSampler(), shots=2000, seed=2, accumulate=True, natural_orbitals=True)
    for call in range(2):
        r = sampled.solve(prob)
        assert r.energies[0] >= e[0] - 1e-9
        assert abs(energy_from_rdms(prob, r.dm1[0], r.dm2[0]) - r.energies[0]) < 1e-8
        assert abs(np.trace(r.dm1[0]) - prob.nelec) < 1e-8


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_freezes_the_natural_orbital_basis_with_the_subspace():
    """freeze_basis: once the subspace is frozen, the working orbitals stop changing; RDMs stay in the given orbitals."""
    from omq.localize import rotate
    from omq.solvers.base import energy_from_rdms

    base = _n2_like_problem()
    rng = np.random.default_rng(7)
    rot = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    # the given orbitals change a little in every call, as in a CASSCF loop
    probs = [rotate(base, rot @ np.linalg.qr(np.eye(4) + 0.02 * k * rng.normal(size=(4, 4)))[0]) for k in range(5)]
    for freeze_basis in (True, False):
        s = SQDCSFSolver(ExactStateSampler(), shots=200, seed=3, accumulate=True, natural_orbitals=True,
                         freeze_tol=1.0, freeze_after=2, freeze_basis=freeze_basis)
        metas = []
        for p in probs:
            r = s.solve(p)
            assert abs(energy_from_rdms(p, r.dm1[0], r.dm2[0]) - r.energies[0]) < 1e-8
            metas.append(r.metadata)
        frozen = [m["frozen"] for m in metas]
        assert frozen[-1] and not frozen[0]
        kept = [m["natural_orbitals"]["basis_frozen"] for m in metas]
        if freeze_basis:  # the calls on the frozen subspace also keep the working orbitals of the call before
            assert kept == frozen
            assert all(m["natural_orbitals"]["change"] < 1e-12 for m, f in zip(metas, frozen) if f)
        else:
            assert not any(kept)


def test_broken_symmetry_reference_and_rotated_sqdrift_start():
    """Localised broken-symmetry determinant of a dimer: orthogonal rotation, alpha on site A, beta on site B; SKQD and
    SqDRIFT accept it; the SqDRIFT circuit with PrepareSlaterDeterminant simulates the same in ffsim and Qiskit."""
    import ffsim
    from omq.sqd import SKQDSampler, SqDRIFTSampler, broken_symmetry_determinant, draw_samples
    from test_variational import molecular_problem

    prob = molecular_problem("H 0 0 0; H 0 0 1.0; H 0 0 4.0; H 0 0 5.0", "sto-3g", 4, 4)  # two H2 units
    occ, u = broken_symmetry_determinant(prob)
    assert occ == [True, True, False, False, False, False, True, True] and np.allclose(u.T @ u, np.eye(4))
    vec = SKQDSampler(krylov_dim=2, reference="bs-localized", evolution="exact").krylov_states(prob)[0]
    assert np.isclose(np.linalg.norm(vec), 1.0)
    rng = np.random.default_rng(0)
    rot = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    s = SqDRIFTSampler(num_groups=4, num_randomizations=2, seed=2, reference=[1, 1, 0, 0, 1, 1, 0, 0], reference_rotation=rot)
    for fcirc in s.drawn_circuits(prob):
        full = ffsim.qiskit.ffsim_vec_to_qiskit_vec(s.simulate_ffsim(fcirc, prob), prob.norb, prob.nelec_ab)
        assert np.allclose(np.abs(full) ** 2, s.simulate_qiskit_probabilities(fcirc, prob), atol=1e-10)
    start = SqDRIFTSampler(num_groups=1, num_randomizations=1, time=0.0, reference=[1, 1, 0, 0, 1, 1, 0, 0],
                           reference_rotation=rot)  # zero time: the prepared determinant itself
    v0 = start.simulate_ffsim(start.drawn_circuits(prob)[0], prob)
    assert np.isclose(abs(np.vdot(v0, ffsim.slater_determinant(4, ((0, 1), (0, 1)), orbital_rotation=rot))), 1.0)
    a, b = draw_samples(SqDRIFTSampler(num_groups=4, num_randomizations=2, seed=2, reference="bs-localized"), prob, 100, rng)
    assert all(bin(x).count("1") == 2 for x in a) and all(bin(x).count("1") == 2 for x in b)


def test_noise_model_limits_and_readout_rates():
    from omq.sqd import ReadoutDepolarizingNoise

    rng = np.random.default_rng(0)
    a = np.full(20000, 0b00111, dtype=np.int64)
    b = np.full(20000, 0b01011, dtype=np.int64)
    x, y = ReadoutDepolarizingNoise().apply(a, b, 5, rng)
    assert np.array_equal(x, a) and np.array_equal(y, b)
    x, y = ReadoutDepolarizingNoise(p01=0.05, p10=0.2).apply(a, b, 5, rng)
    bits = ((x[:, None] >> np.arange(5)) & 1)
    assert abs(1 - bits[:, :3].mean() - 0.2) < 0.01 and abs(bits[:, 3:].mean() - 0.05) < 0.01
    x, y = ReadoutDepolarizingNoise(fidelity=0.0).apply(a, b, 5, rng)
    assert abs(np.bitwise_count(x).mean() - 2.5) < 0.05  # uniformly random strings


def test_select_samples_postselect_and_recovery():
    from omq.sqd import select_samples

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=1)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 32, 500)
    b = rng.integers(0, 32, 500)
    pa, pb = np.bitwise_count(a), np.bitwise_count(b)
    x, y, st = select_samples(a, b, prob, conserve="N", recovery="postselect", occupancies=None, rng=rng)
    assert st["n_used"] == np.sum(pa + pb == 4) == len(x) and np.all(np.bitwise_count(x) + np.bitwise_count(y) == 4)
    x, y, st = select_samples(a, b, prob, conserve="ab", recovery="postselect", occupancies=None, rng=rng)
    assert st["n_used"] == np.sum((pa == 2) & (pb == 2)) < st["n_valid_n"]
    occ = np.array([1.9, 1.5, 0.4, 0.15, 0.05])
    x, y, st = select_samples(a, b, prob, conserve="N", recovery="score", occupancies=occ, rng=rng)
    assert len(x) == 500 and np.all(np.bitwise_count(x) + np.bitwise_count(y) == 4)
    x, y, st = select_samples(a, b, prob, conserve="ab", recovery="score", occupancies=occ, rng=rng)
    assert np.all(np.bitwise_count(x) == 2) and np.all(np.bitwise_count(y) == 2)
    # recovered bits follow the occupations: the two most occupied orbitals dominate
    occ_seen = ((x[:, None] >> np.arange(5)) & 1).mean(0)
    assert occ_seen[0] > occ_seen[3] and occ_seen[1] > occ_seen[4]
    # alpha and beta occupations separately (determinant solvers)
    occ_ab = (np.array([1.0, 0.9, 0.05, 0.03, 0.02]), np.array([0.02, 0.03, 0.05, 0.9, 1.0]))
    x, y, st = select_samples(a, b, prob, conserve="ab", recovery="score", occupancies=occ_ab, rng=rng)
    assert np.all(np.bitwise_count(x) == 2) and np.all(np.bitwise_count(y) == 2)
    seen_a, seen_b = (((z[:, None] >> np.arange(5)) & 1).mean(0) for z in (x, y))
    assert seen_a[0] > seen_a[4] and seen_b[4] > seen_b[0]


def test_product_configurations_and_determinant_counts():
    from math import comb

    from omq.sqd import n_determinants_of_configurations, product_configurations

    strings = [0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100]  # all 2-of-4 strings
    confs = product_configurations(strings, strings, 4)
    assert len(confs) == 19  # all spatial configurations of 4 electrons in 4 orbitals
    assert n_determinants_of_configurations(confs, (2, 2)) == comb(4, 2) ** 2
    one = product_configurations([0b0011], [0b0101], 4)
    assert one.tolist() == [[2, 1, 1, 0]]
    assert n_determinants_of_configurations(one, (2, 2)) == 2


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_det_solver_full_strings_is_exact_and_rdms_consistent():
    from omq.solvers.base import energy_from_rdms
    from omq.sqd import SQDDetSolver

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    e_full = make_solver("pyscf-fci").solve(prob).energies[0]
    r = SQDDetSolver(ExactStateSampler(), shots=20000, seed=1).solve(prob)
    assert r.metadata["n_det_product"] == 100  # all 10 alpha x 10 beta strings
    assert np.isclose(r.energies[0], e_full, atol=1e-8)
    assert np.isclose(energy_from_rdms(prob, r.dm1[0], r.dm2[0]), r.energies[0])
    small = SQDDetSolver(ExactStateSampler(), shots=5, seed=1).solve(prob)
    assert small.energies[0] >= e_full - 1e-10


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_det_sampled_subspace_is_variational_and_accumulates():
    from omq.solvers.base import energy_from_rdms
    from omq.sqd import SQDDetSolver

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    e_full = make_solver("pyscf-fci").solve(prob).energies[0]
    r = SQDDetSolver(ExactStateSampler(), shots=200000, seed=1, subspace="sampled").solve(prob)
    assert r.metadata["n_determinants"] == r.metadata["n_sampled_determinants"] == 100  # all were sampled
    assert np.isclose(r.energies[0], e_full, atol=1e-8)
    assert np.isclose(energy_from_rdms(prob, r.dm1[0], r.dm2[0]), r.energies[0])
    s = SQDDetSolver(ExactStateSampler(), shots=8, seed=2, subspace="sampled", accumulate=True)
    first, second = s.solve(prob), s.solve(prob)
    assert first.metadata["n_determinants"] <= 8
    assert second.metadata["n_determinants"] >= first.metadata["n_determinants"]
    assert e_full - 1e-10 <= second.energies[0] <= first.energies[0] + 1e-10
    assert len(s._occupancies) == 2 and np.isclose(s._occupancies[0].sum() + s._occupancies[1].sum(), 4)
    for subspace in ("sampled", "product"):  # freeze rule: no new samples, same subspace and energy
        f = SQDDetSolver(ExactStateSampler(), shots=6, seed=3, subspace=subspace, accumulate=True, freeze_tol=10.0,
                         freeze_after=1)
        calls = [f.solve(prob) for _ in range(4)]
        assert [c.metadata["frozen"] for c in calls] == [False, False, True, True]
        assert calls[2].metadata["n_shots"] == 0 and calls[3].metadata["n_shots"] == 0
        assert calls[3].metadata["n_determinants"] == calls[1].metadata["n_determinants"]
        assert np.isclose(calls[3].energies[0], calls[1].energies[0], atol=1e-10)


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_noise_and_spin_ladder_metadata():
    from omq.sqd import ReadoutDepolarizingNoise

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    s = SQDCSFSolver(ExactStateSampler(), shots=300, seed=2, noise=ReadoutDepolarizingNoise(fidelity=0.5, p01=0.02, p10=0.02),
                     recovery="score", extra_spins=(2, 4))
    r = s.solve(prob)
    md = r.metadata
    assert md["n_used"] == 300 and md["n_valid_n"] < 300
    assert set(md["spin_ladder"]) == {2, 4}
    full_s1 = make_solver("neci-guga").solve(__import__("dataclasses").replace(prob, ms2=2)).energies[0]
    assert md["spin_ladder"][2]["energy"] >= full_s1 - 1e-10


def test_recover_configuration_reaches_n_and_follows_occupations():
    from omq.sqd import recover_configuration

    rng = np.random.default_rng(0)
    occ = np.array([1.95, 1.9, 0.1, 0.05])
    for start in ([2, 2, 1, 1], [0, 0, 1, 0], [2, 0, 2, 2]):
        out = recover_configuration(np.array(start), occ, 4, rng)
        assert out.sum() == 4 and out.min() >= 0 and out.max() <= 2
    hits = [tuple(recover_configuration(np.array([0, 0, 0, 0]), occ, 4, rng)) for _ in range(50)]
    assert hits.count((2, 2, 0, 0)) > 40


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_guga_exact_sampler_and_pruning():
    from omq.sqd import GUGAExactSampler

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    full = make_solver("neci-guga").solve(prob)
    s = SQDCSFSolver(GUGAExactSampler(), shots=200, seed=1, accumulate=True, prune=1e-6)
    r1 = s.solve(prob)
    r2 = s.solve(prob)
    assert r1.energies[0] >= full.energies[0] - 1e-10 and r2.energies[0] >= full.energies[0] - 1e-10
    assert "n_pruned" in r2.metadata and r2.metadata["n_det_product"] is None
    assert s.sampler.last_energy == pytest.approx(full.energies[0], abs=1e-8)


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_prune_patience_and_final_shots():
    from omq.sqd import GUGAExactSampler

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    # threshold above every weight: nothing is protected except fresh samples
    # a configuration starts counting once it is not re-sampled; with patience p the first drop is in
    # iteration p + 2
    s = SQDCSFSolver(GUGAExactSampler(), shots=5, seed=1, accumulate=True, prune=2.0, prune_patience=3)
    pruned = [s.solve(prob).metadata["n_pruned"] for _ in range(6)]
    assert pruned[:4] == [0, 0, 0, 0] and sum(pruned[4:]) > 0
    s1 = SQDCSFSolver(GUGAExactSampler(), shots=5, seed=1, accumulate=True, prune=2.0, prune_patience=1)
    pruned1 = [s1.solve(prob).metadata["n_pruned"] for _ in range(3)]
    assert pruned1[:2] == [0, 0] and pruned1[2] > 0
    s2 = SQDCSFSolver(GUGAExactSampler(), shots=5, seed=1, final_shots=50)
    assert s2.solve(prob).metadata["shots"] == 5
    s2.request_info = dict(iter=9, actual_iter=9, ifinal=1)
    assert s2.solve(prob).metadata["shots"] == 50


def test_state_weights_and_shot_split():
    from omq.sqd import split_shots, state_weights

    assert np.allclose(state_weights(3), [1 / 3] * 3)
    assert np.allclose(state_weights(3, dict(iroot=[1, 3], weight=[0.25, 0.75])), [0.25, 0.0, 0.75])
    per = split_shots(1001, [0.5, 0.3, 0.2])
    assert per.sum() == 1001 and per.tolist() == [501, 300, 200]


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_sqd_csf_several_states_matches_exact_with_full_sampling():
    from omq.sqd import GUGAExactSampler, SQDCSFSolver

    prob = random_problem(norb=6, nelec=6, ms2=0, seed=11)
    exact = make_solver("pyscf-fci").solve(prob, nroots=2)
    solver = SQDCSFSolver(sampler=GUGAExactSampler(), shots=20000, seed=1)
    res = solver.solve(prob, nroots=2)
    assert res.metadata["n_roots"] == 2 and len(res.dm1) == 2
    err = np.asarray(res.energies) - np.asarray(exact.energies)
    assert np.all(err > -1e-9) and np.all(err < 5e-3)  # variational, both states in the subspace
    # the excited state's configurations are sampled too: equal weights put shots into both
    solver1 = SQDCSFSolver(sampler=GUGAExactSampler(), shots=200, seed=1)
    solver2 = SQDCSFSolver(sampler=GUGAExactSampler(), shots=200, seed=1)
    n1 = solver1.solve(prob, nroots=2).metadata["n_configurations"]
    solver2.request_info = dict(iroot=[1, 2], weight=[1.0, 0.0])
    n2 = solver2.solve(prob, nroots=2).metadata["n_configurations"]
    assert n1 != n2


def test_exact_state_sampler_splits_shots_over_states():
    from omq.sqd import ExactStateSampler, draw_samples

    prob = random_problem(norb=5, nelec=4, ms2=0, seed=2)
    a, b = draw_samples(ExactStateSampler(), prob, 500, np.random.default_rng(0), weights=[0.5, 0.5])
    assert len(a) == len(b) == 500


def _sensible_problem(norb, nelec, ms2, seed):
    prob = random_problem(norb=norb, nelec=nelec, ms2=ms2, seed=seed)
    prob.h1[:] = prob.h1 - 3 * np.eye(norb) * np.arange(norb)  # a sensible SCF reference
    return prob


def test_skqd_default_time_step_and_trotter_states():
    """dt = pi / spectral range of the sector Hamiltonian; second-order Trotter tracks exact evolution.

    Needs a real molecular Hamiltonian: the Trotter path uses a Cholesky double factorisation, which
    cannot represent the random (not positive semidefinite) two-electron tensors of random_problem."""
    import ffsim

    from omq.sqd import SKQDSampler
    from test_variational import molecular_problem

    prob = molecular_problem("H 0 0 0; H 0 0 1.5; H 0 0 3.0; H 0 0 4.5", "sto-3g", 4, 4)

    lin = ffsim.linear_operator(ffsim.MolecularHamiltonian(prob.h1, prob.eri), 4, (2, 2))
    w = np.linalg.eigvalsh(lin @ np.eye(lin.shape[0]))
    exact = SKQDSampler(krylov_dim=6, evolution="exact")
    assert np.isclose(exact.time_step(prob), np.pi / (w[-1] - w[0]), rtol=1e-5)
    states_e = exact.krylov_states(prob)
    states_t = SKQDSampler(krylov_dim=6, evolution="trotter", trotter_steps=4).krylov_states(prob)
    assert len(states_e) == 6 and np.allclose([np.linalg.norm(v) for v in states_e], 1.0)
    assert min(abs(np.vdot(a, b)) ** 2 for a, b in zip(states_e, states_t)) > 0.999


def test_skqd_references_and_electron_numbers():
    from omq.sqd import SKQDSampler, draw_samples, reference_occupation

    # Not seed 5: there the RHF minimum is not aufbau (HOMO above LUMO), DIIS cannot converge and the UHF ends at
    # random points; in one environment its DIIS system became singular and PySCF 2.14 failed on numpy.linalg.linalg (numpy 2.x).
    prob = _sensible_problem(4, 4, 0, seed=1)
    occ = reference_occupation(prob)
    rng = np.random.default_rng(0)
    for ref in ("rhf", "uhf", "occupation", occ, ["rhf", occ]):
        s = SKQDSampler(krylov_dim=3, reference=ref, evolution="exact")
        a, b = draw_samples(s, prob, 300, rng)
        assert len(a) == 300
        assert all(bin(x).count("1") == 2 for x in a) and all(bin(x).count("1") == 2 for x in b)
    assert SKQDSampler(krylov_dim=3, reference=["rhf", occ], evolution="exact").last_info == {}
    import ffsim

    vec = ffsim.slater_determinant(4, ((0, 1), (2, 3)), orbital_rotation=np.linalg.qr(rng.normal(size=(4, 4)))[0])
    states = SKQDSampler(krylov_dim=2, reference=vec, evolution="exact").krylov_states(prob)  # prepared state vector
    assert len(states) == 2 and np.isclose(abs(np.vdot(states[0], vec)), 1.0)
    from omq.sqd import _active_scf, _active_uhf

    assert _active_scf(prob).converged and _active_uhf(prob).converged
    assert _active_uhf(prob).e_tot <= _active_scf(prob).e_tot + 1e-9  # UHF never above RHF
    triplet = _sensible_problem(4, 4, 2, seed=6)
    a, b = draw_samples(SKQDSampler(krylov_dim=2, evolution="exact"), triplet, 50, rng)  # ROHF reference
    assert all(bin(x).count("1") == 3 for x in a) and all(bin(x).count("1") == 1 for x in b)


def test_lucj_uhf_sampler_state_circuit_and_samples():
    """LUCJ from UCCSD on the active-space UHF: below the UHF energy where UHF = RHF (H4 chain at 1 A; from about
    1.2 A the RHF is UHF-unstable, at 1.5 A the UHF lies 103 mEh below it with S^2 = 1.28); in the broken-symmetry
    regime (2 A) variational, the Jordan-Wigner circuit prepares the same state, and the samples have the right
    electron numbers. (With one repetition the state can lie above the broken-symmetry UHF energy there:
    2026-10-17, +47 vs +19 mEh above FCI.)"""
    from pyscf.fci import cistring
    from qiskit.quantum_info import Statevector

    from omq.solvers.pyscf_fci import spin_fci
    from omq.sqd import LUCJUHFSampler, _active_scf, _active_uhf, determinant_orbitals, draw_samples
    from test_variational import molecular_problem

    h4 = lambda d: molecular_problem(f"H 0 0 0; H 0 0 {d}; H 0 0 {2 * d}; H 0 0 {3 * d}", "sto-3g", 4, 4)  # noqa: E731
    prob = h4(1.0)
    for n_reps in (1, None):
        s = LUCJUHFSampler(n_reps=n_reps)
        s.state(prob)
        assert s.last_uhf["s2"] < 1e-6  # UHF = RHF here
        assert s.last_init == "uccsd" and s.last_energy < s.last_uhf["energy"] - 1e-3
    prob = h4(2.0)
    e_fci = spin_fci(prob, nroots=1)[1][0]
    s = LUCJUHFSampler()
    vec = s.state(prob)
    assert np.isclose(np.linalg.norm(vec), 1.0) and s.last_energy >= e_fci - 1e-9
    assert s.last_uhf["s2"] > 1.0 and s.last_uhf["energy"] < _active_scf(prob).e_tot + prob.ecore - 0.1
    strings = cistring.make_strings(range(4), 2)
    idx = (strings[:, None] | (strings[None, :] << 4)).ravel()  # alpha bits low, beta bits high
    assert np.allclose(Statevector(s.circuit(prob)).probabilities()[idx], np.abs(vec) ** 2, atol=1e-10)
    a, b = draw_samples(s, prob, 200, np.random.default_rng(0))
    assert len(a) == 200 and all(bin(x).count("1") == 2 for x in a) and all(bin(x).count("1") == 2 for x in b)
    ca, cb = determinant_orbitals([1, 1, 0, 0, 0, 0, 1, 1])
    assert np.allclose(ca, np.eye(4)) and np.allclose(cb, np.eye(4)[:, [2, 3, 0, 1]])
    with_guess = _active_uhf(prob, guess=(ca, cb))
    assert with_guess.omq_start in ("rhf", "pairing", "guess") and with_guess.e_tot <= _active_uhf(prob).e_tot + 1e-9


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_skqd_csf_reaches_full_space_energy():
    """Enough Krylov states and shots cover all configurations of a small problem: CSF-SKQD = full CI."""
    prob = _sensible_problem(4, 4, 0, seed=7)
    full = make_solver("neci-guga").solve(prob)
    r = make_solver("sqd-csf", sampler="skqd", shots=20000, seed=1,
                    sampler_kwargs=dict(krylov_dim=8, evolution="exact")).solve(prob)
    assert abs(r.energies[0] - full.energies[0]) < 1e-8


@pytest.mark.skipif(not HAVE_GUGA, reason="guga_subspace_solver not built")
def test_cli_builds_skqd_and_variational_solvers():
    import argparse

    from omq.cli import add_solver_options, solver_factory

    p = argparse.ArgumentParser()
    add_solver_options(p)
    s = solver_factory(p.parse_args(["--solver", "sqd-csf", "--sampler", "skqd", "--skqd-krylov-dim", "4",
                                     "--skqd-reference", "rhf,11000000110000", "--skqd-evolution", "exact"]))()
    assert s.sampler.krylov_dim == 4 and s.sampler.evolution == "exact"
    assert s.sampler.reference[0] == "rhf" and sum(s.sampler.reference[1]) == 4
    v = solver_factory(p.parse_args(["--solver", "varqite", "--ansatz", "uccsd", "--varqite-dt", "0.2"]))()
    assert v.name == "varqite" and v.dt == 0.2 and v.ansatz.name == "uccsd"
    u = solver_factory(p.parse_args(["--solver", "sqd-csf", "--sampler", "lucj-uhf", "--lucj-uhf-guess", "11000011"]))()
    assert u.sampler.name == "lucj-uhf" and u.sampler.uhf_guess == [True, True, False, False, False, False, True, True]
    q = solver_factory(p.parse_args(["--solver", "sqd-csf", "--sampler", "sqdrift", "--sqdrift-k", "3",
                                     "--sqdrift-no-filter", "--sqdrift-groups", "20"]))()
    assert q.sampler.powers() == [1, 2, 3] and not q.sampler.filter_trivial and q.sampler.num_groups == 20
    assert q.sampler.expm == "expm_multiply"
    q = solver_factory(p.parse_args(["--solver", "sqd-csf", "--sampler", "sqdrift", "--sqdrift-expm", "lanczos"]))()
    assert q.sampler.expm == "lanczos"
    d = solver_factory(p.parse_args(["--solver", "sqd-det", "--sampler", "skqd", "--det-subspace", "sampled"]))()
    assert d.name == "sqd-det" and d.subspace == "sampled" and d.freeze_tol is None
    d = solver_factory(p.parse_args(["--solver", "sqd-det", "--det-subspace", "sampled", "--freeze-tol", "2e-6"]))()
    assert d.freeze_tol == 2e-6 and d.freeze_after == 3
    assert solver_factory(p.parse_args(["--solver", "sqd-det", "--sampler", "skqd"]))().subspace == "product"


def test_external_sampler_round_trip(tmp_path):
    """ExternalSampler writes the problem, runs the command and reads its strings; problem_from_npz restores it."""
    import sys

    from omq.sqd import ExternalSampler, problem_from_npz

    prob = random_problem(4, 4, 0, seed=3)
    script = tmp_path / "ext.py"
    script.write_text(
        "import sys\nimport numpy as np\nfrom omq.sqd import problem_from_npz\n"
        "src, dst = sys.argv[1:3]\nz = np.load(src)\np = problem_from_npz(src)\nna, nb = p.nelec_ab\n"
        "k = int(z['shots'])\n"
        "np.savez(dst, a=np.full(k, (1 << na) - 1), b=np.full(k, (1 << nb) - 1))\n")
    s = ExternalSampler(f"{sys.executable} {script}", workdir=str(tmp_path / "calls"))
    a, b = s.sample(prob, 7, np.random.default_rng(0))
    assert len(a) == len(b) == 7 and np.all(a == 3) and np.all(b == 3) and s.calls == 1
    back = problem_from_npz(tmp_path / "calls" / "call_0000_in.npz")
    assert np.allclose(back.h1, prob.h1) and np.allclose(back.eri, prob.eri) and back.ecore == prob.ecore
    assert (back.norb, back.nelec, back.ms2, back.isym, back.orbsym) == (prob.norb, prob.nelec, prob.ms2, prob.isym,
                                                                        list(prob.orbsym))
