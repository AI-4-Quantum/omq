"""Spin-adapted SQD: sampled determinants -> spatial configurations -> CSF-space diagonalisation.

The sampling stage produces determinants (alpha/beta occupation strings) in the *current*
active-orbital basis (the OpenMolcas CASSCF orbitals of this macroiteration). Each sample is
reduced to its spatial configuration (0/1/2 electrons per orbital); the subspace solver then
uses *all* CSFs of the target total spin on those configurations (NECI GUGA, CSF basis
throughout). Configurations depend only on the electron count, not on M_s, so one set of
samples can serve any total spin S.

Samplers (all exact, noiseless state-vector sampling via ffsim):
  * ExactStateSampler: the exact ground state of the active-space Hamiltonian ("perfect
    state preparation"); isolates the effect of subspace truncation.
  * LUCJSampler: spin-balanced LUCJ with parameters from CCSD on the active-space
    Hamiltonian (closed shell), the standard SQD circuit, expressed in the CASSCF orbitals.
  * LUCJUHFSampler: spin-unbalanced LUCJ with parameters from UCCSD on the lowest active-space
    UHF (optionally started from a given determinant, e.g. broken symmetry).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from omq.conventions import ActiveSpaceProblem
from omq.solvers.base import Solver, SolverResult
from omq.solvers.neci_guga import NECIGUGASubspaceSolver


def state_weights(nroots: int, info: dict | None = None) -> np.ndarray:
    """Weights of roots 1..nroots in the state average: from the request (iroot, weight; socket
    transport), otherwise equal. Roots outside the average get weight 0."""
    w = np.zeros(nroots)
    info = info or {}
    iroot, weight = info.get("iroot"), info.get("weight")
    if iroot is not None and weight is not None:
        for r, x in zip(iroot, weight):
            if 1 <= int(r) <= nroots:
                w[int(r) - 1] += float(x)
    if w.sum() <= 0:
        w[:] = 1.0
    return w / w.sum()


def split_shots(shots: int, weights) -> np.ndarray:
    """Shots per state proportional to the weights (largest remainders, deterministic)."""
    raw = shots * np.asarray(weights, float) / np.sum(weights)
    per = np.floor(raw).astype(int)
    per[np.argsort(-(raw - per), kind="stable")[: shots - per.sum()]] += 1
    return per


def configurations_from_strings(strings_a, strings_b, norb: int) -> tuple[np.ndarray, np.ndarray]:
    """alpha/beta occupation strings (bit p = orbital p) -> unique configurations and their counts."""
    a = np.asarray(strings_a, dtype=np.int64)
    b = np.asarray(strings_b, dtype=np.int64)
    bits = np.arange(norb, dtype=np.int64)
    occ = ((a[:, None] >> bits) & 1) + ((b[:, None] >> bits) & 1)
    confs, counts = np.unique(occ.astype(np.int8), axis=0, return_counts=True)
    return confs.astype(int), counts


class ExactStateSampler:
    """Samples the exact (FCI) ground state of the target spin and irrep (several states: each
    state with its share of the shots, see draw_samples)."""

    name = "exact-state"
    last_energy: float | None = None

    def states(self, problem: ActiveSpaceProblem, nroots: int = 1) -> list[np.ndarray]:
        from omq.solvers.pyscf_fci import spin_fci

        _, e, vecs = spin_fci(problem, nroots=nroots)
        self.last_energy = float(e[0])
        return [np.asarray(v).ravel() for v in vecs]

    def state(self, problem: ActiveSpaceProblem) -> np.ndarray:
        return self.states(problem)[0]


class GUGAExactSampler:
    """Exact ground state of the target S and irrep in the CSF basis (NECI GUGA, full space);
    samples spatial configurations with probability sum_{CSF in conf} |c|^2.

    That is the same distribution as sampling determinants and mapping them to configurations
    (a configuration's weight is basis-invariant within the configuration), but stays in the
    CSF basis and needs no determinant FCI. Yields configurations, not bit strings, so it
    cannot be combined with bit-string noise models.
    """

    name = "guga-exact"

    def __init__(self, executable=None):
        self.solver = NECIGUGASubspaceSolver(configurations="full", executable=executable, rdms=False,
                                             configuration_weights=True)
        self.last_energy: float | None = None

    def sample_configurations(self, problem: ActiveSpaceProblem, shots: int, rng,
                              weights=None) -> tuple[np.ndarray, np.ndarray]:
        """Unique configurations and their counts; with state weights (several states), each state's
        configuration distribution gets its share of the shots (split_shots)."""
        weights = np.ones(1) if weights is None else np.asarray(weights, float)
        k = len(weights)
        r = self.solver.solve(problem, nroots=k)
        self.last_energy = float(r.energies[0])
        roots = self.solver.last_configuration_weights_roots if k > 1 else [self.solver.last_configuration_weights]
        drawn = []
        for (confs, w), n in zip(roots, split_shots(shots, weights)):
            if n > 0:
                drawn.append(confs[rng.choice(len(confs), size=int(n), p=w / w.sum())])
        uniq, counts = np.unique(np.vstack(drawn), axis=0, return_counts=True)
        return uniq, counts


class LUCJSampler:
    """CCSD-initialised spin-balanced LUCJ on the active-space Hamiltonian (closed shell)."""

    name = "lucj-ccsd"

    def __init__(self, n_reps: int | None = 1):
        self.n_reps = n_reps
        self.last_energy: float | None = None
        self.last_init: str | None = None  # "ccsd" or "mp2" (fallback)

    def operator(self, problem: ActiveSpaceProblem):
        """(LUCJ operator in the active-space RHF orbitals, RHF orbital coefficients)."""
        import ffsim

        na, nb = problem.nelec_ab
        if na != nb:
            raise NotImplementedError("LUCJSampler is closed-shell (spin-balanced, RHF/CCSD reference)")
        mf = _active_scf(problem)
        t1, t2 = self._amplitudes(mf)
        return ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, t1=t1, n_reps=self.n_reps), mf.mo_coeff

    def circuit(self, problem: ActiveSpaceProblem):
        """Jordan-Wigner QuantumCircuit (qubit i = mode i; alpha modes first) preparing state(problem)."""
        import ffsim
        from qiskit import QuantumCircuit, QuantumRegister

        n = problem.norb
        op, mo_coeff = self.operator(problem)
        qubits = QuantumRegister(2 * n)
        qc = QuantumCircuit(qubits)
        qc.append(ffsim.qiskit.PrepareHartreeFockJW(n, problem.nelec_ab), qubits)
        qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op), qubits)
        qc.append(ffsim.qiskit.OrbitalRotationJW(n, mo_coeff), qubits)
        return qc

    def circuits(self, problem: ActiveSpaceProblem) -> list:
        return [self.circuit(problem)]

    def state(self, problem: ActiveSpaceProblem) -> np.ndarray:
        import ffsim

        n = problem.norb
        na, nb = problem.nelec_ab
        op, mo_coeff = self.operator(problem)
        vec = ffsim.apply_unitary(ffsim.hartree_fock_state(n, (na, nb)), op, n, (na, nb))
        # active-space RHF orbitals -> CASSCF active orbitals: a+_{MO i} = sum_p C_pi a+_p
        vec = ffsim.apply_orbital_rotation(vec, mo_coeff, n, (na, nb))
        ham = ffsim.linear_operator(ffsim.MolecularHamiltonian(problem.h1, problem.eri, problem.ecore), n, (na, nb))
        self.last_energy = float(np.real(np.vdot(vec, ham @ vec)))
        return vec

    def _amplitudes(self, mf):
        """CCSD t1, t2; MP2 t2 if CCSD fails or diverges (strongly correlated active spaces)."""
        from pyscf import cc, mp

        try:
            ccsd = cc.CCSD(mf).run()
        except (AttributeError, np.linalg.LinAlgError):
            # singular DIIS extrapolation; PySCF's own handler references numpy.linalg.linalg,
            # which numpy >= 2.5 no longer has
            ccsd = cc.CCSD(mf)
            ccsd.diis = False
            ccsd.run()
        if ccsd.converged and np.all(np.isfinite(ccsd.t2)) and np.all(np.isfinite(ccsd.t1)):
            self.last_init = "ccsd"
            return ccsd.t1, ccsd.t2
        self.last_init = "mp2"
        return None, mp.MP2(mf).run().t2


class LUCJUHFSampler(LUCJSampler):
    """Spin-unbalanced LUCJ (all orbital pairs, as in LUCJSampler) with parameters from UCCSD on the lowest
    active-space UHF, expressed in the CASSCF orbitals.

    LUCJSampler starts from the RHF determinant, which can have almost no overlap with an antiferromagnetically
    coupled ground state (Fe2S2: 2.5e-12). This variant starts from a UHF determinant (separate alpha and beta
    orbitals, i.e. one orbital rotation per spin on a device): ``_active_uhf`` with ``uhf_guess`` as an extra
    start if given, 2n mode occupations (alpha block, beta block) in the basis whose orbitals are the columns of
    ``uhf_guess_rotation`` (default: the problem's orbitals), e.g. the broken-symmetry determinant of localised
    orbitals. UCCSD t1/t2 (UMP2 t2 if UCCSD fails) -> ffsim.UCJOpSpinUnbalanced.from_t_amplitudes; n_reps = 1
    keeps the leading alpha-beta term of the double factorisation.
    """

    name = "lucj-uhf"

    def __init__(self, n_reps: int | tuple[int, int] | None = 1, uhf_guess=None, uhf_guess_rotation=None):
        super().__init__(n_reps=n_reps)
        self.uhf_guess = uhf_guess
        self.uhf_guess_rotation = uhf_guess_rotation
        self.last_uhf: dict = {}
        self.last_s2: float | None = None

    def operator(self, problem: ActiveSpaceProblem):
        """(spin-unbalanced LUCJ operator in the UHF orbitals, (C_alpha, C_beta))."""
        import ffsim

        guess = None if self.uhf_guess is None else determinant_orbitals(self.uhf_guess, self.uhf_guess_rotation)
        mf = _active_uhf(problem, guess=guess)
        t1, t2 = self._amplitudes(mf)
        self.last_uhf = dict(energy=float(mf.e_tot) + problem.ecore, s2=float(mf.spin_square()[0]), start=mf.omq_start)
        op = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(t2, t1=t1, n_reps=self.n_reps)
        return op, (np.asarray(mf.mo_coeff[0]), np.asarray(mf.mo_coeff[1]))

    def circuit(self, problem: ActiveSpaceProblem):
        """Jordan-Wigner QuantumCircuit (qubit i = mode i; alpha modes first) preparing state(problem)."""
        import ffsim
        from qiskit import QuantumCircuit, QuantumRegister

        n = problem.norb
        op, mo_coeff = self.operator(problem)
        qubits = QuantumRegister(2 * n)
        qc = QuantumCircuit(qubits)
        qc.append(ffsim.qiskit.PrepareHartreeFockJW(n, problem.nelec_ab), qubits)
        qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(op), qubits)
        qc.append(ffsim.qiskit.OrbitalRotationJW(n, mo_coeff), qubits)
        return qc

    def state(self, problem: ActiveSpaceProblem) -> np.ndarray:
        import ffsim

        n, nelec = problem.norb, problem.nelec_ab
        op, mo_coeff = self.operator(problem)
        vec = ffsim.apply_unitary(ffsim.hartree_fock_state(n, nelec), op, n, nelec)
        vec = ffsim.apply_orbital_rotation(vec, mo_coeff, n, nelec)  # UHF orbitals -> CASSCF active orbitals
        ham = ffsim.linear_operator(ffsim.MolecularHamiltonian(problem.h1, problem.eri, problem.ecore), n, nelec)
        self.last_energy = float(np.real(np.vdot(vec, ham @ vec)))
        self.last_s2 = float(ffsim.spin_square(vec, n, nelec))
        return vec

    def _amplitudes(self, mf):
        """UCCSD ((t1a, t1b), (t2aa, t2ab, t2bb)); UMP2 t2 if UCCSD fails or diverges."""
        from pyscf import cc, mp

        try:
            ucc = cc.UCCSD(mf).run()
        except (AttributeError, np.linalg.LinAlgError):
            ucc = cc.UCCSD(mf)
            ucc.diis = False
            ucc.run()
        if ucc.converged and all(np.all(np.isfinite(t)) for t in (*ucc.t1, *ucc.t2)):
            self.last_init = "uccsd"
            return ucc.t1, ucc.t2
        self.last_init = "ump2"
        return None, mp.UMP2(mf).run().t2


def determinant_orbitals(occupation, rotation=None) -> tuple[np.ndarray, np.ndarray]:
    """(C_alpha, C_beta) of a determinant, occupied orbitals first: ``occupation`` = 2n mode occupations
    (alpha block, beta block) in the basis whose orbitals are the columns of ``rotation`` (default: the
    problem's own orbitals). Used as a start for ``_active_uhf``."""
    occ = np.asarray(occupation, bool)
    n = len(occ) // 2
    u = np.eye(n) if rotation is None else np.asarray(rotation, float)
    order = lambda o: np.concatenate([np.flatnonzero(o), np.flatnonzero(~o)])  # noqa: E731
    return u[:, order(occ[:n])], u[:, order(occ[n:])]


def broken_symmetry_determinant(problem: ActiveSpaceProblem) -> tuple[list[bool], np.ndarray]:
    """Broken-symmetry (Neel-like) determinant of a dimer with half-filled sites: the active orbitals are
    Edmiston-Ruedenberg localised and ordered site by site (omq.localize), alpha electrons fill site A, beta electrons
    site B. Returns (2n mode occupations in the localised basis, U: column j = localised orbital j in the problem's
    orbitals). Built from the current integrals, so it follows the orbitals of every CASSCF iteration."""
    from omq.localize import site_localized_orbitals

    n = problem.norb
    na, nb = problem.nelec_ab
    if n % 2 or na != n // 2 or nb != n // 2:
        raise ValueError(f"broken-symmetry dimer start needs N_alpha = N_beta = n/2, got {problem.nelec_ab} in {n} orbitals")
    u, _ = site_localized_orbitals(problem, 2)
    h = n // 2
    return [True] * h + [False] * h + [False] * h + [True] * h, u


def z2_symmetry_labels(problem: ActiveSpaceProblem, tol: float = 1e-6) -> tuple[np.ndarray, float]:
    """Z2 symmetries of the active-space Hamiltonian that are diagonal in its orbitals, as integer labels l_p (bit b =
    parity of orbital p under the b-th symmetry): every integral above ``tol`` satisfies l_p ^ l_q = 0 (one-electron)
    and l_p ^ l_q ^ l_r ^ l_s = 0 (two-electron). Found as the GF(2) null space of the index supports of the
    integrals, without the particle-number parity (all orbitals odd). For abelian point groups these are the irreps,
    found even when the calculation runs without symmetry (Fe2S2: C2h, two generators; the review's "Z2^3" counted the
    particle-number parity). Returns (labels, largest integral breaking them)."""
    n = problem.norb
    h1, eri = np.asarray(problem.h1), np.asarray(problem.eri)
    rows = {(1 << int(p)) ^ (1 << int(q)) for p, q in zip(*np.nonzero(np.abs(h1) > tol))}
    rows |= {(1 << int(p)) ^ (1 << int(q)) ^ (1 << int(r)) ^ (1 << int(s))
             for p, q, r, s in zip(*np.nonzero(np.abs(eri) > tol))}
    basis = []  # fully reduced row echelon form over GF(2): (pivot bit, row)
    for row in sorted(rows - {0}):
        for piv, b in basis:
            if row >> piv & 1:
                row ^= b
        if row:
            piv = row.bit_length() - 1
            basis = [(pv, b ^ row if b >> piv & 1 else b) for pv, b in basis]
            basis.append((piv, row))
    pivots = {piv for piv, _ in basis}
    null = []
    for f in (c for c in range(n) if c not in pivots):
        x = 1 << f
        for piv, b in basis:
            if b >> f & 1:
                x |= 1 << piv
        null.append(x)
    gens = [(n - 1, (1 << n) - 1)]  # particle-number parity first, so that it is split off
    for x in null:
        for piv, g in gens:
            if x >> piv & 1:
                x ^= g
        if x:
            gens.append((x.bit_length() - 1, x))
    labels = np.zeros(n, dtype=np.int64)
    for bit, (_, g) in enumerate(gens[1:]):
        labels |= ((np.int64(g) >> np.arange(n)) & 1) << bit
    lp = labels[:, None] ^ labels[None, :]
    broken = max(float(np.abs(h1[lp != 0]).max(initial=0.0)),
                 float(np.abs(eri[(lp[:, :, None, None] ^ lp[None, None, :, :]) != 0]).max(initial=0.0)))
    return labels, broken


def configuration_sectors(confs, labels) -> np.ndarray:
    """Sector of each configuration (0/1/2 per orbital) under the Z2 symmetries with orbital labels ``labels``: the XOR
    of the labels of the singly occupied orbitals (doubly occupied ones contribute twice). Sector 0 is the totally
    symmetric one; every closed-shell configuration lies in it."""
    confs = np.atleast_2d(np.asarray(confs))
    return np.bitwise_xor.reduce(np.where(confs == 1, np.asarray(labels, np.int64)[None, :], 0), axis=1)


def _natural_orbital_rotation(dm1: np.ndarray, orbsym, previous: np.ndarray | None = None) -> np.ndarray:
    """Natural orbitals of ``dm1`` (columns, in the orbitals of dm1), within each irrep of ``orbsym``; with ``previous``
    (earlier working orbitals) each new orbital takes the place and sign of the previous one it overlaps most with."""
    n = len(dm1)
    orbsym = np.asarray(orbsym)
    u = np.zeros((n, n))
    for s in np.unique(orbsym):
        idx = np.flatnonzero(orbsym == s)
        w, v = np.linalg.eigh(dm1[np.ix_(idx, idx)])
        v = v[:, np.argsort(-w, kind="stable")]
        if previous is not None:
            ov = np.abs(previous[np.ix_(idx, idx)].T @ v)  # rows: previous orbitals, columns: new ones
            order, free = [], list(range(len(idx)))
            for i in np.argsort(-ov.max(axis=1), kind="stable"):  # greedy maximum-overlap matching
                j = max(free, key=lambda c: ov[i, c])
                order.append((i, j))
                free.remove(j)
            vv = np.zeros_like(v)
            for i, j in order:
                col = v[:, j]
                vv[:, i] = col if previous[np.ix_(idx, idx)][:, i] @ col >= 0 else -col
            v = vv
        u[np.ix_(idx, idx)] = v
    return u


def reference_occupation(problem: ActiveSpaceProblem) -> list[bool]:
    """Aufbau-like reference determinant in the problem's (CASSCF) orbitals, as JW mode occupations.

    OpenMolcas active orbitals are ordered by irrep, not by occupation, so the reference is taken
    from the active-space RHF/ROHF solution: the orbitals with the largest density diagonal are
    doubly (then singly alpha) occupied. Modes 0..n-1 are alpha, n..2n-1 beta.
    """
    n = problem.norb
    na, nb = problem.nelec_ab
    c = _active_scf(problem).mo_coeff
    dens_alpha = np.einsum("pi,pi->p", c[:, :na], c[:, :na])
    dens_beta = np.einsum("pi,pi->p", c[:, :nb], c[:, :nb])
    order = np.argsort(-(dens_alpha + dens_beta), kind="stable")
    occ_a, occ_b = np.zeros(n, bool), np.zeros(n, bool)
    occ_a[order[:na]] = True
    occ_b[order[:nb]] = True
    return list(occ_a) + list(occ_b)


def lanczos_expm(lin, v: np.ndarray, tau: float, tol: float = 1e-14, m_max: int = 40) -> tuple[np.ndarray, int]:
    """exp(-i tau G) v for a Hermitian linear operator G by Lanczos with full reorthogonalisation; returns (vector,
    number of products G v). Stops at breakdown (beta < tol * scale: the Krylov space of v is closed and the result
    exact) or when the error estimate tau |c_m| beta of the small exponential falls below tol * scale.

    A drawn SqDRIFT group (a few excitation terms) has only a few distinct eigenvalues, so the Krylov space closes
    after 1-4 products; scipy's expm_multiply needs ~140 products for the tau ~ 20 of typical circuits (Fe2S2
    (22,16): 25-35x slower)."""
    import scipy.linalg as la

    nv = np.linalg.norm(v)
    basis = [v / nv]
    alphas, betas = [], []
    scale = 1.0
    for _ in range(m_max):
        w = lin @ basis[-1]
        alphas.append(np.vdot(basis[-1], w).real)
        for _ in range(2):  # full reorthogonalisation, twice
            for b in basis:
                w -= np.vdot(b, w) * b
        beta = np.linalg.norm(w)
        scale = max(scale, abs(alphas[-1]), beta)
        t = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        c = la.expm(-1j * tau * t)[:, 0]
        if beta < tol * scale or abs(c[-1]) * beta * tau < tol * scale:
            break
        betas.append(beta)
        basis.append(w / beta)
    else:
        raise RuntimeError(f"lanczos_expm: no convergence in {m_max} products")
    out = c[0] * basis[0]
    for ci, b in zip(c[1:], basis[1:]):
        out += ci * b
    return nv * out, len(alphas)


class SqDRIFTSampler:
    """SqDRIFT (arXiv:2508.02578) via qiskit-fermions: randomized qDRIFT time-evolution circuits.

    The Hamiltonian is grouped by electronic-structure symmetry, diagonal terms are filtered,
    and each randomization draws ``num_groups`` excitation groups (QDriftTrotterization,
    optionally with filter_trivial) evolving the reference determinant for total time ``time``.
    Krylov powers (``krylov_powers`` = K, i.e. k = 1 .. K, or a list of k): for every k, ``num_randomizations``
    circuits, each one qDRIFT product of ``num_groups`` drawn groups for exp(-i H k time), so every drawn gate
    evolves for lambda * k * time / num_groups and the circuit depth does not depend on k. This is the
    construction of arXiv:2508.02578 v3 (Sec. II D; noiseless simulations: k = 1, 2, 3, time = 1, 500 circuits per
    k, 5-50 terms per circuit, plain qDRIFT draws, i.e. filter_trivial=False; the redrawing of terms that cannot
    move an electron, filter_trivial=True, was used there only on hardware). Shots are split evenly over all
    circuits; the samples of all k are pooled.
    Simulation is exact and noiseless:
      * backend="ffsim": each drawn group exp(-i tau O_j) is applied in the fixed (N_a, N_b)
        sector with ffsim (cheap; same draws as the circuits), by scipy's expm_multiply (expm="expm_multiply", the
        default) or by lanczos_expm (expm="lanczos": exact for these few-eigenvalue groups after 1-4 products, same
        vectors to ~1e-13; for large active spaces),
      * backend="qiskit": the Jordan-Wigner-transpiled QuantumCircuit is sampled with Qiskit's
        StatevectorSampler (2n qubits; for validation / small active spaces).
    """

    name = "sqdrift"

    def __init__(self, num_groups: int = 10, num_randomizations: int = 20, time: float = 1.0,
                 filter_trivial: bool = True, backend: str = "ffsim", seed: int = 0, reference=None,
                 krylov_powers=1, reference_rotation=None, expm: str = "expm_multiply", keep_diagonal: bool = False,
                 reference_vector=None):
        if expm not in ("expm_multiply", "lanczos"):
            raise ValueError(f"expm must be 'expm_multiply' or 'lanczos', not {expm!r}")
        self.num_groups = num_groups
        self.num_randomizations = num_randomizations  # circuits per Krylov power
        self.time = time
        self.filter_trivial = filter_trivial
        # keep_diagonal: draw the number-operator terms (n_p, n_p n_q) as well, only the constant is dropped (a global
        # phase); default False removes all diagonal terms as qiskit-fermions recommends, so that the circuits
        # average to the evolution under the off-diagonal part only (the diagonal phases of superpositions are lost)
        self.keep_diagonal = keep_diagonal
        # reference_vector: start state vector in the (N_a, N_b) sector (e.g. a CSF), used instead of the reference
        # determinant by the ffsim backend; the drawn terms are the same (plain qDRIFT draws, filter_trivial=False)
        self.reference_vector = None if reference_vector is None else np.asarray(reference_vector, dtype=complex)
        self.backend = backend
        self.expm = expm
        self.last_products = None  # Lanczos products of the last simulate_ffsim (expm="lanczos")
        self.rng = np.random.default_rng(seed)
        # None: active-space RHF/ROHF (reference_occupation); 2n mode occupations; or a list of those
        # (several states: the shots are split evenly over the references); "bs-localized": the broken-symmetry
        # determinant of a dimer in localised orbitals, rebuilt from the current integrals (broken_symmetry_determinant)
        self.reference = reference
        # n x n orbital rotation U (column j = orbital j of another basis in the problem's orbitals): the occupations
        # refer to those orbitals and the circuits start with qiskit-fermions' PrepareSlaterDeterminant
        self.reference_rotation = reference_rotation
        self.krylov_powers = krylov_powers
        self.last_energy = None
        self.last_info: dict = {}
        self._refs_cache = (None, None)

    def powers(self) -> list[int]:
        """The Krylov powers k (an int K means 1 .. K)."""
        k = self.krylov_powers
        return list(range(1, int(k) + 1)) if np.ndim(k) == 0 else [int(x) for x in k]

    def _hamiltonian(self, problem: ActiveSpaceProblem):
        import tempfile
        from pathlib import Path

        from qiskit_fermions.operators import FermionOperator
        from qiskit_fermions.operators.library import FCIDump
        from qiskit_fermions.operators.terms.filtering import filter_diagonal_terms
        from qiskit_fermions.operators.terms.grouping import group_terms_by_electronic_structure
        from qiskit_fermions.operators.terms.ordering import canonical_order, group_order

        from omq import conventions as mc

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "FCIDUMP"
            mc.write_fcidump(path, problem)  # no orbital-energy lines (qiskit-fermions parser)
            fcidump = FCIDump.from_file(str(path))
        op = FermionOperator.from_fcidump(fcidump).normal_ordered().simplify(atol=1e-16)
        if self.keep_diagonal:  # drop only the constant term (global phase)
            const = sum(c for a, c in op.iter_terms() if len(a) == 0)
            op = (op - FermionOperator.from_dict({(): const})).simplify(atol=1e-16)
        canon = canonical_order(op)
        if group_terms_by_electronic_structure(canon, 2 * problem.norb, two_body_physicist_order=False) is not None:
            raise RuntimeError("term grouping failed")
        if not self.keep_diagonal:
            filter_diagonal_terms(canon)
        return group_order(canon)

    def references(self, problem: ActiveSpaceProblem) -> list[list[bool]]:
        return self._references(problem)[0]

    def _references(self, problem: ActiveSpaceProblem) -> tuple[list[list[bool]], np.ndarray | None]:
        """(occupations, orbital rotation or None); the broken-symmetry localisation is cached per Hamiltonian."""
        if isinstance(self.reference, str) and self.reference == "bs-localized":
            import hashlib

            key = hashlib.sha1(np.ascontiguousarray(problem.h1).tobytes() + np.ascontiguousarray(problem.eri).tobytes()).hexdigest()
            if self._refs_cache[0] != key:
                occ, u = broken_symmetry_determinant(problem)
                self._refs_cache = (key, ([occ], u))
            return self._refs_cache[1]
        if self.reference is None:
            return [reference_occupation(problem)], None
        refs = list(self.reference)
        if len(refs) and np.ndim(refs[0]) == 0:
            refs = [refs]
        rot = None if self.reference_rotation is None else np.asarray(self.reference_rotation, float)
        return [[bool(x) for x in r] for r in refs], rot

    def drawn_circuits(self, problem: ActiveSpaceProblem, reference=None):
        """The randomized fermionic circuits (reference + drawn evolution gates) for one reference (default: the
        first of ``references``): ``num_randomizations`` circuits per Krylov power k, k-major. QDriftTrotterization
        replaces the one Evolution(H, k * time) gate of a circuit by ``num_groups`` drawn gates."""
        from qiskit_fermions.circuit import FermionicCircuit
        from qiskit_fermions.circuit.library import Evolution, InitializeModes, PrepareSlaterDeterminant
        from qiskit_fermions.transpiler import FermionicPassManager
        from qiskit_fermions.transpiler.passes import QDriftTrotterization

        n, nm = problem.norb, 2 * problem.norb
        canon = self._hamiltonian(problem)
        refs, rot = self._references(problem)
        ref = refs[0] if reference is None else [bool(x) for x in reference]
        qdrift = QDriftTrotterization(self.num_groups, filter_trivial=self.filter_trivial,
                                      rng=int(self.rng.integers(2**31)))
        pm = FermionicPassManager([qdrift])
        drawn = []
        for k in self.powers():
            circ = FermionicCircuit(nm)
            if rot is None:
                circ.append(InitializeModes(ref), circ.modes)
            else:  # determinant of rotated orbitals: a+_i -> sum_j U_ji a+_j for both spins
                big = np.zeros((nm, nm))
                big[:n, :n] = big[n:, n:] = rot
                circ.append(PrepareSlaterDeterminant(ref, big), circ.modes)
            circ.append(Evolution(nm, canon, k * self.time), circ.modes)
            drawn += [pm.run(circ) for _ in range(self.num_randomizations)]
        return drawn

    @staticmethod
    def _to_ffsim(op, norb: int):
        import ffsim

        terms = {}
        for actions, coeff in op.iter_terms():
            key = tuple(
                (ffsim.cre_a if cre else ffsim.des_a)(m) if m < norb else (ffsim.cre_b if cre else ffsim.des_b)(m - norb)
                for cre, m in actions
            )
            terms[key] = terms.get(key, 0) + coeff
        return ffsim.FermionOperator(terms)

    def simulate_ffsim(self, fcirc, problem: ActiveSpaceProblem) -> np.ndarray:
        import ffsim
        import scipy.sparse.linalg as sla

        n = problem.norb
        nelec = problem.nelec_ab
        vec = None
        self.last_products = 0 if self.expm == "lanczos" else None
        for ins in fcirc._inner.data:
            op = ins.operation
            if op.name == "InitializeModes":
                occ = np.asarray(op.occupation, bool)
                occ_a = tuple(np.flatnonzero(occ[:n]))
                occ_b = tuple(np.flatnonzero(occ[n:]))
                vec = ffsim.slater_determinant(n, (occ_a, occ_b))
                if self.reference_vector is not None:
                    vec = self.reference_vector.copy()
            elif op.name == "PrepareSlaterDeterminant":  # same convention as ffsim: occupied orbitals = columns of U
                occ, big = np.asarray(op.occupation, bool), np.asarray(op.rotation_unitary)
                vec = ffsim.slater_determinant(n, (tuple(np.flatnonzero(occ[:n])), tuple(np.flatnonzero(occ[n:]))),
                                               orbital_rotation=(big[:n, :n], big[n:, n:]))
                if self.reference_vector is not None:
                    vec = self.reference_vector.copy()
            elif op.name == "Evolution":
                tau = float(op.params[0])
                lin = ffsim.linear_operator(self._to_ffsim(op.operator, n), n, nelec)
                if self.expm == "lanczos":
                    vec, m = lanczos_expm(lin, np.asarray(vec, dtype=complex), tau)
                    self.last_products += m
                else:
                    vec = sla.expm_multiply(-1j * tau * lin, vec, traceA=0.0)
            else:
                raise ValueError(f"unexpected instruction {op.name}")
        return vec

    def circuits(self, problem: ActiveSpaceProblem) -> list:
        """The drawn circuits, Jordan-Wigner transpiled (qubit i = mode i; alpha modes first)."""
        from qiskit_fermions.transpiler.presets import generate_preset_jw_pass_manager

        pm = generate_preset_jw_pass_manager()
        return [pm.run(fc) for ref in self.references(problem) for fc in self.drawn_circuits(problem, ref)]

    def simulate_qiskit_probabilities(self, fcirc, problem: ActiveSpaceProblem) -> np.ndarray:
        """Probabilities over all 2^(2n) computational-basis states from the JW-transpiled circuit."""
        from qiskit.quantum_info import Statevector
        from qiskit_fermions.transpiler.presets import generate_preset_jw_pass_manager

        qc = generate_preset_jw_pass_manager().run(fcirc)
        return Statevector(qc).probabilities()

    def sample(self, problem: ActiveSpaceProblem, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
        import ffsim

        n = problem.norb
        refs = self.references(problem)
        circuits = [fc for ref in refs for fc in self.drawn_circuits(problem, ref)]
        per = np.full(len(circuits), shots // len(circuits))
        per[: shots % len(circuits)] += 1
        self.last_info = dict(num_groups=self.num_groups, num_randomizations=self.num_randomizations, time=self.time,
                              krylov_powers=self.powers(), filter_trivial=self.filter_trivial, expm=self.expm,
                              n_circuits=len(circuits), n_references=len(refs),
                              reference="bs-localized" if isinstance(self.reference, str) else
                              ("rotated" if self.reference_rotation is not None else "occupation"))
        strings_a, strings_b = [], []
        for fcirc, k in zip(circuits, per):
            if k == 0:
                continue
            if self.backend == "ffsim":
                vec = self.simulate_ffsim(fcirc, problem)
                a, b = ffsim.sample_state_vector(vec, norb=n, nelec=problem.nelec_ab, shots=int(k), concatenate=False,
                                                 bitstring_type=ffsim.BitstringType.INT, seed=rng)
            else:
                probs = self.simulate_qiskit_probabilities(fcirc, problem)
                idx = rng.choice(len(probs), size=int(k), p=probs / probs.sum())
                a, b = idx & ((1 << n) - 1), idx >> n
            strings_a.append(np.asarray(a))
            strings_b.append(np.asarray(b))
        return np.concatenate(strings_a), np.concatenate(strings_b)


class SKQDSampler:
    """Sample-based Krylov quantum diagonalization (SKQD; Yu et al., arXiv:2501.09702).

    Krylov states |psi_k> = U^k |psi_0>, k = 0 .. krylov_dim - 1, with U = exp(-i H dt); the core
    energy only adds a global phase and is left out. The shots are split evenly over the Krylov
    states (and over the references, for several), and the configurations of all samples go into the
    subspace (CSF promotion with SQDCSFSolver).

    dt: None = dt_scale * pi / (E_max - E_min) of the active-space Hamiltonian in the target (N_a, N_b)
      sector (Lanczos estimates); dt_scale = 1 is the choice of the convergence theorem in arXiv:2501.09702.
    evolution: "trotter" = Trotter-Suzuki product formula of the double-factorised Hamiltonian
      (ffsim), `trotter_steps` steps per dt -- what a device would run; "exact" = exp(-i H dt) in the
      sector (scipy expm_multiply).
    trotter_order: ffsim's `order`: 0 = first order, 1 = second-order symmetric formula (default),
      2 = fourth-order Suzuki (five symmetric steps, 5x the depth). Measured infidelity per Krylov step
      on N2 CAS(10,10), dt = 0.25: 2e-3 / 2e-5 / 2e-10 (2026-10-17). Before 2026-10-17 the default was 2,
      i.e. the "trotter" pilots ran the fourth-order formula (within 1e-9 of exact evolution).
    reference: "rhf" = active-space RHF (ROHF for MS2 > 0) Slater determinant written in the
      CASSCF active orbitals (prepared by Givens rotations on a device); "uhf" = the lowest active-space
      UHF determinant (broken-symmetry guess, instabilities followed; separate alpha and beta rotations),
      which matters for antiferromagnetically coupled states where RHF is a poor start; "bs-localized" = the
      broken-symmetry determinant of a dimer in localised orbitals, written in the current orbitals
      (broken_symmetry_determinant; rebuilt in every CASSCF iteration); "occupation" =
      the determinant of reference_occupation; 2n mode occupations (alpha block, beta block); a state vector
      in the (N_a, N_b) sector (any prepared state, e.g. a determinant of rotated orbitals); or a list of
      those (several references, e.g. one per state for state averaging).
    """

    name = "skqd"

    def __init__(self, krylov_dim: int = 10, dt: float | None = None, evolution: str = "trotter",
                 trotter_steps: int = 1, trotter_order: int = 1, reference="rhf", dt_scale: float = 1.0):
        self.krylov_dim = krylov_dim
        self.dt = dt
        self.dt_scale = dt_scale
        self.evolution = evolution
        self.trotter_steps = trotter_steps
        self.trotter_order = trotter_order
        self.reference = reference
        self.last_energy = None
        self.last_info: dict = {}

    def reference_states(self, problem: ActiveSpaceProblem) -> list[np.ndarray]:
        import ffsim

        from math import comb

        n, nelec = problem.norb, problem.nelec_ab
        dim = comb(n, nelec[0]) * comb(n, nelec[1])
        single = isinstance(self.reference, np.ndarray) and self.reference.ndim == 1 and len(self.reference) == dim
        refs = self.reference if not single and isinstance(self.reference, list) and self.reference and \
            not isinstance(self.reference[0], (bool, np.bool_, int)) else [self.reference]
        out = []
        for ref in refs:
            if isinstance(ref, np.ndarray) and ref.ndim == 1 and len(ref) == dim:  # prepared state vector
                out.append(np.asarray(ref, dtype=complex) / np.linalg.norm(ref))
                continue
            if isinstance(ref, str) and ref == "rhf":
                out.append(ffsim.slater_determinant(n, (range(nelec[0]), range(nelec[1])),
                                                    orbital_rotation=_active_scf(problem).mo_coeff))
                continue
            if isinstance(ref, str) and ref == "uhf":
                mf = _active_uhf(problem)
                self.last_uhf_energy = float(mf.e_tot) + problem.ecore
                out.append(ffsim.slater_determinant(n, (range(nelec[0]), range(nelec[1])),
                                                    orbital_rotation=(mf.mo_coeff[0], mf.mo_coeff[1])))
                continue
            if isinstance(ref, str) and ref == "bs-localized":  # rebuilt from the current orbitals (dimer)
                occ, u = broken_symmetry_determinant(problem)
                out.append(ffsim.slater_determinant(n, (tuple(np.flatnonzero(occ[:n])), tuple(np.flatnonzero(occ[n:]))),
                                                    orbital_rotation=u))
                continue
            occ = np.asarray(reference_occupation(problem) if isinstance(ref, str) and ref == "occupation" else ref,
                             bool)
            if occ.sum() != problem.nelec or occ[:n].sum() != nelec[0]:
                raise ValueError(f"reference {occ.astype(int)} does not have (N_a, N_b) = {nelec}")
            out.append(ffsim.slater_determinant(n, (tuple(np.flatnonzero(occ[:n])), tuple(np.flatnonzero(occ[n:])))))
        return out

    def time_step(self, problem: ActiveSpaceProblem) -> float:
        if self.dt is not None:
            return float(self.dt)
        import ffsim
        import scipy.sparse.linalg as sla

        h = ffsim.linear_operator(ffsim.MolecularHamiltonian(problem.h1, problem.eri), problem.norb, problem.nelec_ab)
        e_min = sla.eigsh(h, k=1, which="SA", return_eigenvectors=False, tol=1e-6)[0]
        e_max = sla.eigsh(h, k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0]
        return float(self.dt_scale * np.pi / (e_max - e_min))

    def krylov_states(self, problem: ActiveSpaceProblem) -> list[np.ndarray]:
        """All Krylov states, reference by reference (krylov_dim each). Reused while the Hamiltonian
        (integrals, electron numbers) and the settings are unchanged, e.g. for several seeds at fixed orbitals."""
        import hashlib

        refs = self.reference if isinstance(self.reference, list) else [self.reference]
        ref_key = b"".join(np.ascontiguousarray(r).tobytes() if isinstance(r, np.ndarray) else repr(r).encode()
                           for r in refs)  # full vectors, not their (truncated) repr
        key = hashlib.sha1(b"".join([np.ascontiguousarray(problem.h1).tobytes(),
                                     np.ascontiguousarray(problem.eri).tobytes(), ref_key,
                                     repr((problem.nelec_ab, self.krylov_dim, self.dt, self.dt_scale, self.evolution,
                                           self.trotter_steps, self.trotter_order)).encode()])).hexdigest()
        if getattr(self, "_cache", (None,))[0] == key:
            return self._cache[1]
        states = self._krylov_states(problem)
        self._cache = (key, states)
        return states

    def _krylov_states(self, problem: ActiveSpaceProblem) -> list[np.ndarray]:
        import ffsim
        import scipy.sparse.linalg as sla

        n, nelec = problem.norb, problem.nelec_ab
        dt = self.time_step(problem)
        ham = ffsim.MolecularHamiltonian(problem.h1, problem.eri)  # no constant: global phase only
        if self.evolution == "trotter":
            df = ffsim.DoubleFactorizedHamiltonian.from_molecular_hamiltonian(ham)
            step = lambda v: ffsim.simulate_trotter_double_factorized(  # noqa: E731
                v, df, dt, norb=n, nelec=nelec, n_steps=self.trotter_steps, order=self.trotter_order)
        elif self.evolution == "exact":
            lin = ffsim.linear_operator(ham, n, nelec)
            step = lambda v: sla.expm_multiply(-1j * dt * lin, v, traceA=0.0)  # noqa: E731
        else:
            raise ValueError(f"evolution must be 'trotter' or 'exact', got {self.evolution!r}")
        states = []
        for vec in self.reference_states(problem):
            vec = np.asarray(vec, dtype=complex)
            for k in range(self.krylov_dim):
                if k:
                    vec = step(vec)
                states.append(vec)
        self.last_info = dict(dt=dt, dt_scale=self.dt_scale, evolution=self.evolution, krylov_dim=self.krylov_dim,
                              trotter_order=self.trotter_order, trotter_steps=self.trotter_steps,
                              n_references=len(states) // self.krylov_dim)
        return states

    def sample(self, problem: ActiveSpaceProblem, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
        import ffsim

        states = self.krylov_states(problem)
        per = np.full(len(states), shots // len(states))
        per[: shots % len(states)] += 1
        strings_a, strings_b = [], []
        for vec, k in zip(states, per):
            if k == 0:
                continue
            a, b = ffsim.sample_state_vector(vec, norb=problem.norb, nelec=problem.nelec_ab, shots=int(k),
                                             concatenate=False, bitstring_type=ffsim.BitstringType.INT, seed=rng)
            strings_a.append(np.asarray(a))
            strings_b.append(np.asarray(b))
        return np.concatenate(strings_a), np.concatenate(strings_b)


def _active_uhf(problem: ActiveSpaceProblem, max_rounds: int = 10, guess=None):
    """Lowest UHF of the active-space Hamiltonian found from two starts: the RHF/ROHF solution, and a
    broken-symmetry guess (each occupied/virtual pair i <-> a, paired outward from the Fermi level, mixed
    by 45 degrees with opposite signs in alpha and beta); with ``guess`` = (C_alpha, C_beta) (occupied
    orbitals first, see determinant_orbitals) also from that. Internal instabilities are followed. The start
    that gave the result ("rhf", "pairing" or "guess") is stored as ``mf.omq_start``."""
    from pyscf import ao2mo, gto, scf

    n = problem.norb
    na, nb = problem.nelec_ab
    ref = _active_scf(problem)
    c = np.asarray(ref.mo_coeff)
    mol = gto.M(verbose=0)
    mol.nelectron = problem.nelec
    mol.spin = problem.ms2
    mol.incore_anyway = True

    def converge(ca, cb):
        mf = scf.UHF(mol)
        mf.get_hcore = lambda *args: problem.h1
        mf.get_ovlp = lambda *args: np.eye(n)
        mf._eri = ao2mo.restore(8, problem.eri, n)
        mf.conv_tol = 1e-10
        occ = (np.arange(n) < na).astype(float), (np.arange(n) < nb).astype(float)
        mf.kernel(mf.make_rdm1((ca, cb), occ))
        for _ in range(max_rounds):
            mo, _, stable, _ = mf.stability(return_status=True)
            if stable:
                break
            mf.kernel(mf.make_rdm1(mo, mf.mo_occ))
        return mf

    ca, cb = c.copy(), c.copy()
    for k in range(min(nb, n - na)):  # broken-symmetry guess
        i, a = nb - 1 - k, na + k
        ci, ck = c[:, i].copy(), c[:, a].copy()
        ca[:, i], ca[:, a] = (ci + ck) / np.sqrt(2), (ci - ck) / np.sqrt(2)
        cb[:, i], cb[:, a] = (ci - ck) / np.sqrt(2), (ci + ck) / np.sqrt(2)
    candidates = {"rhf": converge(c, c), "pairing": converge(ca, cb)}
    if guess is not None:
        candidates["guess"] = converge(np.asarray(guess[0], float), np.asarray(guess[1], float))
    start = min(candidates, key=lambda k: candidates[k].e_tot)
    mf = candidates[start]
    mf.omq_start = start
    return mf


def _active_scf(problem: ActiveSpaceProblem, conv_tol: float | None = None):
    """RHF (closed shell) or ROHF of the active-space Hamiltonian. If the default SCF does not converge, it is
    continued with second-order SCF (occupied orbitals stay first, a RuntimeWarning says so); the result is stored in
    the returned object. conv_tol: energy tolerance of the default SCF (None: PySCF's default)."""
    from pyscf import ao2mo, gto, scf

    n = problem.norb
    na, nb = problem.nelec_ab
    mol = gto.M(verbose=0)
    mol.nelectron = problem.nelec
    mol.spin = problem.ms2
    mol.incore_anyway = True
    mf = scf.RHF(mol) if na == nb else scf.ROHF(mol)
    mf.get_hcore = lambda *args: problem.h1
    mf.get_ovlp = lambda *args: np.eye(n)
    mf._eri = ao2mo.restore(8, problem.eri, n)
    if conv_tol is not None:
        mf.conv_tol = conv_tol
    mf.kernel()
    if not mf.converged:
        warnings.warn("active-space SCF: default SCF not converged, continued with second-order SCF", RuntimeWarning,
                      stacklevel=2)
        so = mf.newton()
        so.max_cycle, so.conv_tol = 500, 1e-10
        so.kernel(mf.mo_coeff, mf.mo_occ)
        if not so.converged:
            warnings.warn("active-space SCF not converged", RuntimeWarning, stacklevel=2)
        order = np.argsort(-np.asarray(so.mo_occ), kind="stable")
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = so.mo_coeff[:, order], so.mo_occ[order], so.mo_energy[order]
        mf.e_tot, mf.converged = so.e_tot, so.converged
    return mf


class AerNoisySampler:
    """Circuit-level noisy sampling with qiskit-aer: the base sampler's circuits (``base.circuits``:
    LUCJSampler, SqDRIFTSampler) transpiled to {cx, rz, sx, x} with all-to-all connectivity, depolarizing
    errors p2 (cx) and p1 (sx, x; default p2/25) and readout errors p01 / p10.

    The circuits are simulated shot by shot (state-vector trajectories), so this is for small
    active spaces and fixed-orbital tests (20 qubits: ~4 min per 1000 shots on a laptop).
    """

    def __init__(self, base, p2: float = 1e-3, p1: float | None = None, p01: float = 0.01, p10: float = 0.02,
                 threads: int = 0):
        self.base = base
        self.threads = threads  # Aer max_parallel_threads (0: all cores)
        self.p2, self.p1 = p2, (p2 / 25 if p1 is None else p1)
        self.p01, self.p10 = p01, p10
        self.name = f"aer[{base.name}, p2={p2:g}]"
        self.last_energy = None
        self.last_counts: dict | None = None

    def noise_model(self):
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(self.p2, 2), ["cx"])
        nm.add_all_qubit_quantum_error(depolarizing_error(self.p1, 1), ["sx", "x"])
        nm.add_all_qubit_readout_error(ReadoutError([[1 - self.p01, self.p01], [self.p10, 1 - self.p10]]))
        return nm

    def transpiled(self, problem: ActiveSpaceProblem) -> list:
        import ffsim
        from qiskit.transpiler import generate_preset_pass_manager

        pm = generate_preset_pass_manager(optimization_level=1, basis_gates=["cx", "rz", "sx", "x"])
        pm.pre_init = ffsim.qiskit.PRE_INIT
        out = []
        for qc in self.base.circuits(problem):
            qc = pm.run(qc)
            qc.measure_all()
            out.append(qc)
        return out

    def sample(self, problem: ActiveSpaceProblem, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
        from qiskit_aer import AerSimulator

        n = problem.norb
        circuits = self.transpiled(problem)
        self.last_energy = getattr(self.base, "last_energy", None)
        sim = AerSimulator(method="statevector", noise_model=self.noise_model(), max_parallel_threads=self.threads)
        per = np.full(len(circuits), shots // len(circuits))
        per[: shots % len(circuits)] += 1
        xs = []
        for qc, k in zip(circuits, per):
            if k == 0:
                continue
            counts = sim.run(qc, shots=int(k), seed_simulator=int(rng.integers(2**31))).result().get_counts()
            xs += [int(key.replace(" ", ""), 2) for key, v in counts.items() for _ in range(v)]
        n_cx = [int(qc.count_ops().get("cx", 0)) for qc in circuits]
        self.last_counts = dict(n_circuits=len(circuits), n_cx_mean=float(np.mean(n_cx)),
                                depth_mean=float(np.mean([qc.depth() for qc in circuits])))
        x = np.array(xs, dtype=np.int64)
        rng.shuffle(x)
        return x & ((1 << n) - 1), x >> n


class ExternalSampler:
    """Samples from an external command, e.g. a script in another environment that runs circuits on a QPU.

    Every call writes the active-space problem of this call (in the orbitals the solver samples in) to
    ``<workdir>/call_<k>_in.npz`` (h1, eri, ecore, norb, nelec, ms2, isym, orbsym, shots, seed, call) and runs
    ``command <in.npz> <out.npz>``; the command writes the alpha and beta strings of every shot (int64 arrays ``a`` and
    ``b``, bit p = orbital p) to ``<out.npz>``. A failing command stops the calculation.
    """

    name = "external"

    def __init__(self, command: str, workdir: str | None = None):
        import shlex

        self.command = shlex.split(command)
        self.workdir = workdir
        self.calls = 0

    def sample(self, problem: ActiveSpaceProblem, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
        import os
        import subprocess
        from pathlib import Path

        d = Path(self.workdir or os.getcwd())
        d.mkdir(parents=True, exist_ok=True)
        k = self.calls
        self.calls += 1
        src, dst = d / f"call_{k:04d}_in.npz", d / f"call_{k:04d}_out.npz"
        np.savez(src, h1=problem.h1, eri=problem.eri, ecore=problem.ecore, norb=problem.norb, nelec=problem.nelec,
                 ms2=problem.ms2, isym=problem.isym, orbsym=np.asarray(problem.orbsym, int), shots=int(shots),
                 seed=int(rng.integers(2**31)), call=k)
        subprocess.run([*self.command, str(src), str(dst)], check=True)
        with np.load(dst) as z:
            a, b = np.asarray(z["a"], np.int64), np.asarray(z["b"], np.int64)
        if len(a) != len(b):
            raise RuntimeError(f"external sampler: {len(a)} alpha but {len(b)} beta strings")
        return a, b


def problem_from_npz(path) -> ActiveSpaceProblem:
    """The problem written by ExternalSampler (for the external command)."""
    with np.load(path) as z:
        return ActiveSpaceProblem(norb=int(z["norb"]), nelec=int(z["nelec"]), ms2=int(z["ms2"]),
                                  orbsym=[int(x) for x in z["orbsym"]], isym=int(z["isym"]), h1=np.array(z["h1"]),
                                  eri=np.array(z["eri"]), ecore=float(z["ecore"]))


def draw_samples(sampler, problem: ActiveSpaceProblem, shots: int, rng, noise=None,
                 weights=None) -> tuple[np.ndarray, np.ndarray]:
    """alpha/beta occupation strings (ints, bit p = orbital p) from a sampler, optionally with simulated noise.

    weights (several states): state-vector samplers with ``states`` (ExactStateSampler) give each
    state its share of the shots; others sample their one state (LUCJ: the ground state) or
    their own circuits (SqDRIFT: its references).
    """
    import ffsim

    if hasattr(sampler, "sample"):
        a, b = sampler.sample(problem, shots, rng)
    else:
        if weights is not None and len(weights) > 1 and hasattr(sampler, "states"):
            vecs, per = sampler.states(problem, len(weights)), split_shots(shots, weights)
        else:
            vecs, per = [sampler.state(problem)], [shots]
        parts = [ffsim.sample_state_vector(v, norb=problem.norb, nelec=problem.nelec_ab, shots=int(k),
                                           concatenate=False, bitstring_type=ffsim.BitstringType.INT, seed=rng)
                 for v, k in zip(vecs, per) if k > 0]
        a = np.concatenate([np.asarray(x[0]) for x in parts])
        b = np.concatenate([np.asarray(x[1]) for x in parts])
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if noise is not None:
        a, b = noise.apply(a, b, problem.norb, rng)
    return a, b


def _to_bits(x: np.ndarray, norb: int) -> np.ndarray:
    return ((x[:, None] >> np.arange(norb, dtype=np.int64)) & 1).astype(bool)


def _from_bits(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.int64) << np.arange(bits.shape[1], dtype=np.int64)).sum(axis=1)


@dataclass
class ReadoutDepolarizingNoise:
    """Simulated device noise on measured bitstrings (alpha block + beta block, 2n bits).

    fidelity: probability that a shot comes from the ideal circuit. Otherwise the shot is a
      uniformly random 2n-bit string: the global depolarizing channel, the usual proxy for deep
      circuits, with fidelity ~ prod_g (1 - eps_g) over the gates.
    p01, p10: readout error probabilities per bit for 0 -> 1 and 1 -> 0 (asymmetric on hardware).
    Neither channel conserves particle number; samples must be post-selected or recovered.
    """

    fidelity: float = 1.0
    p01: float = 0.0
    p10: float = 0.0
    name: str = "readout+depolarizing"

    def apply(self, a, b, norb: int, rng) -> tuple[np.ndarray, np.ndarray]:
        a, b = np.array(a, dtype=np.int64), np.array(b, dtype=np.int64)
        bad = rng.random(len(a)) >= self.fidelity
        a[bad] = rng.integers(0, 1 << norb, int(bad.sum()))
        b[bad] = rng.integers(0, 1 << norb, int(bad.sum()))
        out = []
        for x in (a, b):
            bits = _to_bits(x, norb)
            flip = np.where(bits, rng.random(bits.shape) < self.p10, rng.random(bits.shape) < self.p01)
            out.append(_from_bits(bits ^ flip))
        return out[0], out[1]


def _flip_weights(ratio: float, occ: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """Weights for flipping 0 -> 1 given the expected filling ``ratio`` and occupancies ``occ``
    (the S-CORE heuristic of qiskit-addon-sqd); 1 -> 0 uses (1 - ratio, 1 - occ)."""
    occ = np.asarray(occ, dtype=float)
    if ratio >= 1.0:
        return np.full_like(occ, eps)
    below = occ * eps / ratio if ratio > 0 else np.zeros_like(occ)
    slope = (1 - eps) / (1 - ratio)
    return np.clip(np.where(occ < ratio, below, occ * slope + 1 - slope), 0.0, 1.0)


def recover_bits(bits: np.ndarray, occ: np.ndarray, target: int, rng) -> np.ndarray:
    """Configuration recovery: flip bits of each row (shots x m) to Hamming weight ``target``,
    choosing which bits by their disagreement with the occupancies ``occ`` (per bit, 0..1)."""
    ratio = target / bits.shape[1]
    w01, w10 = _flip_weights(ratio, occ), _flip_weights(1 - ratio, 1 - np.asarray(occ))
    out = bits.copy()
    for k in np.flatnonzero(bits.sum(axis=1) != target):
        row = out[k]
        diff = int(row.sum()) - target
        cand = np.flatnonzero(row if diff > 0 else ~row)
        w = (w10 if diff > 0 else w01)[cand] + 1e-12
        idx = rng.choice(cand, size=abs(diff), replace=False, p=w / w.sum())
        row[idx] = ~row[idx]
    return out


def select_samples(a, b, problem: ActiveSpaceProblem, *, conserve: str, recovery: str, occupancies, rng):
    """Post-select or recover noisy samples.

    conserve="N": only the total electron number matters (spin-adapted solver: the spatial
    configuration is all that is used, so M_s errors are harmless); conserve="ab": N_alpha and
    N_beta separately (determinant solver).
    recovery="postselect" drops invalid shots; "score" corrects them with recover_bits using
    ``occupancies``: spatial occupation numbers n_p in 0..2 (e.g. the previous macroiteration's
    1-RDM diagonal), split evenly over the spins, or a tuple (n_p alpha, n_p beta) of spin-orbital
    occupations in 0..1; None -> from the valid shots.
    """
    n = problem.norb
    na, nb = problem.nelec_ab
    pa, pb = np.bitwise_count(a), np.bitwise_count(b)
    ok_n = pa + pb == problem.nelec
    ok_ab = (pa == na) & (pb == nb)
    stats = dict(n_shots=int(len(a)), n_valid_n=int(ok_n.sum()), n_valid_ab=int(ok_ab.sum()))
    ok = ok_n if conserve == "N" else ok_ab
    if recovery == "postselect" or ok.all():
        stats["n_used"] = int(ok.sum())
        return a[ok], b[ok], stats
    if recovery != "score":
        raise ValueError(f"unknown recovery {recovery!r}")
    if isinstance(occupancies, tuple):
        occ_a, occ_b = (np.clip(np.asarray(x, dtype=float), 0.0, 1.0) for x in occupancies)
    else:
        if occupancies is None:
            occ_sp = (_to_bits(a[ok], n).sum(0) + _to_bits(b[ok], n).sum(0)) / max(int(ok.sum()), 1)
            if not ok.any():
                occ_sp = np.full(n, problem.nelec / n)
        else:
            occ_sp = np.asarray(occupancies, dtype=float)
        occ_a = occ_b = np.clip(occ_sp / 2, 0.0, 1.0)
    bits_a, bits_b = _to_bits(a, n), _to_bits(b, n)
    if conserve == "N":
        fixed = recover_bits(np.hstack([bits_a, bits_b]), np.concatenate([occ_a, occ_b]), problem.nelec, rng)
        bits_a, bits_b = fixed[:, :n], fixed[:, n:]
    else:
        bits_a = recover_bits(bits_a, occ_a, na, rng)
        bits_b = recover_bits(bits_b, occ_b, nb, rng)
    stats["n_used"] = int(len(a))
    return _from_bits(bits_a), _from_bits(bits_b), stats


def recover_configuration(conf: np.ndarray, occupations: np.ndarray, nelec: int, rng, eps: float = 0.01) -> np.ndarray:
    """Bring a spatial configuration (0/1/2 per orbital) to ``nelec`` electrons, one electron at
    a time: remove from orbitals occupied beyond their occupation number n_p, add to orbitals
    occupied below it, choosing with probability ~ (disagreement)^2 + eps."""
    conf = conf.copy()
    while conf.sum() != nelec:
        if conf.sum() > nelec:
            cand = np.flatnonzero(conf > 0)
            w = np.maximum(conf[cand] - occupations[cand], 0.0) ** 2 + eps
            conf[rng.choice(cand, p=w / w.sum())] -= 1
        else:
            cand = np.flatnonzero(conf < 2)
            w = np.maximum(occupations[cand] - conf[cand], 0.0) ** 2 + eps
            conf[rng.choice(cand, p=w / w.sum())] += 1
    return conf


def select_configurations(a, b, problem: ActiveSpaceProblem, *, recovery: str, occupations, rng):
    """Spatial configurations of the samples for the spin-adapted solver.

    Only the total electron number has to be right (M_s errors are irrelevant for a
    configuration). recovery="postselect" drops the other shots; "score" repairs them at the
    configuration level with recover_configuration, using ``occupations`` (natural-orbital-like
    occupation numbers n_p, e.g. the previous macroiteration's 1-RDM diagonal; None -> mean
    occupations of the valid shots).
    Returns (configurations per used shot, stats).
    """
    n = problem.norb
    conf = (_to_bits(a, n).astype(np.int8) + _to_bits(b, n).astype(np.int8))
    na, nb = problem.nelec_ab
    pa, pb = np.bitwise_count(a), np.bitwise_count(b)
    ok = conf.sum(axis=1) == problem.nelec
    stats = dict(n_shots=int(len(a)), n_valid_n=int(ok.sum()), n_valid_ab=int(((pa == na) & (pb == nb)).sum()))
    if recovery == "postselect" or ok.all():
        stats["n_used"] = int(ok.sum())
        return conf[ok], stats
    if recovery != "score":
        raise ValueError(f"unknown recovery {recovery!r}")
    if occupations is None:
        occupations = conf[ok].mean(axis=0) if ok.any() else np.full(n, problem.nelec / n)
    occupations = np.asarray(occupations, dtype=float)
    fixed = conf.copy()
    for k in np.flatnonzero(~ok):
        fixed[k] = recover_configuration(conf[k], occupations, problem.nelec, rng)
    stats["n_used"] = int(len(a))
    return fixed, stats


def product_configurations(strings_a, strings_b, norb: int) -> np.ndarray:
    """Spatial configurations of the Cartesian product of unique alpha and beta strings
    (the configurations spanned by the determinant-SQD subspace)."""
    occ_a = _to_bits(np.unique(np.asarray(strings_a, dtype=np.int64)), norb).astype(np.int8)
    occ_b = _to_bits(np.unique(np.asarray(strings_b, dtype=np.int64)), norb).astype(np.int8)
    occ = (occ_a[:, None, :] + occ_b[None, :, :]).reshape(-1, norb)
    return np.unique(occ, axis=0).astype(int)


def n_determinants_of_configurations(confs: np.ndarray, nelec_ab: tuple[int, int]) -> int:
    """Number of determinants with the given (N_alpha, N_beta) on a set of configurations
    (the configuration-closed determinant space; spans all CSFs of every S >= |M_s|)."""
    from math import comb

    na = nelec_ab[0]
    confs = np.asarray(confs)
    n_open = (confs == 1).sum(axis=1)
    n_double = (confs == 2).sum(axis=1)
    return int(sum(comb(int(k), na - int(d)) if 0 <= na - d <= k else 0 for k, d in zip(n_open, n_double)))


def solve_determinant_list(problem: ActiveSpaceProblem, strings_a, strings_b, spin_sq: float | None = None,
                           shift: float = 0.1, tol: float = 1e-10, max_cycle: int = 1000, max_space: int = 30):
    """Lowest eigenvector in the span of exactly the given determinants (no alpha x beta product), of H or, with
    spin_sq, of H + shift (S^2 - spin_sq) as PySCF's fix_spin_ used by qiskit-addon-sqd. PySCF selected-CI code on
    the product of the unique strings as container, Davidson restricted to the listed determinants.

    Returns (<H> including the core energy, <S^2>, number of determinants).
    """
    from pyscf import ao2mo, fci, lib
    from pyscf.fci import direct_spin1, selected_ci

    dets = np.unique(np.stack([np.asarray(strings_a, np.int64), np.asarray(strings_b, np.int64)], axis=1), axis=0)
    ua, ia = np.unique(dets[:, 0], return_inverse=True)
    ub, ib = np.unique(dets[:, 1], return_inverse=True)
    norb, nelec, strs = problem.norb, problem.nelec_ab, (ua, ub)
    plain = selected_ci.SelectedCI()
    solver = plain if spin_sq is None else fci.addons.fix_spin_(selected_ci.SelectedCI(), ss=spin_sq, shift=shift)
    h2e = ao2mo.restore(1, direct_spin1.absorb_h1e(problem.h1, problem.eri, norb, nelec, .5), norb)
    link = selected_ci._all_linkstr_index(strs, norb, nelec)

    def hop(ci, x):
        v = np.zeros((len(ua), len(ub)))
        v[ia, ib] = x
        return np.asarray(ci.contract_2e(h2e, selected_ci._as_SCIvector(v, strs), norb, nelec, link))[ia, ib]

    hdiag = selected_ci.make_hdiag(problem.h1, problem.eri, strs, norb, nelec).reshape(len(ua), len(ub))[ia, ib]
    x0 = np.zeros(len(dets))
    x0[np.argmin(hdiag)] = 1.0
    _, c = lib.davidson(lambda x: hop(solver, x), x0, lambda x, e, *a: x / (hdiag - e + 1e-4), tol=tol,
                        max_cycle=max_cycle, max_space=max_space)
    c = c / np.linalg.norm(c)
    v = np.zeros((len(ua), len(ub)))
    v[ia, ib] = c
    ss = plain.spin_square(selected_ci._as_SCIvector(v, strs), norb, nelec)[0]
    return float(c @ hop(plain, c) + problem.ecore), float(ss), len(dets)


def determinant_sqd_strings(a, b, nelec_ab: tuple[int, int], symmetrize_spin: bool = True):
    """Unique alpha/beta strings of the determinant-SQD subspace (qiskit-addon-sqd convention:
    for N_alpha == N_beta the two sets are merged and used for both spins)."""
    ua, ub = np.unique(a), np.unique(b)
    if symmetrize_spin and nelec_ab[0] == nelec_ab[1]:
        ua = ub = np.union1d(ua, ub)
    return ua, ub


@dataclass
class SQDCSFSolver(Solver):
    """Sample -> configurations -> spin-adapted (GUGA) subspace diagonalisation, per macroiteration.

    accumulate: keep the union of all configurations sampled so far (the configuration labels
      refer to the current orbitals each time; carrying them over stabilises the loop, cf. LASSQD).
    configuration_set: "sampled" (the configurations of the samples) or "product" (all
      configurations of the alpha x beta string product, i.e. those the determinant-SQD space
      touches).
    noise, recovery: simulated device noise on the bitstrings and its treatment. Only the total
      electron number is enforced (see select_samples); "score" recovery uses the 1-RDM diagonal
      of the previous macroiteration.
    extra_spins: further values of 2S solved on the same configurations each iteration (energies
      only; the orbitals are optimised for the target spin problem.ms2).
    prune, prune_patience: with accumulate, drop an old configuration once its weight sum |c|^2
      has been below `prune` in `prune_patience` consecutive solutions without being sampled again
      (keeps the pool consistent with the current orbitals; patience > 1 avoids dropping and
      re-adding the same configurations). prune None: keep everything.
    final_shots: number of shots for the call after convergence (ifinal = 1, only known through the
      socket transport, which sets `request_info`); None: same as `shots`.
    Several states (nroots > 1, state-averaged CASSCF): the exact samplers split the shots over
      the states by their weights in the average (state_weights; equal without the socket's
      request), SqDRIFT over its references; one subspace holds all states; recovery uses the
      averaged occupations, and pruning drops a configuration only if it is below `prune` in
      every averaged state.
    Samplers with ``sample_configurations`` (GUGAExactSampler) bypass bit strings entirely.
    sector: keep only the configurations of one sector of the Z2 symmetries that are diagonal in the current orbitals
      (z2_symmetry_labels, found from the integrals in every call: the irreps of an abelian point group, also when the
      calculation itself runs without symmetry, as the Fe2S2 inputs (C2h)). None: off; "reference": the sector of the
      reference_occupation determinant (closed shell: the totally symmetric sector 0); "lowest": every sector present
      is solved and the lowest kept; an int: that sector. CSFs of other sectors cannot couple to the target state, so
      this only removes dead weight from the subspace. The pool keeps all configurations.
    freeze_tol, freeze_after: once the energy changed by less than freeze_tol (Eh) in freeze_after consecutive calls,
      the subspace is frozen: no new samples, no pruning, so the CASSCF iterations finish on a fixed CI space (with
      pruning and a broad sampler the pool otherwise keeps changing and the loop does not converge, notes §12d).
      None: never freeze.
    natural_orbitals: sample and solve in the natural orbitals of the previous solution instead of the orbitals
      OpenMolcas passes (integrals rotated in, RDMs rotated back; the energy is invariant under active-active
      rotations). OpenMolcas rotates the active orbitals of an external solver to natural orbitals only after
      convergence, so during the iterations the loop keeps the character of its start orbitals (notes §12d); a
      sampled wave function can be far less compact there (Fe2S2 from UHF natural orbitals: ~550 instead of ~120
      configurations per 1000 shots). The rotation stays within irreps, new natural orbitals are matched to the
      previous ones by overlap so that kept configurations keep their meaning, and the first call solves twice
      (once in the given orbitals for a density, then in its natural orbitals with a fresh pool).
    freeze_basis: with natural_orbitals and freeze_tol: once the subspace is frozen, keep the working orbitals as well
      (the last rotation from the given orbitals), so that the configuration list and its orbitals stay fixed and only
      the CASSCF orbital optimisation is left. Otherwise the working orbitals keep following the natural orbitals in
      small steps and RASSCF converges slowly (Fe2S2 C2h: 25 more iterations for 7 μEh, notes §12d item 10).
    """

    sampler: object
    shots: int = 1000
    seed: int = 0
    accumulate: bool = False
    configuration_set: str = "sampled"
    noise: object | None = None
    recovery: str = "postselect"
    extra_spins: tuple = ()
    subspace_solver: NECIGUGASubspaceSolver | None = None
    pool_file: str | None = None
    prune: float | None = None
    prune_patience: int = 1
    final_shots: int | None = None
    sector: int | str | None = None
    freeze_tol: float | None = None
    freeze_after: int = 3
    natural_orbitals: bool = False
    freeze_basis: bool = True
    history: list = field(default_factory=list)
    name: str = "sqd-csf"

    def _sector_filter(self, problem: ActiveSpaceProblem, confs: np.ndarray, backend, nroots: int):
        """(configurations of the target sector, info) for the `sector` option."""
        import copy

        labels, broken = z2_symmetry_labels(problem)
        sec = configuration_sectors(confs, labels)
        if self.sector == "reference":
            occ = np.asarray(reference_occupation(problem), int)
            target = int(configuration_sectors(occ[:problem.norb] + occ[problem.norb:], labels)[0])
        elif self.sector == "lowest":
            trial = copy.copy(backend)
            trial.rdms, trial.configuration_weights = False, False
            energies = {}
            for s in np.unique(sec):
                trial.configurations = confs[sec == s]
                try:
                    energies[int(s)] = float(trial.solve(problem, nroots=nroots).energies[0])
                except RuntimeError:  # no CSF of the target spin in this sector
                    pass
            target = min(energies, key=energies.get)
        else:
            target = int(self.sector)
        kept = confs[sec == target]
        if len(kept) == 0:
            raise RuntimeError(f"no sampled configuration in symmetry sector {target}")
        info = dict(target=target, labels=labels.tolist(), largest_breaking_integral=broken,
                    n_configurations_all=int(len(confs)), n_configurations_kept=int(len(kept)))
        return kept, info

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._pool: np.ndarray | None = None
        self._strings: tuple[np.ndarray, np.ndarray] | None = None
        self._occupancies: np.ndarray | None = None
        self._below: dict = {}  # configuration -> consecutive solutions below `prune`
        self._frozen = False  # freeze_tol reached: fixed subspace
        self._U: np.ndarray | None = None  # natural_orbitals: working orbitals (columns) in the given orbitals
        self._dm1_prev: np.ndarray | None = None  # natural_orbitals: last state-averaged 1-RDM, given orbitals
        self.request_info: dict = {}  # iter / actual_iter / ifinal, set by the socket server

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        if not self.natural_orbitals:
            return self._solve_core(problem, nroots)
        import dataclasses

        weights = state_weights(nroots, self.request_info)
        if self._dm1_prev is None:  # first call: a density from the given orbitals, then start afresh in its NOs
            first = self._solve_core(problem, nroots)
            self._dm1_prev = sum(w * d for w, d in zip(weights, first.dm1))
            self._pool, self._strings, self._below, self._occupancies = None, None, {}, None
        basis_frozen = self.freeze_basis and self._frozen and self._U is not None
        u = self._U if basis_frozen else _natural_orbital_rotation(self._dm1_prev, problem.orbsym, self._U)
        h1 = u.T @ problem.h1 @ u
        eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", problem.eri, u, u, u, u, optimize=True)
        res = self._solve_core(dataclasses.replace(problem, h1=h1, eri=eri, orbital_energies={}), nroots)
        res.dm1 = [u @ d @ u.T for d in res.dm1]
        res.dm2 = [np.einsum("ijkl,pi,qj,rk,sl->pqrs", d, u, u, u, u, optimize=True) for d in res.dm2]
        self._dm1_prev = sum(w * d for w, d in zip(weights, res.dm1))
        off = self._dm1_prev - np.diag(np.diag(self._dm1_prev))
        res.metadata["natural_orbitals"] = dict(
            change=None if self._U is None else float(np.abs(np.abs(u.T @ self._U) - np.eye(len(u))).max()),
            offdiag_given=float(np.abs(off).max()), basis_frozen=bool(basis_frozen))
        self._U = u
        return res

    def _solve_core(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        import copy
        import dataclasses

        shots = self.shots
        if self.final_shots and self.request_info.get("ifinal") == 1:
            shots = self.final_shots
        ua = ub = None
        weights = state_weights(nroots, self.request_info)
        multi = weights if nroots > 1 else None
        if self._frozen:  # fixed subspace: no new samples
            fresh = np.empty((0, problem.norb), dtype=int)
            sample_stats = dict(n_shots=0, n_used=0)
            if self._strings is not None:
                ua, ub = self._strings
        elif hasattr(self.sampler, "sample_configurations"):
            if self.noise is not None or self.configuration_set != "sampled":
                raise ValueError("configuration samplers work with configuration_set='sampled' and no bit-string noise")
            fresh, counts = self.sampler.sample_configurations(problem, shots, self.rng, weights=multi)
            sample_stats = dict(n_shots=int(shots), n_used=int(shots))
        else:
            a, b = draw_samples(self.sampler, problem, shots, self.rng, self.noise, weights=multi)
            conf_shots, sample_stats = select_configurations(a, b, problem, recovery=self.recovery,
                                                             occupations=self._occupancies, rng=self.rng)
            if len(conf_shots) == 0:
                raise RuntimeError("no sample with the right electron number survived post-selection")
            fresh = np.unique(conf_shots, axis=0).astype(int)
            # determinant-SQD bookkeeping on the same samples (strings with the right N_alpha, N_beta)
            ok_ab = (np.bitwise_count(a) == problem.nelec_ab[0]) & (np.bitwise_count(b) == problem.nelec_ab[1])
            ua, ub = determinant_sqd_strings(a[ok_ab], b[ok_ab], problem.nelec_ab)
            if self.accumulate and self._strings is not None:
                ua, ub = np.union1d(ua, self._strings[0]), np.union1d(ub, self._strings[1])
                if problem.nelec_ab[0] == problem.nelec_ab[1]:
                    ua = ub = np.union1d(ua, ub)
            self._strings = (ua, ub)
        n_new = len(fresh)
        n_pruned = 0
        if self._frozen:
            confs = self._pool
        elif self.configuration_set == "product":
            confs = product_configurations(ua, ub, problem.norb)
        else:
            confs = fresh
            if self.accumulate and self._pool is not None:
                old = self._pool
                if self.prune is not None:
                    fresh_keys = {c.tobytes() for c in fresh.astype(np.int64)}
                    keep = np.array([self._below.get(c.tobytes(), 0) < self.prune_patience or c.tobytes() in fresh_keys
                                     for c in old.astype(np.int64)], bool)
                    n_pruned = int((~keep).sum())
                    old = old[keep]
                confs = np.unique(np.vstack([old, fresh]), axis=0)
        self._pool = confs
        backend = self.subspace_solver or NECIGUGASubspaceSolver()
        sector_info = None
        if self.sector is not None:
            used, sector_info = self._sector_filter(problem, confs, backend, nroots)
        else:
            used = confs
        backend.configurations = used
        if self.prune is not None:
            backend.configuration_weights = True
        res = backend.solve(problem, nroots=nroots)
        self._occupancies = sum(w * np.diag(d) for w, d in zip(weights, res.dm1))
        if self.prune is not None and backend.last_configuration_weights is not None and not self._frozen:
            roots = backend.last_configuration_weights_roots if nroots > 1 else [backend.last_configuration_weights]
            conf_weight = {}  # largest weight over the averaged states
            for (wc, ww), sw in zip(roots, weights):
                if sw == 0:
                    continue
                for c, w in zip(wc, ww):
                    key = c.astype(np.int64).tobytes()
                    conf_weight[key] = max(conf_weight.get(key, 0.0), float(w))
            fresh_keys = {c.tobytes() for c in fresh.astype(np.int64)}
            below = {}
            for c in confs.astype(np.int64):
                key = c.tobytes()
                low = key not in fresh_keys and conf_weight.get(key, 0.0) < self.prune  # no CSF in the target irrep: weight 0
                below[key] = self._below.get(key, 0) + 1 if low else 0
            self._below = below

        ladder = {}
        energy_only = copy.copy(backend)
        energy_only.rdms = False  # OpenMolcas needs RDMs only for the target spin
        for stot in self.extra_spins:
            if stot == problem.ms2:
                continue
            try:
                r = energy_only.solve(dataclasses.replace(problem, ms2=int(stot)))
                ladder[int(stot)] = dict(energy=float(r.energies[0]), n_csfs=int(r.metadata.get("n_csfs", -1)))
            except RuntimeError:
                ladder[int(stot)] = dict(energy=None, n_csfs=0)
        if self.pool_file:
            np.savez(self.pool_file, configurations=confs, strings_a=np.array([] if ua is None else ua),
                     strings_b=np.array([] if ub is None else ub))
        info = dict(sampler=self.sampler.name, shots=int(shots), n_roots=int(nroots), n_sampled_configurations=int(n_new),
                    n_configurations=int(len(confs)), n_csfs=int(res.metadata.get("n_csfs", -1)), n_pruned=n_pruned,
                    n_det_closure=n_determinants_of_configurations(confs, problem.nelec_ab),
                    n_det_product=None if ua is None else int(len(ua) * len(ub)), configuration_set=self.configuration_set,
                    sampler_energy=getattr(self.sampler, "last_energy", None),
                    sampler_init=getattr(self.sampler, "last_init", None), **sample_stats)
        if ladder:
            info["spin_ladder"] = ladder
        if sector_info is not None:
            info["sector"] = sector_info
        if self.freeze_tol is not None:
            info["frozen"] = self._frozen
        self.history.append({**info, "energy": float(res.energies[0])})
        if self.freeze_tol is not None and not self._frozen and len(self.history) > self.freeze_after:
            e = [h["energy"] for h in self.history[-(self.freeze_after + 1):]]
            self._frozen = all(abs(x - y) < self.freeze_tol for x, y in zip(e[1:], e[:-1]))
        res.metadata.update(info)
        return res


@dataclass
class SQDDetSolver(Solver):
    """Determinant SQD. subspace="product" (the baseline of qiskit-addon-sqd): the Cartesian
    product of the unique sampled alpha and beta strings (merged for N_alpha == N_beta),
    diagonalised with PySCF selected CI and a spin penalty for the target S. subspace="sampled":
    only the sampled determinants themselves, diagonalised with the NECI-based subspace solver
    (determinant basis, no spin constraint; <S^2> from the RDMs). Same sampling, noise and
    accumulation options as SQDCSFSolver, but N_alpha and N_beta must both be right for a sample
    to be used; configuration recovery uses the alpha and beta orbital occupations of the
    previous solve. freeze_tol, freeze_after: as in SQDCSFSolver (no new samples once the energy
    changed by less than freeze_tol (Eh) in freeze_after consecutive calls; None: never freeze).
    """

    sampler: object
    shots: int = 1000
    seed: int = 0
    accumulate: bool = False
    noise: object | None = None
    recovery: str = "postselect"
    subspace: str = "product"
    freeze_tol: float | None = None
    freeze_after: int = 3
    history: list = field(default_factory=list)
    name: str = "sqd-det"

    def __post_init__(self):
        if self.subspace not in ("product", "sampled"):
            raise ValueError(f"subspace must be 'product' or 'sampled', not {self.subspace!r}")
        self.rng = np.random.default_rng(self.seed)
        self._strings: tuple[np.ndarray, np.ndarray] | None = None
        self._dets: np.ndarray | None = None
        self._occupancies: tuple[np.ndarray, np.ndarray] | None = None
        self._neci = NECIGUGASubspaceSolver() if self.subspace == "sampled" else None
        self._frozen = False  # freeze_tol reached: fixed subspace

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        if nroots != 1:
            raise NotImplementedError("one root")
        if self._frozen:  # fixed subspace: no new samples
            a = b = np.empty(0, dtype=np.int64)
            sample_stats = dict(n_shots=0, n_used=0)
        else:
            a, b = draw_samples(self.sampler, problem, self.shots, self.rng, self.noise)
            a, b, sample_stats = select_samples(a, b, problem, conserve="ab", recovery=self.recovery,
                                                occupancies=self._occupancies, rng=self.rng)
            if len(a) == 0:
                raise RuntimeError("no sample with the right N_alpha, N_beta survived post-selection")
        solve = self._solve_sampled if self.subspace == "sampled" else self._solve_product
        res, info = solve(problem, a, b)
        info = dict(solver=self.name, subspace=self.subspace, sampler=self.sampler.name, shots=self.shots, **info,
                    **sample_stats)
        if self.freeze_tol is not None:
            info["frozen"] = self._frozen
        self.history.append({**info, "energy": float(res.energies[0])})
        if self.freeze_tol is not None and not self._frozen and len(self.history) > self.freeze_after:
            e = [h["energy"] for h in self.history[-(self.freeze_after + 1):]]
            self._frozen = all(abs(x - y) < self.freeze_tol for x, y in zip(e[1:], e[:-1]))
        res.metadata.update(info)
        return res

    def _solve_product(self, problem: ActiveSpaceProblem, a, b) -> tuple[SolverResult, dict]:
        from qiskit_addon_sqd.fermion import solve_fermion

        from omq.solvers.base import energy_from_rdms

        if self._frozen:
            ua, ub = self._strings
        else:
            ua, ub = determinant_sqd_strings(a, b, problem.nelec_ab)
            if self.accumulate and self._strings is not None:
                ua, ub = np.union1d(ua, self._strings[0]), np.union1d(ub, self._strings[1])
                if problem.nelec_ab[0] == problem.nelec_ab[1]:
                    ua = ub = np.union1d(ua, ub)
        self._strings = (ua, ub)
        s = problem.ms2 / 2
        _, state, _, spin_sq = solve_fermion((ua, ub), problem.h1, problem.eri, spin_sq=s * (s + 1))
        dm1 = np.asarray(state.rdm(rank=1, spin_summed=True))
        dm2 = np.asarray(state.rdm(rank=2, spin_summed=True))
        self._occupancies = tuple(np.asarray(x).copy() for x in state.orbital_occupancies())
        info = dict(n_det_product=int(len(ua) * len(ub)), n_determinants=int(len(ua) * len(ub)),
                    n_strings_a=int(len(ua)), n_strings_b=int(len(ub)), spin_square=float(spin_sq),
                    n_configurations=int(len(product_configurations(ua, ub, problem.norb))))
        return SolverResult(np.array([energy_from_rdms(problem, dm1, dm2)]), [dm1], [dm2]), info

    def _solve_sampled(self, problem: ActiveSpaceProblem, a, b) -> tuple[SolverResult, dict]:
        if self._frozen:
            dets = self._dets
        else:
            dets = np.unique(np.stack([np.asarray(a, np.int64), np.asarray(b, np.int64)], axis=1), axis=0)
            if self.accumulate and self._dets is not None:
                dets = np.unique(np.concatenate([self._dets, dets]), axis=0)
        self._dets = dets
        r = self._neci.solve_determinant_space(problem, dets[:, 0], dets[:, 1])
        self._occupancies = (np.array(r.metadata["occupancies_alpha"][0]), np.array(r.metadata["occupancies_beta"][0]))
        info = dict(n_determinants=int(r.metadata["n_determinants"]), n_sampled_determinants=int(len(dets)),
                    spin_square=float(r.metadata["spin_squares"][0]), n_configurations=int(r.metadata["n_configurations"]))
        return SolverResult(r.energies, r.dm1, r.dm2), info
