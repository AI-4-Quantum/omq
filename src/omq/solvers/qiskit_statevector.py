"""Stage-2 solver: exact eigenstates of the Jordan-Wigner qubit Hamiltonian, RDMs measured with a Qiskit Estimator.

Purpose: validate the qubit mapping and the RDM-measurement path that VQE/SQD will use,
independently of any approximation in the state. Qubit layout (ffsim convention):
qubit p = alpha orbital p, qubit norb + p = beta orbital p; computational-basis index
bit k = qubit k (Qiskit little-endian).

The RDMs are obtained from expectation values of the Hermitian parts (A + A^+)/2 of the
excitation operators, which equal <A> for real wavefunctions -- the same observables a
hardware Estimator would measure.
"""

from __future__ import annotations

import numpy as np

from omq.conventions import ActiveSpaceProblem
from omq.solvers.base import Solver, SolverResult, energy_from_rdms


def sector_indices(norb: int, nalpha: int, nbeta: int, orbsym=None, irrep: int | None = None) -> np.ndarray:
    """Computational-basis indices with the given alpha/beta electron numbers (and point-group irrep).

    ``orbsym`` are 1-based OpenMolcas labels; ``irrep`` is 0-based. The irrep of a determinant is the
    XOR of (label - 1) over all occupied spin orbitals.
    """
    idx = np.arange(1 << (2 * norb), dtype=np.int64)
    alpha = idx & ((1 << norb) - 1)
    beta = idx >> norb
    mask = (np.bitwise_count(alpha) == nalpha) & (np.bitwise_count(beta) == nbeta)
    idx = idx[mask]
    if orbsym is not None and irrep is not None:
        sym = np.zeros(len(idx), dtype=np.int64)
        for p, label in enumerate(orbsym):
            occ = ((idx >> p) & 1) ^ ((idx >> (norb + p)) & 1)  # doubly occupied orbitals cancel
            sym ^= occ * (label - 1)
        idx = idx[sym == irrep]
    return idx


def spin_square_operator(norb: int):
    import ffsim
    from ffsim import cre_a, cre_b, des_a, des_b

    terms: dict = {}

    def add(key, val):
        terms[key] = terms.get(key, 0.0) + val

    for p in range(norb):
        for q in range(norb):
            add((cre_b(p), des_a(p), cre_a(q), des_b(q)), 1.0)  # S_- S_+
            for s1, c1, d1 in ((1.0, cre_a, des_a), (-1.0, cre_b, des_b)):  # S_z^2
                for s2, c2, d2 in ((1.0, cre_a, des_a), (-1.0, cre_b, des_b)):
                    add((c1(p), d1(p), c2(q), d2(q)), 0.25 * s1 * s2)
        add((cre_a(p), des_a(p)), 0.5)  # + S_z
        add((cre_b(p), des_b(p)), -0.5)
    return ffsim.FermionOperator(terms)


class QiskitStatevectorSolver(Solver):
    name = "qiskit-statevector"

    def __init__(self, estimator=None, s2_tol: float = 1e-6, max_dense_dim: int = 4000):
        # estimator=None: exact expectation values via Statevector (fast path). Any BaseEstimatorV2 can be
        # passed instead; note that qiskit's StatevectorEstimator re-simulates the circuit for every
        # observable of a broadcast pub (qiskit 2.5), which is very slow for ~10^3 RDM observables.
        self.estimator = estimator
        self.s2_tol = s2_tol
        self.max_dense_dim = max_dense_dim

    # -- state preparation (exact) -------------------------------------------------
    def _eigenstates(self, problem: ActiveSpaceProblem, nroots: int):
        import ffsim
        import scipy.sparse.linalg as sla

        n = problem.norb
        na, nb = problem.nelec_ab
        jw = ffsim.qiskit.jordan_wigner
        ham = ffsim.MolecularHamiltonian(problem.h1, problem.eri, constant=problem.ecore)
        h_q = jw(ffsim.fermion_operator(ham), norb=n)
        s2_q = jw(spin_square_operator(n), norb=n)
        idx = sector_indices(n, na, nb, problem.orbsym, problem.isym)
        h = h_q.to_matrix(sparse=True).tocsr()[idx][:, idx]
        s2 = s2_q.to_matrix(sparse=True).tocsr()[idx][:, idx]
        target = (problem.ms2 / 2) * (problem.ms2 / 2 + 1)

        k = min(len(idx), nroots + 6)
        while True:
            if len(idx) <= self.max_dense_dim:
                w, v = np.linalg.eigh(h.toarray().real)
                w, v = w[:k], v[:, :k]
            else:
                w, v = sla.eigsh(h.real, k=k, which="SA", tol=1e-12)
                order = np.argsort(w)
                w, v = w[order], v[:, order]
            s2vals = np.einsum("ik,ik->k", v, (s2 @ v).real)
            keep = np.abs(s2vals - target) < self.s2_tol
            if keep.sum() >= nroots or k >= len(idx):
                break
            k = min(len(idx), 2 * k)
        if keep.sum() < nroots:
            raise RuntimeError(f"found only {keep.sum()} states with <S^2> = {target}")
        states = []
        for col in np.flatnonzero(keep)[:nroots]:
            psi = np.zeros(1 << (2 * n))
            psi[idx] = v[:, col]
            states.append(psi)
        return states, h_q

    # -- measurement ---------------------------------------------------------------
    @staticmethod
    def _rdm_observables(norb: int):
        """Hermitian parts of the spin-resolved 1- and 2-RDM operators, reduced by permutational symmetry."""
        import ffsim
        from ffsim import cre_a, cre_b, des_a, des_b

        ops, slots = [], []
        spin = {"a": (cre_a, des_a), "b": (cre_b, des_b)}
        for s in "ab":
            c, d = spin[s]
            for p in range(norb):
                for q in range(p + 1):
                    ops.append((c(p), d(q)))
                    slots.append(("1" + s, (p, q)))
        seen = set()
        for blk in ("aa", "ab", "bb"):
            (c1, d1), (c2, d2) = spin[blk[0]], spin[blk[1]]
            for p in range(norb):
                for q in range(norb):
                    for r in range(norb):
                        for s_ in range(norb):
                            if blk[0] == blk[1] and (p == r or q == s_):
                                continue  # Pauli zeros
                            cands = [(p, q, r, s_), (q, p, s_, r)]  # Hermiticity of real RDM
                            if blk[0] == blk[1]:
                                cands += [(r, s_, p, q), (s_, r, q, p)]  # particle exchange
                            key = (blk, min(cands))
                            if key in seen:
                                continue
                            seen.add(key)
                            ops.append((c1(p), c2(r), d2(s_), d1(q)))
                            slots.append((blk, (p, q, r, s_)))
        observables = []
        for term in ops:
            terms = {term: 0.5}
            for k, v in ffsim.FermionOperator({term: 1.0}).adjoint().items():
                terms[k] = terms.get(k, 0.0) + 0.5 * v
            observables.append(ffsim.FermionOperator(terms))
        return observables, slots

    def _measure_rdms(self, psi: np.ndarray | None, norb: int, circuit=None):
        """Spin-resolved RDMs of the state ``psi`` (qubit statevector) or of the state prepared by ``circuit``."""
        import ffsim
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import StatePreparation

        if not hasattr(self, "_obs_cache") or self._obs_cache[0] != norb:
            fops, slots = self._rdm_observables(norb)
            paulis = [ffsim.qiskit.jordan_wigner(op, norb=norb).simplify() for op in fops]
            paulis = [p.__class__(p.paulis, p.coeffs.real) for p in paulis]
            self._obs_cache = (norb, paulis, slots)
        _, paulis, slots = self._obs_cache

        if self.estimator is None:
            from qiskit.quantum_info import Statevector

            sv = Statevector(psi) if circuit is None else Statevector(circuit)
            evs = np.array([sv.expectation_value(p).real for p in paulis])
        else:
            if circuit is None:
                circuit = QuantumCircuit(2 * norb)
                circuit.append(StatePreparation(psi), range(2 * norb))
            evs = np.asarray(self.estimator.run([(circuit, paulis)]).result()[0].data.evs)

        n = norb
        d1 = {"a": np.zeros((n, n)), "b": np.zeros((n, n))}
        d2 = {b: np.zeros((n,) * 4) for b in ("aa", "ab", "bb")}
        for (blk, ind), val in zip(slots, evs):
            if blk.startswith("1"):
                p, q = ind
                d1[blk[1]][p, q] = d1[blk[1]][q, p] = val
                continue
            p, q, r, s = ind
            images = [(p, q, r, s), (q, p, s, r)]
            if blk in ("aa", "bb"):
                images += [(r, s, p, q), (s, r, q, p)]
            for im in images:
                d2[blk][im] = val
        return d1, d2

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        states, h_q = self._eigenstates(problem, nroots)
        dm1s, dm2s, e_meas = [], [], []
        for psi in states:
            d1, d2 = self._measure_rdms(psi, problem.norb)
            dm1s.append(d1["a"] + d1["b"])
            dm2s.append(d2["aa"] + d2["bb"] + d2["ab"] + d2["ab"].transpose(2, 3, 0, 1))
            e_meas.append(float(np.real(np.vdot(psi, h_q.to_matrix(sparse=True) @ psi))))
        energies = np.array([energy_from_rdms(problem, d1, d2) for d1, d2 in zip(dm1s, dm2s)])
        return SolverResult(
            energies, dm1s, dm2s, metadata={"solver": self.name, "e_hamiltonian_expectation": e_meas}
        )
