"""Exact reference solver: PySCF FCI in the (N_alpha, N_beta, irrep) sector with a spin penalty."""

from __future__ import annotations

import numpy as np

from omq.conventions import ActiveSpaceProblem
from omq.solvers.base import Solver, SolverResult, energy_from_rdms


def spin_fci(problem: ActiveSpaceProblem, nroots: int = 1, conv_tol: float = 1e-12, residual_tol: float = 1e-6,
             ci0=None):
    """Lowest ``nroots`` FCI states of the target S and irrep: (solver, energies, civecs).

    Near-degenerate spin ladders (e.g. Fe2S2, ~1 mEh spacings) need a larger Davidson space and
    more iterations than the PySCF defaults; the result is checked through the H residual,
    because ``converged`` is not reliable through the symmetry + spin-penalty wrappers.
    ci0: start vectors for the Davidson (e.g. the solution of the previous CASSCF iteration); the result is checked
    the same way.
    """
    from pyscf import fci

    solver = fci.direct_spin1_symm.FCI()
    solver.conv_tol = conv_tol
    solver.conv_tol_residual = 1e-10  # default ~sqrt(conv_tol) leaves ~1e-7 errors in the RDMs
    solver.max_space = 30
    solver.max_cycle = 1000
    solver.nroots = nroots
    s = problem.ms2 / 2
    fci.addons.fix_spin_(solver, ss=s * (s + 1), shift=0.05)
    # OpenMolcas irreps multiply as (i-1) XOR (j-1), the same group structure as PySCF irrep ids.
    orbsym = np.asarray(problem.orbsym) - 1
    nelec = problem.nelec_ab
    e, civecs = solver.kernel(
        problem.h1, problem.eri, problem.norb, nelec, ecore=problem.ecore, orbsym=orbsym, wfnsym=problem.isym, ci0=ci0
    )
    if nroots == 1:
        e, civecs = [e], [civecs]
    h2e = fci.direct_spin1.absorb_h1e(problem.h1, problem.eri, problem.norb, nelec, 0.5)
    for ek, c in zip(e, civecs):
        res = fci.direct_spin1.contract_2e(h2e, c, problem.norb, nelec) - (ek - problem.ecore) * c
        ss = fci.spin_op.spin_square0(c, problem.norb, nelec)[0]
        if np.linalg.norm(res) > residual_tol or abs(ss - s * (s + 1)) > 1e-6:
            raise RuntimeError(f"PySCF FCI not converged: |r| = {np.linalg.norm(res):.2e}, <S^2> = {ss:.6f}")
    return solver, list(e), list(civecs)


class PySCFFCISolver(Solver):
    name = "pyscf-fci"

    def __init__(self, conv_tol: float = 1e-12, warm_start: bool = False):
        self.conv_tol = conv_tol
        # warm_start: start the Davidson from the previous call's CI vectors when the space is the same (same orbital
        # count, electrons, irreps, roots); the CASSCF orbitals change little between iterations, so this saves
        # Davidson iterations in large spaces. Results are checked as without it (spin_fci).
        self.warm_start = warm_start
        self._last = None

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        key = (problem.norb, problem.nelec_ab, tuple(problem.orbsym), problem.isym, nroots)
        ci0 = self._last[1] if self.warm_start and self._last is not None and self._last[0] == key else None
        solver, e, civecs = spin_fci(problem, nroots, self.conv_tol, ci0=ci0)
        if self.warm_start:
            self._last = (key, [np.asarray(c) for c in civecs])
        nelec = problem.nelec_ab
        dm1s, dm2s = [], []
        for c in civecs:
            dm1, dm2 = solver.make_rdm12(c, problem.norb, nelec)
            dm1s.append(dm1)
            dm2s.append(dm2)
        energies = np.array([energy_from_rdms(problem, d1, d2) for d1, d2 in zip(dm1s, dm2s)])
        return SolverResult(energies, dm1s, dm2s, metadata={"solver": self.name, "e_kernel": list(map(float, e)),
                                                              "warm_start": ci0 is not None})
