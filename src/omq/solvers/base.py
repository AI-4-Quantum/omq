"""Solver contract shared by all active-space solvers.

A solver instance lives for the whole CASSCF run, so it may keep state between
macroiterations (warm starts, transpiled circuits, determinant pools, ...).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from omq.conventions import ActiveSpaceProblem


@dataclass
class SolverResult:
    """Per-root results in the PySCF spin-free convention (see ``omq.conventions``).

    energies: total energies including the core energy, shape (nroots,)
    dm1[k]:   D_pq = sum_sigma <p_sigma^+ q_sigma>, shape (norb, norb)
    dm2[k]:   Gamma_pqrs = sum_{sigma,tau} <p_sigma^+ r_tau^+ s_tau q_sigma>, shape (norb,)*4
    """

    energies: np.ndarray
    dm1: list[np.ndarray]
    dm2: list[np.ndarray]
    metadata: dict = field(default_factory=dict)

    @property
    def nroots(self) -> int:
        return len(self.energies)


class Solver(ABC):
    name: str = "abstract"

    @abstractmethod
    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        """Return the ``nroots`` lowest states of the target spin and irrep of ``problem``."""


def energy_from_rdms(problem: ActiveSpaceProblem, dm1: np.ndarray, dm2: np.ndarray) -> float:
    return float(
        problem.ecore + np.einsum("pq,pq", problem.h1, dm1) + 0.5 * np.einsum("pqrs,pqrs", problem.eri, dm2)
    )


def spin_square_from_rdms(dm2: np.ndarray, nelec: int) -> float:
    """<S^2> from the spin-free 2-RDM, dm2[p,q,r,s] = sum_st <a+_ps a+_rt a_st a_qs> (PySCF):
    S^2 = 3N/4 - N(N-1)/4 + (1/2) sum_(i!=j) P_ij(spin exchange), and the spin-exchange sum is
    -sum_pq dm2[p,q,q,p], while sum_pq dm2[p,p,q,q] = N(N-1)."""
    return float(-0.5 * np.einsum("pqqp", dm2) - 0.25 * np.einsum("ppqq", dm2) + 0.75 * nelec)
