"""Localisation of active orbitals from the active-space integrals alone.

Edmiston-Ruedenberg: maximise sum_i (ii|ii) by Jacobi sweeps over orbital pairs. Site order: group the localised
orbitals into sites by their Coulomb coupling (ii|jj) and order them site by site (the ordering that makes
exchange-coupled clusters compact in the CSF basis). Used for the broken-symmetry start state of a dimer
(omq.sqd.broken_symmetry_determinant), which must be rebuilt in the current orbitals in every CASSCF iteration when
the active orbitals are not kept localised.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from omq.conventions import ActiveSpaceProblem


def rotate(prob: ActiveSpaceProblem, u: np.ndarray) -> ActiveSpaceProblem:
    """The problem in the orbitals given by the columns of u (no symmetry labels)."""
    h1 = u.T @ prob.h1 @ u
    eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", prob.eri, u, u, u, u, optimize=True)
    return dataclasses.replace(prob, h1=h1, eri=eri, orbsym=[1] * prob.norb, isym=0, orbital_energies={})


def er_localize(eri: np.ndarray, sweeps: int = 100, tol: float = 1e-12) -> np.ndarray:
    """Orthogonal u (columns = localised orbitals in the input orbitals) maximising sum_i (ii|ii)."""
    n = eri.shape[0]
    u = np.eye(n)
    g = eri.copy()
    thetas = np.linspace(0.0, np.pi / 2, 181)[:-1]
    for _ in range(sweeps):
        gain = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                sub = g[np.ix_([i, j], [i, j], [i, j], [i, j])]
                c, s = np.cos(thetas), np.sin(thetas)
                r = np.array([[c, -s], [s, c]])  # (2, 2, ntheta): columns are the new orbitals
                d = (np.einsum("abcd,at,bt,ct,dt->t", sub, r[:, 0], r[:, 0], r[:, 0], r[:, 0])
                     + np.einsum("abcd,at,bt,ct,dt->t", sub, r[:, 1], r[:, 1], r[:, 1], r[:, 1]))
                k = int(np.argmax(d))
                if d[k] - d[0] <= tol:
                    continue
                # refine around the grid optimum
                lo, hi = thetas[k] - np.pi / 360, thetas[k] + np.pi / 360
                for _ in range(40):
                    m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                    f = []
                    for t in (m1, m2):
                        rr = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                        f.append(np.einsum("abcd,a,b,c,d", sub, *[rr[:, 0]] * 4)
                                 + np.einsum("abcd,a,b,c,d", sub, *[rr[:, 1]] * 4))
                    lo, hi = (m1, hi) if f[0] < f[1] else (lo, m2)
                t = (lo + hi) / 2
                rot = np.eye(n)
                rot[i, i], rot[i, j], rot[j, i], rot[j, j] = np.cos(t), -np.sin(t), np.sin(t), np.cos(t)
                g = np.einsum("pqrs,pi,qj,rk,sl->ijkl", g, rot, rot, rot, rot, optimize=True)
                u = u @ rot
                gain += d[k] - d[0]
        if gain < tol:
            break
    return u


def site_order(eri: np.ndarray, n_sites: int) -> tuple[np.ndarray, list[list[int]]]:
    """Greedy grouping by Coulomb coupling J_ij = (ii|jj): seed with an unassigned orbital,
    add its most strongly coupled unassigned partners."""
    n = eri.shape[0]
    j = np.einsum("iijj->ij", eri)
    size = n // n_sites
    left = list(range(n))
    sites = []
    while left:
        seed = left[0]
        members = sorted(left, key=lambda q: -j[seed, q] if q != seed else -np.inf)[:size]
        sites.append(sorted(members))
        left = [q for q in left if q not in members]
    return np.array([q for s in sites for q in s]), sites


def site_localized_orbitals(prob: ActiveSpaceProblem, n_sites: int = 2) -> tuple[np.ndarray, list[list[int]]]:
    """U (column j = localised orbital j in the problem's orbitals), Edmiston-Ruedenberg localised and ordered site by
    site, and the sites (lists of localised-orbital indices before ordering)."""
    u = er_localize(prob.eri)
    order, sites = site_order(rotate(prob, u).eri, n_sites)
    return u @ np.eye(prob.norb)[:, order], sites
