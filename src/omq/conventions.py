"""Convention layer between OpenMolcas RASSCF external-solver files and numpy/PySCF.

All index/packing/normalisation conversions live here and nowhere else.

OpenMolcas conventions (verified against OpenMolcas HEAD 57e8a6a2):

* FCIDUMP written by ``make_fcidumps`` (src/rasscf/fcidump_dump.F90):
  one-electron part = inactive Fock matrix F^I in the active MO basis,
  constant line = EMY (nuclear repulsion + inactive energy),
  ``x i 0 0 0`` lines = orbital energies (ignored here),
  ORBSYM 1-based irrep labels, ISYM 0-based target irrep, values in G20.11.
* Spin-free RDMs, Gamma_tuvx = <E_tu E_vx - delta_uv E_tx>, which equals PySCF's
  ``make_rdm12`` dm2[t,u,v,x] = <t^+ v^+ x u> (chemists' pairing).
* Packed files ``DMAT.r``, ``PSMAT.r``, ``PAMAT.r`` read by
  ``read_single_neci_GUGA_RDM`` (src/rasscf/fciqmc_read_rdm.F90), format
  ``(I6,G25.17)`` = 1-based packed index, value:
    DMAT[iTri(t,u)]             = D_tu                      (t>=u, unblocked, all active orbitals)
    PSMAT[iTri(iTri(t,u),iTri(v,x))] = (Gamma_tuvx + Gamma_tuxv)/2  (v != x)
                                     = Gamma_tuvv / 2              (v == x)
    PAMAT[...]                       = (Gamma_tuvx - Gamma_tuxv)/2  (t != u and v != x, else 0)
  with t>=u, v>=x, tu>=vx and iTri(i,j) = i(i-1)/2 + j for i>=j (1-based),
  mirroring ``fold_two_pdm`` in src/faroald_util/faroald.F90.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np

_EXPONENT_WITHOUT_LETTER = re.compile(r"(?<=[\d.])([+-]\d{3,})$")


def fortran_float(text: str) -> float:
    """float() of a number written by Fortran: D exponents, and exponents of three digits, which E/ES edit
    descriptors write without the letter (1e-107 in ES25.16 is '1.0000000000000000-107')."""
    s = text.strip().replace("D", "E").replace("d", "e")
    try:
        return float(s)
    except ValueError:
        return float(_EXPONENT_WITHOUT_LETTER.sub(r"E\1", s))


def loadtxt_fortran(path: str | Path, **kwargs) -> np.ndarray:
    """np.loadtxt for files written by Fortran; falls back to fortran_float per entry when a number has no letter."""
    try:
        return np.loadtxt(path, **kwargs)
    except ValueError:
        return np.loadtxt(path, converters=fortran_float, **kwargs)


def itri(i: int, j: int) -> int:
    """OpenMolcas iTri for 1-based indices, returns a 1-based packed index."""
    if i < j:
        i, j = j, i
    return i * (i - 1) // 2 + j


def n_tri(n: int) -> int:
    return n * (n + 1) // 2


@dataclass
class ActiveSpaceProblem:
    norb: int
    nelec: int
    ms2: int
    orbsym: list[int]  # 1-based OpenMolcas irrep labels
    isym: int  # 0-based target irrep
    h1: np.ndarray  # (norb, norb) inactive Fock matrix
    eri: np.ndarray  # (norb,)*4 chemists' (tu|vx)
    ecore: float
    orbital_energies: dict[int, float] = field(default_factory=dict)

    @property
    def nelec_ab(self) -> tuple[int, int]:
        na = (self.nelec + self.ms2) // 2
        return na, self.nelec - na


_HEADER_INT = re.compile(r"(NORB|NELEC|MS2|ISYM)\s*=\s*(-?\d+)", re.IGNORECASE)


def read_molcas_fcidump(path: str | Path) -> ActiveSpaceProblem:
    text = Path(path).read_text()
    head, _, body = re.split(r"(&END|/)\s*\n", text, maxsplit=1, flags=re.IGNORECASE)
    ints = {k.upper(): int(v) for k, v in _HEADER_INT.findall(head)}
    orbsym_match = re.search(r"ORBSYM\s*=\s*([\d,\s]+)", head, re.IGNORECASE)
    orbsym = [int(x) for x in orbsym_match.group(1).replace(",", " ").split()] if orbsym_match else []
    norb = ints["NORB"]
    orbsym = orbsym[:norb] if orbsym else [1] * norb

    h1 = np.zeros((norb, norb))
    eri = np.zeros((norb,) * 4)
    ecore = 0.0
    orb_e: dict[int, float] = {}
    for line in body.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        val = fortran_float(parts[0])
        i, j, k, l = (int(x) for x in parts[1:])
        if k > 0:  # two-electron (ij|kl), 8-fold symmetry
            p, q, r, s = i - 1, j - 1, k - 1, l - 1
            for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r)):
                eri[a, b, c, d] = val
                eri[c, d, a, b] = val
        elif j > 0:
            h1[i - 1, j - 1] = h1[j - 1, i - 1] = val
        elif i > 0:
            orb_e[i] = val
        else:
            ecore = val
    return ActiveSpaceProblem(
        norb=norb,
        nelec=ints["NELEC"],
        ms2=ints.get("MS2", 0),
        orbsym=orbsym,
        isym=ints.get("ISYM", 0),
        h1=h1,
        eri=eri,
        ecore=ecore,
        orbital_energies=orb_e,
    )


def pack_spinfree_rdms(dm1: np.ndarray, dm2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spin-free (dm1, dm2 in PySCF make_rdm12 convention) -> OpenMolcas (DMAT, PSMAT, PAMAT).

    Returned arrays are 0-based numpy arrays; element k corresponds to packed index k+1.
    """
    n = dm1.shape[0]
    npair = n_tri(n)
    dmat = np.zeros(npair)
    psmat = np.zeros(n_tri(npair))
    pamat = np.zeros(n_tri(npair))
    for t in range(1, n + 1):
        for u in range(1, t + 1):
            dmat[itri(t, u) - 1] = dm1[t - 1, u - 1]
    for t in range(1, n + 1):
        for u in range(1, t + 1):
            tu = itri(t, u)
            for v in range(1, t + 1):
                for x in range(1, (u if v == t else v) + 1):
                    k = itri(tu, itri(v, x)) - 1
                    g = dm2[t - 1, u - 1, v - 1, x - 1]
                    if v == x:
                        psmat[k] = 0.5 * g
                    else:
                        gx = dm2[t - 1, u - 1, x - 1, v - 1]
                        psmat[k] = 0.5 * (g + gx)
                        if t != u:
                            pamat[k] = 0.5 * (g - gx)
    return dmat, psmat, pamat


def unpack_spinfree_rdms(dmat: np.ndarray, psmat: np.ndarray, pamat: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """OpenMolcas (DMAT, PSMAT, PAMAT) -> dense spin-free (dm1, dm2) in the PySCF convention.

    Inverse of ``pack_spinfree_rdms`` for real wavefunctions. For canonical t>=u, v>=x, tu>=vx:
    Gamma_tuvx = P + PA and Gamma_tuxv = P - PA (v != x), Gamma_tuvv = 2 P; all other elements
    follow from Gamma_pqrs = Gamma_rspq = Gamma_qpsr = Gamma_srqp.
    """
    dm1 = unpack_dmat(dmat, n)
    dm2 = np.zeros((n,) * 4)

    def put(p, q, r, s, val):
        for a, b, c, d in ((p, q, r, s), (r, s, p, q), (q, p, s, r), (s, r, q, p)):
            dm2[a, b, c, d] = val

    for t in range(1, n + 1):
        for u in range(1, t + 1):
            tu = itri(t, u)
            for v in range(1, t + 1):
                for x in range(1, (u if v == t else v) + 1):
                    k = itri(tu, itri(v, x)) - 1
                    T, U, V, X = t - 1, u - 1, v - 1, x - 1
                    if v == x:
                        put(T, U, V, V, 2.0 * psmat[k])
                    else:
                        put(T, U, V, X, psmat[k] + pamat[k])
                        put(T, U, X, V, psmat[k] - pamat[k])
    return dm1, dm2


def write_fcidump(path: str | Path, prob: ActiveSpaceProblem, tol: float = 0.0) -> None:
    """Full-precision FCIDUMP in the OpenMolcas layout (ISYM 0-based, ORBSYM 1-based)."""
    n = prob.norb
    with open(path, "w") as f:
        f.write(f" &FCI NORB={n},NELEC={prob.nelec},MS2={prob.ms2},\n")
        f.write("  ORBSYM=" + ",".join(str(s) for s in prob.orbsym) + ",\n")
        f.write(f"  ISYM={prob.isym},\n &END\n")
        for p in range(n):
            for q in range(p + 1):
                pq = itri(p + 1, q + 1)
                for r in range(n):
                    for s in range(r + 1):
                        if itri(r + 1, s + 1) > pq:
                            continue
                        val = prob.eri[p, q, r, s]
                        if abs(val) > tol:
                            f.write(f"{val:24.16e} {p + 1:4d} {q + 1:4d} {r + 1:4d} {s + 1:4d}\n")
        for p in range(n):
            for q in range(p + 1):
                if abs(prob.h1[p, q]) > tol:
                    f.write(f"{prob.h1[p, q]:24.16e} {p + 1:4d} {q + 1:4d}    0    0\n")
        f.write(f"{prob.ecore:24.16e}    0    0    0    0\n")


def unpack_dmat(dmat: np.ndarray, n: int) -> np.ndarray:
    dm1 = np.zeros((n, n))
    for t in range(1, n + 1):
        for u in range(1, t + 1):
            dm1[t - 1, u - 1] = dm1[u - 1, t - 1] = dmat[itri(t, u) - 1]
    return dm1


def energy_from_packed(prob: ActiveSpaceProblem, dmat: np.ndarray, psmat: np.ndarray) -> float:
    """E = ecore + sum_tu F^I_tu D_tu + sum_{TU>=VX} (2-d_{TU,VX})(2-d_{T,U}) (TU|VX) P_TUVX."""
    n = prob.norb
    e1 = float(np.einsum("ij,ij", prob.h1, unpack_dmat(dmat, n)))
    e2 = 0.0
    for t in range(1, n + 1):
        for u in range(1, t + 1):
            tu = itri(t, u)
            for v in range(1, t + 1):
                for x in range(1, (u if v == t else v) + 1):
                    vx = itri(v, x)
                    w = (2 - (tu == vx)) * (2 - (t == u))
                    e2 += w * prob.eri[t - 1, u - 1, v - 1, x - 1] * psmat[itri(tu, vx) - 1]
    return prob.ecore + e1 + e2


def write_rdm_file(path: str | Path, packed: np.ndarray, thresh: float = 0.0) -> None:
    """Write one packed RDM in the ``(I6,G25.17)`` format expected by OpenMolcas."""
    if packed.size >= 10**6:
        raise ValueError("I6 index field overflows for >= 10^6 packed elements (nact > 52)")
    with open(path, "w") as f:
        for k, val in enumerate(packed, start=1):
            if abs(val) > thresh:
                f.write(f"{k:6d}{val:25.17E}\n")


def read_rdm_file(path: str | Path, size: int) -> np.ndarray:
    arr = np.zeros(size)
    for line in Path(path).read_text().splitlines():
        if line.strip():
            k, val = int(line[:6]), fortran_float(line[6:])
            arr[k - 1] = val
    return arr


def problem_from_tables(norb: int, nelec: int, ms2: int, isym: int, orbsym, ecore: float,
                        fock_idx, fock_val, twoel_idx, twoel_val) -> ActiveSpaceProblem:
    """ActiveSpaceProblem from FCIDUMP-style integral tables (1-based indices; (ij|kl) with
    8-fold and h_ij with 2-fold permutational symmetry), as sent by OpenMolcas over the socket."""
    h1 = np.zeros((norb, norb))
    eri = np.zeros((norb,) * 4)
    fi = np.asarray(fock_idx, dtype=np.int64).reshape(-1, 2) - 1
    h1[fi[:, 0], fi[:, 1]] = fock_val
    h1[fi[:, 1], fi[:, 0]] = fock_val
    ti = np.asarray(twoel_idx, dtype=np.int64).reshape(-1, 4) - 1
    p, q, r, s = ti.T
    for a, b, c, d in ((p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r)):
        eri[a, b, c, d] = twoel_val
        eri[c, d, a, b] = twoel_val
    return ActiveSpaceProblem(norb=int(norb), nelec=int(nelec), ms2=int(ms2), orbsym=[int(x) for x in orbsym],
                              isym=int(isym), h1=h1, eri=eri, ecore=float(ecore))


def problem_tables(prob: ActiveSpaceProblem):
    """Inverse of problem_from_tables: unique (i>=j) one-body and (ij>=kl) two-body entries."""
    n = prob.norb
    fock_idx, fock_val, twoel_idx, twoel_val = [], [], [], []
    for p in range(n):
        for q in range(p + 1):
            fock_idx += [p + 1, q + 1]
            fock_val.append(prob.h1[p, q])
            pq = itri(p + 1, q + 1)
            for r in range(n):
                for s in range(r + 1):
                    if itri(r + 1, s + 1) <= pq:
                        twoel_idx += [p + 1, q + 1, r + 1, s + 1]
                        twoel_val.append(prob.eri[p, q, r, s])
    return (np.array(fock_idx, np.int64), np.array(fock_val), np.array(twoel_idx, np.int64), np.array(twoel_val))
