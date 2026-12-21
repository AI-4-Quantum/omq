"""Spin-adapted subspace solver: NECI's GUGA building blocks via the `guga_subspace_solver` executable.

The solver diagonalises H in the space of all CSFs of total spin S (2S = problem.ms2, the
OpenMolcas MS2) on a list of spatial configurations, restricted to the target irrep, and
returns exact CSF-space RDMs. Everything stays in the CSF basis.

Configurations come from ``configurations``:
  * "full": all configurations (the complete active space; for validation),
  * a callable problem -> int array (nconf, norb) with occupations 0/1/2 (e.g. from SQD samples),
  * a fixed array (nconf, norb).

File protocol (schema guga_subspace_solver_v1, see NECI tools/guga_subspace_solver.F90).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from omq import conventions as mc
from omq.conventions import ActiveSpaceProblem
from omq.solvers.base import Solver, SolverResult, energy_from_rdms, spin_square_from_rdms

def find_executable() -> Path | None:
    """The guga_subspace_solver executable: $OMQ_NECI_GUGA, else the first one on PATH, else None."""
    env = os.environ.get("OMQ_NECI_GUGA")
    if env:
        return Path(env)
    found = shutil.which("guga_subspace_solver")
    return Path(found) if found else None


class NECIGUGASubspaceSolver(Solver):
    name = "neci-guga"

    def __init__(self, configurations="full", executable: str | Path | None = None, solver: str = "auto",
                 davidson_tolerance: float = 1e-10, irrep_filter: bool = True, keep_files: bool = False,
                 rdms: bool = True, configuration_weights: bool = False, davidson_max_iter: int = 1000,
                 prescreen: bool = True):
        self.configurations = configurations
        self.executable = Path(executable) if executable else find_executable()
        if self.executable is None or not self.executable.exists():
            raise FileNotFoundError(f"guga_subspace_solver not found ({self.executable or 'not on PATH'}); set "
                                    "OMQ_NECI_GUGA to the executable or put it on PATH")
        self.solver = solver
        self.davidson_tolerance = davidson_tolerance
        self.davidson_max_iter = davidson_max_iter
        self.prescreen = prescreen  # configuration-pair pre-screen in the tool (tool after 2026-10-08)
        self.irrep_filter = irrep_filter
        self.keep_files = keep_files
        self.rdms = rdms  # False: energies only (needs the `# rdms` input key, tool after 2026-10-08)
        self.configuration_weights = configuration_weights  # report sum |c|^2 per configuration
        self.last_configuration_weights: tuple[np.ndarray, np.ndarray] | None = None
        self.last_info: dict = {}

    def _configuration_lines(self, problem: ActiveSpaceProblem) -> tuple[str, list[str]]:
        if isinstance(self.configurations, str):
            if self.configurations != "full":
                raise ValueError("configurations must be 'full', an array or a callable")
            return "full", []
        confs = self.configurations(problem) if callable(self.configurations) else self.configurations
        confs = np.asarray(confs, dtype=int)
        if confs.ndim != 2 or confs.shape[1] != problem.norb:
            raise ValueError(f"configurations must have shape (nconf, {problem.norb})")
        if np.any((confs < 0) | (confs > 2)) or np.any(confs.sum(axis=1) != problem.nelec):
            raise ValueError("configurations must hold nelec electrons with occupations 0..2")
        return "list", [" ".join(map(str, row)) for row in np.unique(confs, axis=0)]

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        mode, lines = self._configuration_lines(problem)
        tmp = Path(tempfile.mkdtemp(prefix="omq_guga_"))
        try:
            mc.write_fcidump(tmp / "FCIDUMP", problem)
            header = [
                "# format guga_subspace_solver_v1",
                f"# fcidump {tmp / 'FCIDUMP'}",
                f"# stot {problem.ms2}",
                f"# irrep {problem.isym if self.irrep_filter else -1}",
                f"# n_roots {nroots}",
                f"# solver {self.solver}",
                f"# davidson_tolerance {self.davidson_tolerance:.3e}",
                f"# davidson_max_iter {self.davidson_max_iter}",
                f"# prescreen {'yes' if self.prescreen else 'no'}",
                f"# output_dir {tmp}",
                f"# configurations {mode}",
            ]
            if not self.rdms:
                header.append("# rdms no")
            if self.configuration_weights:
                header.append("# configuration_weights yes")
            if mode == "list":
                header.append("# section configurations")
            (tmp / "input").write_text("\n".join(header + lines) + "\n")
            run = subprocess.run([str(self.executable), str(tmp / "input")], capture_output=True, text=True, cwd=tmp)
            result_file = tmp / "result"
            if run.returncode != 0 or not result_file.exists():
                tail = "\n".join((run.stdout + run.stderr).splitlines()[-15:])
                raise RuntimeError(f"guga_subspace_solver failed (rc={run.returncode}):\n{tail}")
            info, energies = _parse_result(result_file.read_text())
            if info.get("status") != "ok":
                raise RuntimeError(f"guga_subspace_solver status {info.get('status')}")
            self.last_info = info
            if len(energies) < nroots:
                raise RuntimeError(f"guga_subspace_solver returned {len(energies)} of {nroots} states")
            meta = {"solver": self.name, "e_eigenvalue": energies[0], "e_eigenvalues": energies[:nroots], **info}
            if self.configuration_weights:
                self.last_configuration_weights = _read_configuration_weights(tmp / "configuration_weights", problem.norb)
                self.last_configuration_weights_roots = [
                    _read_configuration_weights(tmp / f"configuration_weights.{k}", problem.norb) if nroots > 1
                    else self.last_configuration_weights for k in range(1, nroots + 1)]
            if not self.rdms:
                return SolverResult(np.array(energies[:nroots]), [None] * nroots, [None] * nroots, metadata=meta)
            n = problem.norb
            npair = mc.n_tri(n)
            dm1s, dm2s, e_rdm = [], [], []
            for k in range(1, nroots + 1):
                dmat = mc.read_rdm_file(tmp / f"DMAT.{k}", npair)
                psmat = mc.read_rdm_file(tmp / f"PSMAT.{k}", mc.n_tri(npair))
                pamat = mc.read_rdm_file(tmp / f"PAMAT.{k}", mc.n_tri(npair))
                dm1, dm2 = mc.unpack_spinfree_rdms(dmat, psmat, pamat, n)
                dm1s.append(dm1)
                dm2s.append(dm2)
                e_rdm.append(energy_from_rdms(problem, dm1, dm2))
            return SolverResult(np.array(e_rdm), dm1s, dm2s, metadata=meta)
        finally:
            if self.keep_files:
                self.last_info["workdir"] = str(tmp)
            else:
                shutil.rmtree(tmp, ignore_errors=True)


    def solve_determinants(self, problem: ActiveSpaceProblem, strings_a, strings_b):
        """Lowest eigenpair in the span of exactly the given determinants (no alpha x beta product).

        NECI Slater-Condon matrix elements in the tool's determinant mode (`# basis sd`), with the
        same sparse builder and Davidson as the CSF mode. Duplicates are removed; determinants of
        the wrong irrep are dropped. There is no spin constraint: the result is the lowest state
        with M_s = (N_a - N_b)/2 in that span.

        Returns (energy, (strings_a, strings_b, coefficients)) for the determinants kept.
        """
        dets, lines = _determinant_lines(problem, strings_a, strings_b)
        tmp = Path(tempfile.mkdtemp(prefix="omq_sd_"))
        try:
            info, energies, _ = self._run_determinants(problem, tmp, lines, nroots=1, rdms=False, write_vector=True)
            vec = mc.loadtxt_fortran(tmp / "vector", ndmin=2)
            idx = vec[:, 0].astype(int) - 1
            self.last_info = info
            return energies[0], (dets[idx, 0], dets[idx, 1], vec[:, 1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def solve_determinant_space(self, problem: ActiveSpaceProblem, strings_a, strings_b, nroots: int = 1) -> SolverResult:
        """Lowest states in the span of exactly the given determinants, with their spin-free RDMs.

        Same space as solve_determinants (no alpha x beta product, no spin constraint, determinants
        of the wrong irrep dropped). The metadata hold, per root, the spin-orbital occupations
        ``occupancies_alpha``/``occupancies_beta`` (for configuration recovery) and <S^2> from the
        RDMs (``spin_squares``), and the number of determinants kept (``n_determinants``).
        """
        _, lines = _determinant_lines(problem, strings_a, strings_b)
        tmp = Path(tempfile.mkdtemp(prefix="omq_sd_"))
        try:
            info, energies, text = self._run_determinants(problem, tmp, lines, nroots=nroots, rdms=True,
                                                          write_vector=False)
            if len(energies) < nroots:
                raise RuntimeError(f"guga_subspace_solver returned {len(energies)} of {nroots} states")
            occupancies = _parse_occupancies(text)
            n = problem.norb
            npair = mc.n_tri(n)
            dm1s, dm2s, e_rdm = [], [], []
            for k in range(1, nroots + 1):
                dmat = mc.read_rdm_file(tmp / f"DMAT.{k}", npair)
                psmat = mc.read_rdm_file(tmp / f"PSMAT.{k}", mc.n_tri(npair))
                pamat = mc.read_rdm_file(tmp / f"PAMAT.{k}", mc.n_tri(npair))
                dm1, dm2 = mc.unpack_spinfree_rdms(dmat, psmat, pamat, n)
                dm1s.append(dm1)
                dm2s.append(dm2)
                e_rdm.append(energy_from_rdms(problem, dm1, dm2))
            meta = {"solver": self.name, "e_eigenvalue": energies[0], "e_eigenvalues": energies[:nroots], **info,
                    "n_determinants": info["n_csfs"],
                    "occupancies_alpha": [occupancies[k][0].tolist() for k in range(1, nroots + 1)],
                    "occupancies_beta": [occupancies[k][1].tolist() for k in range(1, nroots + 1)],
                    "spin_squares": [spin_square_from_rdms(d2, problem.nelec) for d2 in dm2s]}
            self.last_info = info
            return SolverResult(np.array(e_rdm), dm1s, dm2s, metadata=meta)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _run_determinants(self, problem: ActiveSpaceProblem, tmp: Path, lines: list[str], *, nroots: int,
                          rdms: bool, write_vector: bool) -> tuple[dict, list[float], str]:
        mc.write_fcidump(tmp / "FCIDUMP", problem)
        header = [
            "# format guga_subspace_solver_v1",
            f"# fcidump {tmp / 'FCIDUMP'}",
            f"# irrep {problem.isym if self.irrep_filter else -1}",
            f"# n_roots {nroots}",
            f"# solver {self.solver}",
            f"# davidson_tolerance {self.davidson_tolerance:.3e}",
            f"# davidson_max_iter {self.davidson_max_iter}",
            f"# prescreen {'yes' if self.prescreen else 'no'}",
            f"# output_dir {tmp}",
            "# basis sd",
            f"# rdms {'yes' if rdms else 'no'}",
            f"# write_vector {'yes' if write_vector else 'no'}",
            "# section determinants",
        ]
        (tmp / "input").write_text("\n".join(header + lines) + "\n")
        run = subprocess.run([str(self.executable), str(tmp / "input")], capture_output=True, text=True, cwd=tmp)
        if run.returncode != 0 or not (tmp / "result").exists():
            tail = "\n".join((run.stdout + run.stderr).splitlines()[-15:])
            raise RuntimeError(f"guga_subspace_solver (sd) failed (rc={run.returncode}):\n{tail}")
        text = (tmp / "result").read_text()
        info, energies = _parse_result(text)
        if info.get("status") != "ok":
            raise RuntimeError(f"guga_subspace_solver status {info.get('status')}")
        return info, energies, text


def _determinant_lines(problem: ActiveSpaceProblem, strings_a, strings_b) -> tuple[np.ndarray, list[str]]:
    """Unique determinants (rows alpha string, beta string), sorted so that the determinants of one
    configuration are contiguous, and their input lines (alpha then beta occupations)."""
    n = problem.norb
    dets = np.unique(np.stack([np.asarray(strings_a, np.int64), np.asarray(strings_b, np.int64)], axis=1), axis=0)
    bits = np.arange(n, dtype=np.int64)
    occ_a = (dets[:, :1] >> bits) & 1
    occ_b = (dets[:, 1:] >> bits) & 1
    if np.any(occ_a.sum(1) + occ_b.sum(1) != problem.nelec):
        raise ValueError("determinants must hold nelec electrons")
    order = np.lexsort((occ_a + occ_b).T[::-1])
    dets, occ_a, occ_b = dets[order], occ_a[order], occ_b[order]
    return dets, [" ".join(map(str, np.concatenate([x, y]))) for x, y in zip(occ_a, occ_b)]


def determinant_rdms(problem: ActiveSpaceProblem, strings_a, strings_b, coeffs):
    """Spin-free 1-/2-RDMs (PySCF convention) of a vector on an arbitrary determinant list.

    The vector is zero-padded into the alpha x beta product of its unique strings, which only
    serves as a container for PySCF's selected-CI RDM code (exact, but not for huge lists).
    """
    from qiskit_addon_sqd.fermion import SCIState

    strings_a = np.asarray(strings_a, np.int64)
    strings_b = np.asarray(strings_b, np.int64)
    ua, ia = np.unique(strings_a, return_inverse=True)
    ub, ib = np.unique(strings_b, return_inverse=True)
    amp = np.zeros((len(ua), len(ub)))
    amp[ia, ib] = np.asarray(coeffs) * neci_to_pyscf_phase(strings_a, strings_b, problem.norb)
    amp /= np.linalg.norm(amp)
    state = SCIState(amp, ua, ub, problem.norb, problem.nelec_ab)
    return np.asarray(state.rdm(rank=1, spin_summed=True)), np.asarray(state.rdm(rank=2, spin_summed=True))


def determinant_spin_square(problem: ActiveSpaceProblem, strings_a, strings_b, coeffs) -> float:
    """<S^2> of a vector on an arbitrary determinant list (NECI phase convention)."""
    from qiskit_addon_sqd.fermion import SCIState

    strings_a = np.asarray(strings_a, np.int64)
    strings_b = np.asarray(strings_b, np.int64)
    ua, ia = np.unique(strings_a, return_inverse=True)
    ub, ib = np.unique(strings_b, return_inverse=True)
    amp = np.zeros((len(ua), len(ub)))
    amp[ia, ib] = np.asarray(coeffs) * neci_to_pyscf_phase(strings_a, strings_b, problem.norb)
    amp /= np.linalg.norm(amp)
    return float(SCIState(amp, ua, ub, problem.norb, problem.nelec_ab).spin_square())


def neci_to_pyscf_phase(strings_a, strings_b, norb: int) -> np.ndarray:
    """Sign relating NECI determinant coefficients (spin orbitals ordered 1b 1a 2b 2a ...) to
    PySCF's alpha-string x beta-string convention (all alpha creators left of all beta ones):
    (-1)^#{(p beta, q alpha): p <= q}."""
    bits = np.arange(norb, dtype=np.int64)
    occ_a = (np.asarray(strings_a, np.int64)[:, None] >> bits) & 1
    occ_b = (np.asarray(strings_b, np.int64)[:, None] >> bits) & 1
    alpha_at_or_after = np.cumsum(occ_a[:, ::-1], axis=1)[:, ::-1]  # number of alpha q >= p
    return 1 - 2 * ((occ_b * alpha_at_or_after).sum(axis=1) % 2)


def _read_configuration_weights(path: Path, norb: int) -> tuple[np.ndarray, np.ndarray]:
    data = mc.loadtxt_fortran(path, ndmin=2)
    return data[:, :norb].astype(int), data[:, norb]


def _parse_occupancies(text: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Spin-orbital occupations per root, {k: (alpha, beta)}, from a determinant-basis result."""
    sections: dict[str, list[float]] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("# section"):
            current = line.split()[-1]
            sections[current] = []
        elif current is not None and line.strip() and not line.startswith("#"):
            sections[current].append(mc.fortran_float(line.split()[1]))
    roots = sorted({int(key.split("_")[2]) for key in sections if key.startswith("occupancies_root_")})
    return {k: (np.array(sections[f"occupancies_root_{k}_alpha"]), np.array(sections[f"occupancies_root_{k}_beta"]))
            for k in roots}


def _parse_result(text: str) -> tuple[dict, list[float]]:
    info: dict = {}
    energies: list[float] = []
    in_energies = False
    for line in text.splitlines():
        if line.startswith("# section"):
            in_energies = line.split()[-1] == "energies"
            continue
        if line.startswith("#"):
            parts = line[1:].split(None, 1)
            if len(parts) == 2:
                key, val = parts
                info[key] = int(val) if val.lstrip("-").isdigit() else val
            continue
        if in_energies and line.strip():
            energies.append(mc.fortran_float(line.split()[1]))
    return info, energies
