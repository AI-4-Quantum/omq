"""Stochastic-CASSCF with the real NECI (FCIQMC) through OpenMolcas' external-NECI file path.

On every real call RASSCF writes $WorkDir/$Project.FciDmp and its own NECI input $Project.FciInp (built from the NECI
keywords in &RASSCF: TOTAlwalkers, RDMLinspace, DEFInedet, ...) and waits for NEWCYCLE (see files.py). NECIDriver runs
NECI on that input in the work directory, as an OpenMolcas user does by hand: with `print-molcas-rdms` NECI writes
DMAT.1, PSMAT.1 and PAMAT.1 there, and the driver writes NEWCYCLE with NECI's RDM energy. Fake calls (iteration 1B and
the final call) re-read those files.

Optional changes to RASSCF's NECI input:
  seed            a fixed NECI seed, so that runs that differ only after the loop follow the same trajectory (NECI notes
                  that load balancing can still make runs on several ranks differ);
  biased_rdms     add `biased-rdms`: single-replica builds (`neci`) refuse to sample RDMs otherwise. Use dneci (replica
                  pairs) for unbiased 2-RDMs;
  drop_hdf5_pops  remove `hdf5-pops`, which RASSCF always writes; NECI builds without HDF5 stop on it;
  calc_lines      extra lines for NECI's `calc` block, e.g. `load-balance-interval 100`: NECI balances its load on a
                  fixed schedule instead of by measured timings, so runs on several ranks follow the same trajectory
                  (NECI's own advice; without it variants run in parallel can drift apart);
  reuse_pops      start from the walkers of the previous call, as OpenMolcas does for its embedded NECI and never for
                  the external one (rasscf/fciqmc.F90: `reuse_pops = actual_iter >= 5 .and. abs(rotmax) < 1e-2`):
                  the same three lines as make_inp writes then (`readpops`, `walkcontgrow`, tau `start
                  from-popsfile`), with the same rule, read from the last iteration line of the RASSCF log (written
                  before RASSCF asks for the next call) and only when the previous call left a POPSFILE.
Give DEFInedet in &RASSCF: the FCIDUMP has no orbital energies, so NECI otherwise starts from the first orbitals in file
order (N2: wrong reference, two reference changes and a walker explosion; notes §12d item 12).
"""

from __future__ import annotations

import re
import shlex
import subprocess
import time
from types import SimpleNamespace

from omq.transport.files import CallRecord, MolcasFileDriver, _atomic_write

RDM_ENERGY = re.compile(r"\*TOTAL ENERGY\* CALCULATED USING THE \*REDUCED DENSITY MATRICES\*:\s*(\S+)")
# RASSCF iteration line: iteration, CI and SX counters, energy, energy change, max rotation (flags '*' if not converged)
ITERATION_LINE = re.compile(r"^\s+(\d+)\s+\d+\s+\d+\s+\d+\s+-?\d+\.\d+\s+\S+\s+(-?\d\.\d+E[+-]\d+)\*?\s", re.M)
REUSE_FROM_ITERATION, REUSE_MAX_ROTATION = 5, 1.0e-2  # rasscf/fciqmc.F90


def last_iteration(log_text: str) -> tuple[int, float] | None:
    """(iteration, max rotation) of the last RASSCF iteration line in a log, or None."""
    found = ITERATION_LINE.findall(log_text)
    return (int(found[-1][0]), float(found[-1][1])) if found else None


def adapt_neci_input(text: str, seed: int | None = None, biased_rdms: bool = False, drop_hdf5_pops: bool = False,
                     reuse_pops: bool = False, calc_lines: tuple[str, ...] = ()) -> str:
    """RASSCF's NECI input with the optional changes of the module docstring (unchanged with the defaults)."""
    out = []
    for line in text.splitlines():
        key = line.strip().lower()
        if drop_hdf5_pops and key == "hdf5-pops":
            continue
        if reuse_pops and key in ("#readpops", "#walkcontgrow"):
            line = line.replace("#", "", 1)
        if reuse_pops and key == "start user-defined 0.01":
            line = line.replace("start user-defined 0.01", "start from-popsfile")
        out.append(line)
        if seed is not None and key == "calc":
            out.append(f"    seed {seed}")
        if key == "calc":
            out.extend(f"    {extra}" for extra in calc_lines)
        if biased_rdms and key == "logging":
            out.append("    biased-rdms")
    return "\n".join(out) + "\n"


class NECIDriver(MolcasFileDriver):
    """Run ``pymolcas`` on ``inp`` and answer every external-NECI request by running ``neci_cmd`` (a NECI executable,
    possibly with a launcher, e.g. ``"srun --mpi=pmix -n 8 /path/dneci"``) on RASSCF's own NECI input."""

    def __init__(self, inp, neci_cmd, workroot, *, seed: int | None = None, biased_rdms: bool = False,
                 drop_hdf5_pops: bool = False, reuse_pops: bool = False, calc_lines=(), nroots: int = 1,
                 molcas: str | None = None, poll: float = 0.2):
        if nroots != 1:
            raise NotImplementedError("NECIDriver: one root only (NEWCYCLE gets NECI's single RDM energy)")
        super().__init__(inp, SimpleNamespace(name="neci-fciqmc"), workroot, nroots=nroots, molcas=molcas, poll=poll)
        self.neci_cmd = shlex.split(neci_cmd) if isinstance(neci_cmd, str) else list(neci_cmd)
        self.seed, self.biased_rdms, self.drop_hdf5_pops = seed, biased_rdms, drop_hdf5_pops
        self.reuse_pops = reuse_pops
        self.calc_lines = tuple(calc_lines)

    def _reuse_now(self) -> bool:
        """OpenMolcas's rule for its embedded NECI (module docstring), applied to the call RASSCF asks for now."""
        if not self.reuse_pops or not (self.workdir / "POPSFILE").exists() or self.log_path is None:
            return False
        try:
            last = last_iteration(self.log_path.read_text(errors="replace"))
        except FileNotFoundError:
            return False
        return last is not None and last[0] + 1 >= REUSE_FROM_ITERATION and abs(last[1]) < REUSE_MAX_ROTATION

    def handle_request(self) -> CallRecord:
        t0 = time.perf_counter()
        n = len(self.calls) + 1
        text = (self.workdir / f"{self.project}.FciInp").read_text()
        reuse = self._reuse_now()
        (self.workdir / "neci_call.inp").write_text(adapt_neci_input(text, self.seed, self.biased_rdms,
                                                                      self.drop_hdf5_pops, reuse, self.calc_lines))
        for name in ("DMAT.1", "PSMAT.1", "PAMAT.1"):  # never let RASSCF read the RDMs of an earlier call
            (self.workdir / name).unlink(missing_ok=True)
        out = self.workdir / f"neci_call_{n}.out"
        with open(out, "w") as f:
            rc = subprocess.run([*self.neci_cmd, "neci_call.inp"], cwd=self.workdir, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        energies = RDM_ENERGY.findall(out.read_text(errors="replace"))
        if rc != 0 or not energies or not all((self.workdir / f"{x}.1").exists() for x in ("DMAT", "PSMAT", "PAMAT")):
            raise RuntimeError(f"NECI call {n} failed (exit code {rc}), see {out}")
        e = float(energies[-1])
        _atomic_write(self.workdir / "NEWCYCLE", f"{e:.14f}\n")
        rec = CallRecord(call=n, energies=[e], trace_d=float("nan"), seconds=time.perf_counter() - t0,
                         metadata=dict(neci_output=out.name, reuse_pops=reuse))
        self.calls.append(rec)
        return rec
