"""File transport on top of OpenMolcas' existing external NECI/GUGA handshake.

Per real solver call RASSCF (src/rasscf/fciqmc.F90, OpenMolcas 57e8a6a2):
  1. writes $WorkDir/$Project.FciDmp (and .FciDmp.h5 with HDF5),
  2. writes $WorkDir/$Project.FciInp  <- only on real calls, after the FCIDUMP: our trigger,
  3. polls $WorkDir/NEWCYCLE every second, reads nroots energies, deletes it,
  4. reads $WorkDir/{DMAT,PSMAT,PAMAT}.<root>.
Fake calls (iteration 1B and the final call) rewrite the FCIDUMP but not FciInp and re-read the files.

The input needs, inside &RASSCF:  NECI / GUGA / TOTAlwalkers <dummy> / RDMLinspace <dummy x3>.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from omq import conventions as mc
from omq.solvers.base import Solver


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_result_files(workdir: Path, dm1s, dm2s, energies) -> None:
    """RDM files first, NEWCYCLE last (RASSCF reads the RDMs right after finding NEWCYCLE)."""
    for root, (dm1, dm2) in enumerate(zip(dm1s, dm2s), start=1):
        dmat, psmat, pamat = mc.pack_spinfree_rdms(dm1, dm2)
        for name, arr in (("DMAT", dmat), ("PSMAT", psmat), ("PAMAT", pamat)):
            mc.write_rdm_file(workdir / f"{name}.{root}", arr)
    _atomic_write(workdir / "NEWCYCLE", " ".join(f"{e:.14f}" for e in energies) + "\n")


@dataclass
class CallRecord:
    call: int
    energies: list[float]
    trace_d: float
    seconds: float
    metadata: dict = field(default_factory=dict)


class MolcasFileDriver:
    """Run ``pymolcas`` on ``inp`` and answer every external-solver request with ``solver``."""

    def __init__(self, inp, solver: Solver, workroot, nroots: int = 1, molcas: str | None = None, poll: float = 0.2):
        self.inp = Path(inp).resolve()
        self.project = self.inp.stem
        self.workroot = Path(workroot).resolve()
        self.workdir = self.workroot / self.project
        self.solver = solver
        self.nroots = nroots
        self.molcas = molcas or os.environ.get("MOLCAS")
        if not self.molcas:
            raise RuntimeError("set MOLCAS or pass molcas=<OpenMolcas build dir>")
        self.poll = poll
        self.calls: list[CallRecord] = []
        self.log_path: Path | None = None  # the OpenMolcas log of the running job (set by run)

    def _trigger_stamp(self):
        try:
            st = (self.workdir / f"{self.project}.FciInp").stat()
        except FileNotFoundError:
            return None
        return st.st_mtime_ns, st.st_ino, st.st_size

    def handle_request(self) -> CallRecord:
        t0 = time.perf_counter()
        problem = mc.read_molcas_fcidump(self.workdir / f"{self.project}.FciDmp")
        dump = os.environ.get("OMQ_DUMP_DIR")  # debugging: keep every problem as an FCIDUMP (as the socket server)
        if dump:
            os.makedirs(dump, exist_ok=True)
            mc.write_fcidump(os.path.join(dump, f"call_{len(self.calls) + 1}.FCIDUMP"), problem)
        result = self.solver.solve(problem, nroots=self.nroots)
        write_result_files(self.workdir, result.dm1, result.dm2, result.energies)
        rec = CallRecord(
            call=len(self.calls) + 1,
            energies=[float(e) for e in result.energies],
            trace_d=float(np.trace(result.dm1[0])),
            seconds=time.perf_counter() - t0,
            metadata=result.metadata,
        )
        self.calls.append(rec)
        return rec

    def run(self, log=None, verbose: bool = True) -> int:
        self.workdir.mkdir(parents=True, exist_ok=True)
        stale = self.workdir / "NEWCYCLE"
        if stale.exists():
            stale.unlink()  # a stale NEWCYCLE would let RASSCF continue without us
        out = Path(log) if log else self.inp.with_suffix(".log")
        self.log_path = out
        env = dict(os.environ, MOLCAS=self.molcas, MOLCAS_WORKDIR=str(self.workroot), MOLCAS_PROJECT=self.project)
        last = self._trigger_stamp()

        def _terminate(signum, frame):  # kill / batch time limit: leave through the clean-up below as for Ctrl-C
            raise SystemExit(128 + signum)

        own_handler = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGTERM, _terminate) if own_handler else None
        try:
            return self._run(out, env, last, verbose)
        finally:
            if own_handler:
                signal.signal(signal.SIGTERM, previous)

    def _run(self, out, env, last, verbose: bool) -> int:
        with open(out, "w") as logf:
            proc = subprocess.Popen(
                [f"{self.molcas}/pymolcas", str(self.inp)], stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=self.inp.parent,
                start_new_session=True,  # own process group: pymolcas and its module executables stop together
            )
            try:
                while proc.poll() is None:
                    stamp = self._trigger_stamp()
                    if stamp is not None and stamp != last:
                        last = stamp
                        rec = self.handle_request()
                        if verbose:
                            es = " ".join(f"{e:.10f}" for e in rec.energies)
                            print(f"[omq] call {rec.call}: E = {es}  ({rec.seconds:.2f} s, {self.solver.name})", flush=True)
                    time.sleep(self.poll)
            except BaseException:
                # never leave RASSCF waiting for a NEWCYCLE that will not come; terminating pymolcas
                # alone orphans the running module executable, so signal the whole group
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                raise
        summary = {"returncode": proc.returncode, "solver": self.solver.name, "calls": [r.__dict__ for r in self.calls]}
        self.inp.with_suffix(".omq.json").write_text(json.dumps(summary, indent=1, default=str))
        return proc.returncode
