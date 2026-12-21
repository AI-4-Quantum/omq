"""MolcasFileDriver: a terminated driver must not leave pymolcas (and RASSCF waiting for NEWCYCLE) behind."""

import os
import signal
import subprocess
import sys
import time

FAKE_PYMOLCAS = """#!/bin/sh
sleep 60 &
echo $! > "{pidfile}"
wait
"""

DRIVER = """
import sys
from types import SimpleNamespace
from omq.transport.files import MolcasFileDriver
inp, workroot, molcas = sys.argv[1:4]
MolcasFileDriver(inp, SimpleNamespace(name="none"), workroot, molcas=molcas).run(verbose=False)
"""


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_sigterm_stops_pymolcas_and_its_children(tmp_path):
    molcas = tmp_path / "molcas"
    molcas.mkdir()
    pidfile = tmp_path / "child.pid"
    (molcas / "pymolcas").write_text(FAKE_PYMOLCAS.format(pidfile=pidfile))
    (molcas / "pymolcas").chmod(0o755)
    inp = tmp_path / "proj.inp"
    inp.write_text("&GATEWAY\n")
    driver = subprocess.Popen([sys.executable, "-c", DRIVER, str(inp), str(tmp_path / "wd"), str(molcas)])
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    assert _alive(child)
    driver.send_signal(signal.SIGTERM)
    assert driver.wait(timeout=10) == 128 + signal.SIGTERM
    for _ in range(100):  # the module executable (here: sleep) goes with pymolcas' process group
        if not _alive(child):
            break
        time.sleep(0.05)
    assert not _alive(child)
