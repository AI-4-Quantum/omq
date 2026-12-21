"""NECIDriver (Stochastic-CASSCF with the real NECI): input changes and one request answered by a stand-in NECI."""

import stat
import sys

import pytest

from omq.cli import main
from omq.transport.neci_fciqmc import NECIDriver, adapt_neci_input, last_iteration

FCIINP = """Title

System read
    electrons 10
endsys

calc
    totalwalkers 5000
endcalc

logging
    hdf5-pops
    print-molcas-rdms
endlog
end
"""

FAKE_NECI = """#!{python}
import pathlib, sys
inp = pathlib.Path(sys.argv[-1]).read_text()
assert "seed 7" in inp and "biased-rdms" in inp and "hdf5-pops" not in inp
for name in ("DMAT", "PSMAT", "PAMAT"):
    pathlib.Path(name + ".1").write_text("     1   1.0\\n")
print(" *TOTAL ENERGY* CALCULATED USING THE *REDUCED DENSITY MATRICES*: -1.0912345678901E+02")
sys.exit({rc})
"""


def test_adapt_neci_input():
    assert adapt_neci_input(FCIINP) == FCIINP  # defaults: RASSCF's input unchanged
    text = adapt_neci_input(FCIINP, seed=7, biased_rdms=True, drop_hdf5_pops=True)
    lines = [line.strip() for line in text.splitlines()]
    assert lines[lines.index("calc") + 1] == "seed 7"
    assert lines[lines.index("logging") + 1] == "biased-rdms"
    assert "hdf5-pops" not in lines and "print-molcas-rdms" in lines
    lines = [line.strip() for line in adapt_neci_input(FCIINP, seed=7, calc_lines=("load-balance-interval 100",)
                                                       ).splitlines()]
    assert lines[lines.index("calc") + 1:lines.index("calc") + 3] == ["seed 7", "load-balance-interval 100"]


def _driver(tmp_path, rc):
    neci = tmp_path / "fake_neci"
    neci.write_text(FAKE_NECI.format(python=sys.executable, rc=rc))
    neci.chmod(neci.stat().st_mode | stat.S_IEXEC)
    inp = tmp_path / "proj.inp"
    inp.write_text("&GATEWAY\n")
    d = NECIDriver(inp, str(neci), tmp_path / "wd", seed=7, biased_rdms=True, drop_hdf5_pops=True, molcas="/nowhere")
    d.workdir.mkdir(parents=True)
    (d.workdir / "proj.FciInp").write_text(FCIINP)
    (d.workdir / "DMAT.1").write_text("stale")
    return d


def test_neci_driver_answers_a_request(tmp_path):
    d = _driver(tmp_path, rc=0)
    rec = d.handle_request()
    assert rec.energies == [-109.12345678901]
    assert float((d.workdir / "NEWCYCLE").read_text()) == -109.12345678901
    assert (d.workdir / "DMAT.1").read_text().startswith("     1")  # written by NECI, not the stale file
    assert (d.workdir / "neci_call_1.out").exists()


def test_neci_driver_reports_a_failed_run(tmp_path):
    d = _driver(tmp_path, rc=3)
    with pytest.raises(RuntimeError, match="NECI call 1 failed"):
        d.handle_request()
    assert not (d.workdir / "NEWCYCLE").exists()


def test_neci_driver_is_single_root_and_cli_has_the_command(tmp_path):
    with pytest.raises(NotImplementedError):
        NECIDriver(tmp_path / "x.inp", "neci", tmp_path, nroots=2, molcas="/nowhere")
    with pytest.raises(SystemExit):
        main(["neci", "--help"])


# the lines make_inp writes (OpenMolcas rasscf/fciqmc_make_inp.F90) and two RASSCF iteration lines (from an N2 run)
POPS_LINES = """calc
    totalwalkers 5000
    #readpops
    #walkcontgrow
    tau-values \\
        max .02 \\
        start user-defined 0.01
endcalc
"""
LOG = """      Iter CI   SX   CI       RASSCF       Energy    max ROT   max BLB
        7   0   10    1  -109.11918107   -2.40E-04*  2.42E-02    3   7 1  2.34E-03*  0.00   1.24
        8   0    9    1  -109.11924391   -6.28E-05*  {rot}    2   5 5 -1.14E-03*  0.00   1.82
"""


def test_reuse_pops_input_and_log_parsing():
    assert adapt_neci_input(POPS_LINES) == POPS_LINES
    lines = [line.strip() for line in adapt_neci_input(POPS_LINES, reuse_pops=True).splitlines()]
    assert "readpops" in lines and "walkcontgrow" in lines and "start from-popsfile" in lines
    assert not any(line.startswith("#") or "user-defined" in line for line in lines)
    assert last_iteration(LOG.format(rot="1.85E-02")) == (8, 1.85e-2)
    assert last_iteration(LOG.format(rot="-4.19E-03*")) == (8, -4.19e-3)
    assert last_iteration("no table yet") is None


def test_reuse_pops_follows_the_embedded_neci_rule(tmp_path):
    d = _driver(tmp_path, rc=0)
    d.log_path = tmp_path / "proj.log"
    assert not d._reuse_now()  # option off
    d.reuse_pops = True
    d.log_path.write_text(LOG.format(rot="5.00E-03"))
    assert not d._reuse_now()  # no POPSFILE from a previous call
    (d.workdir / "POPSFILE").write_text("walkers")
    assert d._reuse_now()  # next call is iteration 9 >= 5 and |max ROT| < 1e-2
    d.log_path.write_text(LOG.format(rot="-1.85E-02"))
    assert not d._reuse_now()  # rotation too large
    d.log_path.write_text(LOG.replace("        8 ", "        3 ").format(rot="5.00E-03"))
    assert not d._reuse_now()  # next call is iteration 4
