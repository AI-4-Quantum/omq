"""Socket transport (protocol omq-socket/1): framing, server/client round trips, semantics."""

import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from omq import conventions as mc
from omq.solvers import make_solver
from omq.solvers.base import Solver
from omq.transport import socket as sock
from test_solvers import random_problem


def test_fields_round_trip():
    fields = dict(a=[1, 2, 3], b=np.array([0.5, -1e-300, 3.25]), c="text with ü", d=np.zeros(0))
    out = sock.decode_fields(sock.encode_fields(fields))
    assert out["a"].tolist() == [1, 2, 3] and out["b"].tolist() == [0.5, -1e-300, 3.25]
    assert out["c"] == "text with ü" and out["d"].size == 0
    msg = sock.encode_message(sock.REQUEST, 42, fields)
    assert len(msg) % 8 == 0 and msg[:4] == b"OMQS"
    assert sock.parse_header(msg[:32]) == (sock.REQUEST, 42, len(msg) - 32)
    with pytest.raises(sock.ProtocolError):
        sock.parse_header(b"XXXX" + msg[4:32])


def test_tables_round_trip():
    prob = random_problem(norb=5, nelec=4, ms2=0, seed=3)
    back = mc.problem_from_tables(prob.norb, prob.nelec, prob.ms2, prob.isym, prob.orbsym, prob.ecore,
                                  *mc.problem_tables(prob))
    assert np.allclose(back.h1, prob.h1) and np.allclose(back.eri, prob.eri)


class SlowFailing(Solver):
    name = "slow"

    def __init__(self, delay=0.0, fail=False):
        self.delay, self.fail, self.calls = delay, fail, 0

    def solve(self, problem, nroots=1):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail:
            raise ValueError("boom")
        return make_solver("pyscf-fci").solve(problem, nroots)


@pytest.fixture
def server_factory():
    servers = []

    def start(factory, token=None, heartbeat=5.0):
        path = Path(tempfile.mkdtemp()) / "omq.sock"
        srv = sock.SolverServer(factory, f"unix:{path}", token=token, heartbeat=heartbeat, log=lambda *a: None)
        srv.start_in_thread()
        servers.append(srv)
        return srv

    yield start
    for srv in servers:
        srv.stop()


def test_socket_result_equals_direct_solve_and_repeat_is_cached(server_factory):
    prob = random_problem(norb=5, nelec=4, ms2=0, seed=4)
    direct = make_solver("pyscf-fci").solve(prob)
    dmat, psmat, pamat = mc.pack_spinfree_rdms(direct.dm1[0], direct.dm2[0])
    solver = SlowFailing()
    srv = server_factory(lambda: solver)
    with sock.Client(srv.address, session="t1") as client:
        assert client.welcome["solver"] == "slow"
        out = client.solve(prob, request_id=10)
        out2 = client.solve(prob, request_id=10)  # same id: cached, no second solve
        out3 = client.solve(prob, request_id=11)
    assert solver.calls == 2
    assert np.isclose(out["energies"][0], direct.energies[0])
    assert np.allclose(out["dmat"], dmat) and np.allclose(out["psmat"], psmat) and np.allclose(out["pamat"], pamat)
    assert np.array_equal(out2["dmat"], out["dmat"]) and np.isclose(out3["energies"][0], out["energies"][0])


def test_sessions_keep_their_solver_across_connections(server_factory):
    made = []

    def factory():
        made.append(SlowFailing())
        return made[-1]

    srv = server_factory(factory)
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=1)
    for rid in (1, 2):
        with sock.Client(srv.address, session="run-A") as c:
            c.solve(prob, request_id=rid)
    with sock.Client(srv.address, session="run-B") as c:
        c.solve(prob, request_id=1)
    assert len(made) == 2 and made[0].calls == 2 and made[1].calls == 1


def test_progress_heartbeats_and_errors(server_factory):
    prob = random_problem(norb=4, nelec=4, ms2=0, seed=2)
    srv = server_factory(lambda: SlowFailing(delay=0.35), heartbeat=0.1)
    with sock.Client(srv.address, session="slow") as c:
        c.solve(prob, request_id=1)
        assert len(c.progress) >= 2
    srv = server_factory(lambda: SlowFailing(fail=True))
    with sock.Client(srv.address, session="bad") as c:
        with pytest.raises(sock.RemoteError, match="boom"):
            c.solve(prob, request_id=1)


def test_token_is_checked(server_factory):
    srv = server_factory(lambda: SlowFailing(), token="secret")
    with pytest.raises(sock.RemoteError, match="authentication"):
        sock.Client(srv.address, token="wrong").connect()
    with sock.Client(srv.address, token="secret") as c:
        assert c.welcome["server"] == "omq"


def test_socket_state_average_sends_each_root(server_factory):
    prob = random_problem(norb=5, nelec=4, ms2=0, seed=6)
    direct = make_solver("pyscf-fci").solve(prob, nroots=3)
    srv = server_factory(lambda: make_solver("pyscf-fci"))
    w = [0.5, 0.3, 0.2]
    with sock.Client(srv.address, session="sa") as client:
        out = client.solve(prob, nroots=3, weight=w, request_id=20)
    assert np.allclose(out["energies"], direct.energies)
    packed = [mc.pack_spinfree_rdms(direct.dm1[r], direct.dm2[r]) for r in range(3)]
    for k, name in enumerate(("dmat", "psmat", "pamat")):
        assert np.allclose(out[name], sum(wi * p[k] for wi, p in zip(w, packed)))
        assert np.allclose(out["root_" + name], np.concatenate([p[k] for p in packed]))
    assert out["root_dspn"].size == 3 * mc.n_tri(prob.norb)


class ClashingMetadata(Solver):
    """Solver metadata with the same names as the server's own log fields (regression: crashed the server)."""

    name = "clash"

    def solve(self, problem, nroots=1):
        res = make_solver("pyscf-fci").solve(problem, nroots)
        res.metadata.update(seconds="solver value", request="solver value", energies="solver value")
        return res


def test_solver_metadata_cannot_clash_with_server_fields():
    import json

    lines = []
    path = Path(tempfile.mkdtemp()) / "omq.sock"
    srv = sock.SolverServer(lambda: ClashingMetadata(), f"unix:{path}", log=lines.append)
    srv.start_in_thread()
    try:
        prob = random_problem(norb=4, nelec=4, ms2=0, seed=2)
        with sock.Client(srv.address, session="clash") as client:
            out = client.solve(prob, request_id=7)
    finally:
        srv.stop()
    assert np.isfinite(out["energies"][0])
    info = [json.loads(l.split("info ", 1)[1]) for l in lines if "] info " in l]
    assert info and info[-1]["request"] == 7 and isinstance(info[-1]["seconds"], float)
    assert info[-1]["energies"] == [float(out["energies"][0])]
