"""Socket transport, protocol ``omq-socket/1`` (specification: docs/protocol.md).

OpenMolcas RASSCF is the client and connects to a long-running solver server. Frames are a
32-byte little-endian header (magic ``OMQS``, version, message type, flags, request id, payload
length) followed by self-describing fields (16-byte name, dtype, count, data padded to 8 bytes).

The server keeps one solver per session (so e.g. an SQD configuration pool survives between
macroiterations and OpenMolcas runs), caches the last result per session and request id (a client
may safely repeat a request after reconnecting), sends PROGRESS heartbeats while solving and
turns solver exceptions into ERROR messages.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from omq import conventions as mc
from omq.solvers.base import Solver

MAGIC = b"OMQS"
VERSION = 1
HELLO, WELCOME, REQUEST, PROGRESS, RESULT, ERROR, BYE = range(1, 8)
NAMES = {HELLO: "HELLO", WELCOME: "WELCOME", REQUEST: "REQUEST", PROGRESS: "PROGRESS", RESULT: "RESULT",
         ERROR: "ERROR", BYE: "BYE"}
HEADER = struct.Struct("<4sHHIQQI")  # magic, version, type, flags, request id, payload length, reserved
FIELD = struct.Struct("<16sB7xQ")  # name, dtype, count
INT64, FLOAT64, TEXT = 1, 2, 3
MAX_PAYLOAD = 1 << 34


class ProtocolError(RuntimeError):
    pass


class RemoteError(RuntimeError):
    """An ERROR message from the peer."""


def encode_fields(fields: dict) -> bytes:
    parts = []
    for name, value in fields.items():
        key = name.encode()
        if len(key) > 16:
            raise ValueError(f"field name too long: {name}")
        if isinstance(value, str):
            data = value.encode()
            dtype, count = TEXT, len(data)
        else:
            arr = np.asarray(value)
            if arr.dtype.kind in "iub":
                data, dtype = arr.astype("<i8").tobytes(), INT64
            elif arr.dtype.kind == "f":
                data, dtype = arr.astype("<f8").tobytes(), FLOAT64
            else:
                raise TypeError(f"field {name}: unsupported dtype {arr.dtype}")
            count = arr.size
        parts.append(FIELD.pack(key.ljust(16, b"\0"), dtype, count) + data + b"\0" * ((-len(data)) % 8))
    return b"".join(parts)


def decode_fields(payload: bytes) -> dict:
    fields, pos = {}, 0
    while pos < len(payload):
        if pos + FIELD.size > len(payload):
            raise ProtocolError("truncated field header")
        raw, dtype, count = FIELD.unpack_from(payload, pos)
        pos += FIELD.size
        name = raw.rstrip(b"\0").decode()
        nbytes = count if dtype == TEXT else 8 * count
        if pos + nbytes > len(payload):
            raise ProtocolError(f"truncated field {name}")
        chunk = payload[pos:pos + nbytes]
        if dtype == TEXT:
            fields[name] = chunk.decode()
        elif dtype == INT64:
            fields[name] = np.frombuffer(chunk, dtype="<i8").copy()
        elif dtype == FLOAT64:
            fields[name] = np.frombuffer(chunk, dtype="<f8").copy()
        else:
            raise ProtocolError(f"field {name}: unknown dtype {dtype}")
        pos += nbytes + ((-nbytes) % 8)
    return fields


def encode_message(mtype: int, request_id: int = 0, fields: dict | None = None) -> bytes:
    payload = encode_fields(fields or {})
    return HEADER.pack(MAGIC, VERSION, mtype, 0, request_id, len(payload), 0) + payload


def parse_header(raw: bytes) -> tuple[int, int, int]:
    magic, version, mtype, _flags, request_id, length, _ = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ProtocolError(f"bad magic {magic!r}")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if mtype not in NAMES:
        raise ProtocolError(f"unknown message type {mtype}")
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload too large ({length} bytes)")
    return mtype, request_id, length


def scalar(fields: dict, name: str, default=None):
    if name not in fields:
        if default is None:
            raise ProtocolError(f"missing field {name}")
        return default
    value = fields[name]
    return value if isinstance(value, str) else value[0].item()


def parse_address(address: str) -> tuple[str, object]:
    """'unix:/path' -> ('unix', path); 'tcp:host:port' -> ('tcp', (host, port))."""
    kind, _, rest = address.partition(":")
    if kind == "unix" and rest:
        if len(rest.encode()) > 100:  # sun_path is 104 bytes on macOS, 108 on Linux
            raise ValueError(f"UNIX socket path too long ({len(rest.encode())} bytes > 100): {rest}; use a shorter "
                             "or relative path")
        return "unix", rest
    if kind == "tcp":
        host, _, port = rest.rpartition(":")
        return "tcp", (host or "127.0.0.1", int(port))
    raise ValueError(f"address must be unix:/path or tcp:host:port, got {address!r}")


# ------------------------------------------------------------------------------------------------
# request <-> problem / result


def request_fields(problem: mc.ActiveSpaceProblem, *, nroots=1, iroot=None, weight=None, iteration=0,
                   actual_iter=0, ifinal=0, lroots=None) -> dict:
    fock_idx, fock_val, twoel_idx, twoel_val = mc.problem_tables(problem)
    iroot = list(range(1, nroots + 1)) if iroot is None else list(iroot)
    weight = [1.0 / len(iroot)] * len(iroot) if weight is None else list(weight)
    lroots = max(iroot) if lroots is None else lroots
    return dict(norb=[problem.norb], nelec=[problem.nelec], ms2=[problem.ms2], isym=[problem.isym],
                orbsym=list(problem.orbsym), nroots=[nroots], lroots=[lroots], iroot=iroot,
                weight=np.asarray(weight, float),
                iter=[iteration], actual_iter=[actual_iter], ifinal=[ifinal], ecore=np.array([problem.ecore]),
                fock_idx=fock_idx, fock_val=fock_val, twoel_idx=twoel_idx, twoel_val=twoel_val)


def problem_from_request(fields: dict) -> mc.ActiveSpaceProblem:
    return mc.problem_from_tables(
        scalar(fields, "norb"), scalar(fields, "nelec"), scalar(fields, "ms2"), scalar(fields, "isym"),
        fields["orbsym"], scalar(fields, "ecore"), fields["fock_idx"], fields["fock_val"],
        fields["twoel_idx"], fields["twoel_val"])


def result_fields(result, iroot, weight, norb: int) -> dict:
    """Weighted (state-averaged) spin-free RDMs, packed in OpenMolcas' DMAT/PSMAT/PAMAT layout.

    With more than one root also root_dmat/root_dspn/root_psmat/root_pamat: the packed RDMs of
    each root in the order of iroot, concatenated (OpenMolcas stores them per state at the end).
    """
    dm1 = sum(w * result.dm1[r - 1] for r, w in zip(iroot, weight))
    dm2 = sum(w * result.dm2[r - 1] for r, w in zip(iroot, weight))
    dmat, psmat, pamat = mc.pack_spinfree_rdms(dm1, dm2)
    info = json.dumps(result.metadata, default=str)
    out = dict(status=[0], energies=np.asarray(result.energies, float), dmat=dmat, psmat=psmat, pamat=pamat,
               dspn=np.zeros(mc.n_tri(norb)), info=info)
    if len(iroot) > 1:
        packed = [mc.pack_spinfree_rdms(result.dm1[r - 1], result.dm2[r - 1]) for r in iroot]
        out.update(root_dmat=np.concatenate([p[0] for p in packed]),
                   root_psmat=np.concatenate([p[1] for p in packed]),
                   root_pamat=np.concatenate([p[2] for p in packed]),
                   root_dspn=np.zeros(len(iroot) * mc.n_tri(norb)))
    return out


# ------------------------------------------------------------------------------------------------
# server


@dataclass
class Session:
    solver: Solver
    last_request: int | None = None
    last_result: dict | None = None
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class SolverServer:
    """Long-running solver server. ``solver_factory()`` makes one solver per session."""

    def __init__(self, solver_factory: Callable[[], Solver], address: str, token: str | None = None,
                 heartbeat: float = 5.0, log=None):
        self.solver_factory = solver_factory
        self.kind, self.target = parse_address(address)
        self.address = address
        self.token = token
        self.heartbeat = heartbeat
        self.log = log or (lambda *a: print(*a, flush=True))
        self.sessions: dict[str, Session] = {}
        self._server = None
        self._loop = None
        self.ready = threading.Event()

    async def _send(self, writer, mtype, request_id=0, fields=None):
        writer.write(encode_message(mtype, request_id, fields))
        await writer.drain()

    async def _recv(self, reader):
        mtype, request_id, length = parse_header(await reader.readexactly(HEADER.size))
        return mtype, request_id, decode_fields(await reader.readexactly(length) if length else b"")

    async def _handle(self, reader, writer):
        session_name = None
        try:
            mtype, _, fields = await self._recv(reader)
            if mtype != HELLO:
                raise ProtocolError("expected HELLO")
            if scalar(fields, "protocol", 0) != VERSION:
                raise ProtocolError(f"client protocol {scalar(fields, 'protocol', 0)} != {VERSION}")
            if self.token is not None and fields.get("token") != self.token:
                raise ProtocolError("authentication failed")
            session_name = fields.get("session") or "default"
            session = self.sessions.get(session_name)
            if session is None:
                session = self.sessions[session_name] = Session(self.solver_factory())
            self.log(f"[omq-socket] {fields.get('client', '?')} connected, session {session_name!r}")
            await self._send(writer, WELCOME, 0, dict(server="omq", solver=getattr(session.solver, "name", "?"),
                                                    max_roots=[16]))
            while True:
                mtype, request_id, fields = await self._recv(reader)
                if mtype == BYE:
                    break
                if mtype != REQUEST:
                    raise ProtocolError(f"unexpected {NAMES[mtype]}")
                await self._serve_request(writer, session, request_id, fields)
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            self.log(f"[omq-socket] session {session_name!r}: connection closed")
        except ProtocolError as err:
            self.log(f"[omq-socket] protocol error: {err}")
            try:
                await self._send(writer, ERROR, 0, dict(message=str(err), fatal=[1]))
            except (ConnectionError, OSError):
                pass
        finally:
            writer.close()

    async def _serve_request(self, writer, session: Session, request_id: int, fields: dict):
        if session.last_request == request_id and session.last_result is not None:
            self.log(f"[omq-socket] request {request_id}: repeated, sending cached result")
            await self._send(writer, RESULT, request_id, session.last_result)
            return
        t0 = time.perf_counter()
        nroots = scalar(fields, "nroots", 1)
        iroot = [int(x) for x in fields.get("iroot", np.arange(1, nroots + 1))]
        weight = [float(x) for x in fields.get("weight", np.full(nroots, 1.0 / nroots))]
        nsolve = max(scalar(fields, "lroots", 0), max(iroot))  # OpenMolcas wants lroots energies

        def work():
            with session.lock:
                problem = problem_from_request(fields)
                dump = os.environ.get("OMQ_DUMP_DIR")  # debugging: keep every received problem as an FCIDUMP
                if dump:
                    os.makedirs(dump, exist_ok=True)
                    mc.write_fcidump(os.path.join(dump, f"request_{request_id}.FCIDUMP"), problem)
                if hasattr(session.solver, "request_info"):
                    session.solver.request_info = {k: scalar(fields, k, 0) for k in ("iter", "actual_iter", "ifinal")}
                    session.solver.request_info.update(iroot=iroot, weight=weight)
                result = session.solver.solve(problem, nroots=nsolve)
                return result_fields(result, iroot, weight, problem.norb)

        task = asyncio.get_running_loop().run_in_executor(None, work)
        while True:
            try:
                out = await asyncio.wait_for(asyncio.shield(task), self.heartbeat)
                break
            except TimeoutError:
                await self._send(writer, PROGRESS, request_id,
                                 dict(message="solving", elapsed=[time.perf_counter() - t0]))
            except Exception as err:  # the solver raised
                self.log(f"[omq-socket] request {request_id}: solver failed: {err!r}")
                await self._send(writer, ERROR, request_id, dict(message=f"solver failed: {err!r}", fatal=[1]))
                return
        session.calls += 1
        session.last_request, session.last_result = request_id, out
        energies = " ".join(f"{e:.10f}" for e in out["energies"])
        self.log(f"[omq-socket] request {request_id}: E = {energies} ({time.perf_counter() - t0:.2f} s)")
        # the server's own fields win over solver metadata with the same names (e.g. "seconds")
        record = {**json.loads(out["info"]), "request": request_id, "seconds": time.perf_counter() - t0,
                  "energies": [float(e) for e in out["energies"]]}
        self.log("[omq-socket] info " + json.dumps(record, default=str))
        await self._send(writer, RESULT, request_id, out)

    async def _main(self):
        self._loop = asyncio.get_running_loop()
        if self.kind == "unix":
            import os

            if os.path.exists(self.target):
                os.unlink(self.target)  # stale socket file from an earlier server
            self._server = await asyncio.start_unix_server(self._handle, path=self.target)
        else:
            host, port = self.target
            self._server = await asyncio.start_server(self._handle, host=host, port=port)
        self.log(f"[omq-socket] listening on {self.address}")
        self.ready.set()
        async with self._server:
            await self._server.serve_forever()

    def serve_forever(self):
        try:
            asyncio.run(self._main())
        except asyncio.CancelledError:
            pass

    def start_in_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        self.ready.wait(10)
        return thread

    def stop(self):
        if self._loop is not None and self._server is not None:
            self._loop.call_soon_threadsafe(self._server.close)


# ------------------------------------------------------------------------------------------------
# reference client (what OpenMolcas does in Fortran/C)


class Client:
    def __init__(self, address: str, session: str = "default", token: str | None = None,
                 timeout: float | None = None, name: str = "omq reference client"):
        self.address, self.session, self.token, self.timeout, self.name = address, session, token, timeout, name
        self.sock: socket.socket | None = None
        self.progress: list[str] = []
        self.welcome: dict = {}

    def connect(self) -> Client:
        kind, target = parse_address(self.address)
        family = socket.AF_UNIX if kind == "unix" else socket.AF_INET
        self.sock = socket.socket(family, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(target)
        hello = dict(protocol=[VERSION], client=self.name, session=self.session)
        if self.token is not None:
            hello["token"] = self.token
        self._send(HELLO, 0, hello)
        mtype, _, fields = self._recv()
        if mtype != WELCOME:
            raise RemoteError(fields.get("message", f"expected WELCOME, got {NAMES[mtype]}"))
        self.welcome = fields
        return self

    def _send(self, mtype, request_id, fields):
        self.sock.sendall(encode_message(mtype, request_id, fields))

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed the connection")
            buf += chunk
        return bytes(buf)

    def _recv(self):
        mtype, request_id, length = parse_header(self._recv_exact(HEADER.size))
        return mtype, request_id, decode_fields(self._recv_exact(length) if length else b"")

    def solve(self, problem: mc.ActiveSpaceProblem, request_id: int, **kwargs) -> dict:
        """Send a REQUEST, collect PROGRESS messages, return the RESULT fields."""
        self._send(REQUEST, request_id, request_fields(problem, **kwargs))
        while True:
            mtype, rid, fields = self._recv()
            if mtype == PROGRESS:
                self.progress.append(fields.get("message", ""))
                continue
            if mtype == ERROR:
                raise RemoteError(fields.get("message", "?"))
            if mtype != RESULT or rid != request_id:
                raise ProtocolError(f"expected RESULT {request_id}, got {NAMES[mtype]} {rid}")
            return fields

    def close(self):
        if self.sock is not None:
            try:
                self._send(BYE, 0, {})
            finally:
                self.sock.close()
                self.sock = None

    def __enter__(self):
        return self.connect()

    def __exit__(self, *exc):
        self.close()
