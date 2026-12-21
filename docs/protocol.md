# Socket protocol `omq-socket/1`

This document describes the connection between the CASSCF implementation of OpenMolcas (module RASSCF) and an
external active-space solver. OpenMolcas is the **client**. It connects to a long-running **solver server**, here
`omq serve`, and sends one request per CI step of the CASSCF macroiterations. The server returns the energies and
the spin-free 1- and 2-body reduced density matrices (RDMs). The orbital optimization stays in OpenMolcas.

The reference implementations are `omq.transport.socket` (Python server and client) and, on the OpenMolcas side,
`src/rasscf/omq_socket.c` and `src/rasscf/socket_solver.F90`.

## Addresses and connection

- Server: `omq serve --listen unix:PATH ...` or `omq serve --listen tcp:HOST:PORT ...`. The server is started
  before OpenMolcas and keeps running over the whole calculation, and also over several OpenMolcas runs.
- OpenMolcas: the keyword `SOCKet` in `&RASSCF`, with the address on the next line, e.g.

  ```
  &RASSCF
    ...
    SOCKet
      unix:/tmp/omq.sock
  ```

- A UNIX-domain socket is the default choice for a server on the same node. TCP is meant for remote servers, for
  example through an SSH tunnel, and should be combined with a shared token.
- Only MPI rank 0 of OpenMolcas talks to the server. It broadcasts the results to the other ranks.

Environment variables of the OpenMolcas client:

| variable | meaning |
|---|---|
| `OMQ_SESSION` | session name sent in `HELLO` (default: the project name) |
| `OMQ_TOKEN` | shared secret sent in `HELLO`; the server rejects the connection if it does not match its own token |
| `OMQ_TIMEOUT` | seconds to wait for a message from the server (default: no limit) |

## Framing

All numbers are little-endian. Every message consists of a 32-byte header and a payload.

**Header**

| bytes | field | value |
|---|---|---|
| 0–3 | magic | `OMQS` |
| 4–5 | protocol version (u16) | 1 |
| 6–7 | message type (u16) | see below |
| 8–11 | flags (u32) | 0 |
| 12–19 | request id (u64) | |
| 20–27 | payload length in bytes (u64) | at most 2^34 |
| 28–31 | reserved (u32) | 0 |

**Payload.** A sequence of self-describing fields:

| bytes | field | |
|---|---|---|
| 0–15 | name | ASCII, padded with NUL bytes |
| 16 | data type (u8) | 1 = int64, 2 = float64, 3 = UTF-8 text |
| 17–23 | padding | |
| 24–31 | count (u64) | number of elements; number of bytes for text |
| 32– | data | padded with NUL bytes to a multiple of 8 bytes |

Receivers ignore fields they do not know. A receiver checks the magic, the version and the lengths. Malformed input
is answered with `ERROR`, and the connection is closed.

## Messages

| type | name | direction | fields |
|---|---|---|---|
| 1 | `HELLO` | client → server | `protocol` (int, = 1), `client` (text), `session` (text), `token` (text, optional) |
| 2 | `WELCOME` | server → client | `server` (text), `solver` (text), `max_roots` (int) |
| 3 | `REQUEST` | client → server | the active-space problem, see below |
| 4 | `PROGRESS` | server → client | `message` (text), `elapsed` (float, seconds); any number before `RESULT` |
| 5 | `RESULT` | server → client | energies and RDMs, see below |
| 6 | `ERROR` | either | `message` (text), `fatal` (int) |
| 7 | `BYE` | client → server | none |

A connection starts with `HELLO` and `WELCOME`. The client then sends any number of `REQUEST` messages, each answered
by zero or more `PROGRESS` messages and one `RESULT` or `ERROR`, and ends with `BYE`.

### `REQUEST`

| field | type | meaning |
|---|---|---|
| `norb`, `nelec`, `ms2` | int | number of active orbitals, active electrons, 2 M_S |
| `isym` | int | target irreducible representation, 0-based |
| `orbsym` | int[norb] | irreducible representations of the active orbitals, 1-based OpenMolcas labels |
| `nroots` | int | number of states in the (state-averaged) optimization |
| `lroots` | int | number of states the CI step has to compute (OpenMolcas `LRoots`) |
| `iroot` | int[nroots] | 1-based indices of the states in the optimization |
| `weight` | float[nroots] | weights of these states |
| `iter`, `actual_iter`, `ifinal` | int | macroiteration counters of RASSCF |
| `ecore` | float | core energy (nuclear repulsion and inactive electrons) |
| `fock_idx`, `fock_val` | int[2n], float[n] | one-body integrals in the active space (inactive Fock matrix), as index pairs and values |
| `twoel_idx`, `twoel_val` | int[4m], float[m] | two-electron integrals (tu\|vx) in the active space, as index quadruples and values |

The integral tables have the same content and index convention as the FCIDUMP that RASSCF writes for its file
interface. `omq.conventions` reads both.

### `RESULT`

| field | type | meaning |
|---|---|---|
| `status` | int | 0 |
| `energies` | float[lroots] | total energies of the lowest `lroots` states |
| `dmat` | float[norb(norb+1)/2] | spin-free 1-RDM, weighted over the states of `iroot` |
| `psmat`, `pamat` | float[npair(npair+1)/2] | symmetric and antisymmetric parts of the spin-free 2-RDM, weighted, with npair = norb(norb+1)/2 |
| `dspn` | float[norb(norb+1)/2] | spin density; zeros if the solver does not provide it |
| `info` | text | JSON with solver metadata (subspace size, timings and so on) |
| `root_dmat`, `root_psmat`, `root_pamat`, `root_dspn` | float | only for more than one state: the same quantities for each state of `iroot`, concatenated in this order |

The RDMs are packed in the layout of OpenMolcas (`DMAT`, `PSMAT`, `PAMAT`), so that RASSCF uses them without
conversion. `omq.conventions` converts between this layout and full arrays.

## Semantics

- **Request id.** OpenMolcas sends `100000 iter + 10 actual_iter + ifinal`. The server stores the last result of
  every session together with its request id. A client that reconnects and repeats a request gets the stored result
  without a second solve.
- **Calls without a solve.** RASSCF calls the CI step twice without new orbitals: in the second half of the first
  macroiteration (`actual_iter = 1`) and after convergence (`ifinal = 2`). The client reuses the last result in both
  cases, as RASSCF does for its NECI interface, and sends no request. With the keyword `SOCFinal` the client
  sends a request after convergence as well.
- **Final orbitals.** After convergence RASSCF transforms the active orbitals to natural orbitals. The client then
  rotates the reused RDMs to these orbitals. The keyword `KEEPactive` skips this final transformation.
- **Sessions.** The server keeps one solver object per session name. Its state, such as the accumulated
  configurations of a sample-based solver or the circuit parameters of a variational solver, therefore carries over
  from one macroiteration to the next and, with the same session name, from one OpenMolcas run to the next. A new
  session name gets a new solver.
- **Progress.** While a request is being solved, the server sends `PROGRESS` every few seconds (`omq serve
  --heartbeat`). OpenMolcas prints these messages, so that a long solve, for example a queued quantum job, is
  visible in its output.
- **Errors.** If the solver raises an exception, the server sends `ERROR` and OpenMolcas stops with the message.
  If the server dies, OpenMolcas notices the closed connection and stops as well.

## Python reference client

`omq.transport.socket.Client` sends requests built from an `ActiveSpaceProblem` and is used in the tests
(`tests/test_socket.py`). It is the shortest way to test a new server implementation:

```python
from omq.conventions import read_molcas_fcidump
from omq.transport.socket import Client

problem = read_molcas_fcidump("FCIDUMP")
with Client("unix:/tmp/omq.sock", session="test") as client:
    fields = client.solve(problem, request_id=1, nroots=1)  # the RESULT fields
print(fields["energies"])
```
