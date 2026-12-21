# omq: external (quantum) active-space solvers for OpenMolcas CASSCF

`omq` connects the CASSCF implementation of [OpenMolcas](https://gitlab.com/Molcas/OpenMolcas) (module RASSCF) to
active-space solvers written in Python: sample-based quantum diagonalization with spin adaptation (configurations
of the samples promoted to all configuration state functions of the target spin), Krylov sampling (SKQD, SqDRIFT),
VQE, VarQITE and exact solvers. In every macroiteration RASSCF sends the active-space Hamiltonian and receives
energies and spin-free 1- and 2-body reduced density matrices (RDMs); the orbital optimization stays OpenMolcas's own.

Research code that goes with the paper given under [How to cite](#how-to-cite).

## Requirements

- **OpenMolcas** with the changes in [AI-4-Quantum/openmolcas-socket-solver](https://github.com/AI-4-Quantum/openmolcas-socket-solver)
  for the socket transport (keywords `SOCKet`, `SOCFinal`, `KEEPactive`). The file transport (`omq run`, `omq neci`) uses OpenMolcas's
  existing NECI interface and also works with OpenMolcas master. See "Final RDMs" below.
- **guga-subspace-solver** ([AI-4-Quantum/guga-subspace-solver](https://github.com/AI-4-Quantum/guga-subspace-solver))
  for the solvers `sqd-csf` and `neci-guga`, and for `sqd-det --det-subspace sampled`; set `OMQ_NECI_GUGA` to the
  executable `guga_subspace_solver`. For `omq neci`: a NECI FCIQMC binary,
  preferably `dneci` (replica pairs, unbiased RDMs).
- **Python** ≥ 3.10 with numpy and scipy; the extras pull in PySCF, Qiskit, ffsim and qiskit-addon-sqd.

```bash
pip install -e ".[qiskit,sqd,test]"
```

## Three ways to run

### 1. Socket transport: `omq serve`

`omq` runs as a solver server, and RASSCF connects to it as a client. The server keeps one solver per session for the
whole CASSCF run (needed, for example, to keep sampled configurations from one iteration to the next), reports its
progress and turns solver errors into error messages for OpenMolcas. The protocol is specified in
[docs/protocol.md](docs/protocol.md).

```
&RASSCF
  ...
  SOCKet
    unix:/tmp/omq.sock
```

```bash
omq serve --listen unix:/tmp/omq.sock --solver sqd-csf --sampler skqd --accumulate --shots 1000 &
pymolcas input.inp
```

- Address: `unix:PATH` or `tcp:HOST:PORT`.
- Server options: `--token` (shared secret, default `$OMQ_TOKEN`) and `--heartbeat` (seconds between progress
  messages).
- OpenMolcas side: `OMQ_SESSION` (session name, default: the project name), `OMQ_TOKEN`, `OMQ_TIMEOUT` (seconds to
  wait for the server).
- State averaging (`CIRoot`, also state-specific through zero weights) is supported.

### 2. File transport: `omq run`

`omq` starts `pymolcas` itself and answers the requests of OpenMolcas's existing NECI file handshake (FCIDUMP and
NECI input written by RASSCF; `NEWCYCLE` and the RDM files `DMAT`, `PSMAT`, `PAMAT` written back). The input needs the
NECI keywords; their values are not used:

```
&RASSCF
  ...
  NECI
  GUGA
  TOTAlwalkers
    1000
  RDMLinspace
    1 1 1
```

```bash
omq run input.inp --workroot /tmp/omq --solver neci-guga
```

### 3. Stochastic-CASSCF with NECI: `omq neci`

Runs the real NECI on the NECI input that RASSCF writes in every iteration (so the NECI keywords of `&RASSCF`, such as
`TOTAlwalkers`, `RDMLinspace` and `DEFInedet`, are used), and passes NECI's RDM energy back:

```bash
omq neci input.inp --workroot /tmp/omq --neci "srun --mpi=pmix -n 8 /path/to/dneci" --seed 42 --drop-hdf5-pops
```

- `--seed N`: fixed NECI seed (identical trajectories for runs that differ only after the loop).
- `--biased-rdms`: needed by single-replica builds (`neci`); prefer `dneci`.
- `--drop-hdf5-pops`: removes `hdf5-pops`, which RASSCF always writes and which NECI builds without HDF5 reject.
- Give `DEFInedet` in `&RASSCF`: the FCIDUMP has no orbital energies, so NECI otherwise starts from the first
  orbitals in file order.
- One root only.

## Solvers (`--solver`)

| solver | what it does |
|---|---|
| `pyscf-fci` | exact (PySCF FCI); default |
| `neci-guga` | exact in the CSF basis of the target spin (GUGA subspace solver on all configurations) |
| `qiskit-statevector` | exact eigenstate of the Jordan–Wigner Hamiltonian, RDMs measured with a Qiskit Estimator (validation) |
| `sqd-csf` | spin-adapted SQD: configurations of the samples → all CSFs of the target spin → GUGA subspace solver |
| `sqd-det` | determinant SQD. `--det-subspace product` (default, as in qiskit-addon-sqd): products of the distinct α and β strings (merged for Nα = Nβ), PySCF selected CI with a spin penalty. `--det-subspace sampled`: only the sampled determinants, diagonalised with the determinant mode of the GUGA subspace solver (RDMs and α/β occupations, no spin constraint) |
| `vqe` | VQE with an LUCJ or UCCSD Ansatz (ffsim), linear method or SciPy optimizers |
| `varqite` | variational imaginary-time evolution (McLachlan), same Ansätze |

Main options of `sqd-csf` (all options: `omq run --help`):

| option | meaning |
|---|---|
| `--sampler` | `exact` (FCI vector), `guga-exact` (exact configuration weights, CSF basis), `lucj`, `lucj-uhf`, `sqdrift`, `skqd` |
| `--shots`, `--seed` | samples per iteration, random seed |
| `--accumulate` | keep the configurations of all previous iterations (needed for convergence of the CASSCF loop) |
| `--natural-orbitals` | sample and solve in the natural orbitals of the previous solution; RDMs are transformed back (RASSCF does not rotate active orbitals among themselves during the iterations) |
| `--freeze-tol`, `--freeze-after` | freeze the subspace (and, with `--natural-orbitals`, the working orbitals; `--no-freeze-basis` to keep updating them) once the energy changed by less than the tolerance in that many calls |
| `--sector` | keep one symmetry sector found in the integrals (`reference`, `lowest` or a number), e.g. the totally symmetric irrep when the calculation runs without symmetry |
| `--prune`, `--prune-patience` | drop accumulated configurations with small weight |
| `--extra-spins` | also solve other spins on the same configurations (spin ladder) |
| `--skqd-reference`, `--skqd-krylov-dim`, `--skqd-dt`, `--skqd-evolution` | SKQD start state(s), number of Krylov states, time step (default π / spectral range), exact or Trotter evolution |
| `--noise-fidelity`, `--readout-p01`, `--readout-p10`, `--recovery` | simulated noise and its handling |

## Final RDMs

After convergence RASSCF transforms the active orbitals to natural orbitals and then reuses the RDMs of the last
solver call. In OpenMolcas master those RDMs are stored as they are, in the orbitals before that transformation, so
MC-PDFT and properties computed afterwards combine mismatched orbitals and densities (this also applies to
Stochastic-CASSCF with NECI). The OpenMolcas changes of [AI-4-Quantum/openmolcas-socket-solver](https://github.com/AI-4-Quantum/openmolcas-socket-solver) rotate the reused RDMs to the final orbitals, and
their keyword `KEEPactive` skips the final transformation. `SOCFinal` (socket only) requests a real solver call in
the final orbitals instead, which only gives the same result for solvers whose result does not depend on earlier
calls.

## Python use

```python
from omq.conventions import read_molcas_fcidump
from omq.solvers import make_solver

problem = read_molcas_fcidump("FCIDUMP")  # written by OpenMolcas ($Project.FciDmp) or via OMQ_DUMP_DIR
result = make_solver("pyscf-fci").solve(problem, nroots=1)
print(result.energies, result.dm1[0].shape, result.dm2[0].shape)
```

`SolverResult` holds the total energies and, per root, the spin-free RDMs in PySCF's convention;
`omq.conventions` converts to and from OpenMolcas's packed storage.

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `MOLCAS` | `omq run`, `omq neci` | OpenMolcas build directory (or `--molcas`) |
| `OMQ_NECI_GUGA` | `sqd-csf`, `neci-guga`, `sqd-det --det-subspace sampled` | path of `guga_subspace_solver` |
| `OMQ_TOKEN` | `omq serve`, RASSCF | shared secret of the socket connection |
| `OMQ_SESSION`, `OMQ_TIMEOUT` | RASSCF | session name, seconds to wait for the server |
| `OMQ_DUMP_DIR` | `omq serve`, `omq run` | write every received problem as an FCIDUMP (debugging) |

## Tests

```bash
OMQ_NECI_GUGA=/path/to/guga_subspace_solver python -m pytest tests
```

Tests that need `guga_subspace_solver` are skipped without it.

## How to cite

If you use `omq`, please cite the paper and the software release:

- H. Brunander, E. Ricci and W. Dobrautz, *Spin-adapted quantum-selected configuration interaction in complete active
  space self-consistent field calculations*, submitted (2026).
- W. Dobrautz, *omq: external (quantum) active-space solvers for OpenMolcas*, version 0.1.0,
  archived on Zenodo (the DOI is listed with the GitHub release).

`CITATION.cff` contains the same information in machine-readable form.

## License

Apache License, Version 2.0 (`LICENSE`). Copyright (c) 2026 Werner Dobrautz.
