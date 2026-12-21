"""omq command line.

omq run INPUT.inp --solver qiskit-statevector --workroot /tmp/omq [--nroots N]
    run pymolcas and answer its external-solver requests through the NECI file handshake
omq serve --listen unix:/path/omq.sock --solver sqd-csf [...]
    long-running solver server for OpenMolcas' socket transport (protocol omq-socket/1)
omq neci INPUT.inp --neci "srun ... dneci" --workroot /tmp/omq [--seed N] [--biased-rdms] [--drop-hdf5-pops]
         [--reuse-pops] [--calc LINE]
    Stochastic-CASSCF: run pymolcas and answer its external-NECI requests with the real NECI on RASSCF's own input
"""

from __future__ import annotations

import argparse
import os

from omq.solvers import make_solver

SOLVERS = ["pyscf-fci", "qiskit-statevector", "neci-guga", "sqd-csf", "sqd-det", "vqe", "varqite"]


def add_solver_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--solver", default="pyscf-fci", choices=SOLVERS)
    p.add_argument("--fci-warm-start", action="store_true",
                   help="pyscf-fci: start each Davidson from the previous call's CI vector (large spaces)")
    sqd = p.add_argument_group("sqd-csf / sqd-det options")
    sqd.add_argument("--sampler", default="exact",
                     choices=["exact", "guga-exact", "lucj", "lucj-uhf", "sqdrift", "skqd", "external"])
    sqd.add_argument("--external-command", default=None,
                     help="external sampler: command called as COMMAND IN.npz OUT.npz in every call (omq.sqd.ExternalSampler)")
    sqd.add_argument("--external-dir", default=None,
                     help="external sampler: directory for the per-call problem and sample files (default: the cwd)")
    sqd.add_argument("--lucj-reps", type=int, default=1, help="lucj / lucj-uhf sampler: number of LUCJ layers")
    sqd.add_argument("--lucj-uhf-guess", default=None,
                     help="lucj-uhf: extra UHF start as 2n 0/1 mode occupations (alpha block, beta block), e.g. the "
                          "broken-symmetry determinant of localised active orbitals")
    sqd.add_argument("--sqdrift-reference", default=None,
                     help="SqDRIFT reference as 2n 0/1 mode occupations (alpha block, beta block); several "
                          "references separated by commas (shots split evenly); bs-localized (broken-symmetry "
                          "determinant of a dimer in localised orbitals, rebuilt each iteration); default active RHF")
    sqd.add_argument("--sector", default=None,
                     help="sqd-csf: keep one sector of the Z2 symmetries found in the integrals of each iteration: "
                          "reference (that of the aufbau determinant; closed shell: 0), lowest, or an integer")
    sqd.add_argument("--prune", type=float, default=None,
                     help="sqd-csf with --accumulate: drop old configurations with weight below this")
    sqd.add_argument("--freeze-tol", type=float, default=None,
                     help="sqd-csf / sqd-det: freeze the subspace (no new samples, no pruning) once the energy changed by less "
                          "than this (Eh) in --freeze-after consecutive calls")
    sqd.add_argument("--freeze-after", type=int, default=3)
    sqd.add_argument("--natural-orbitals", action="store_true",
                     help="sqd-csf: sample and solve in the natural orbitals of the previous solution (OpenMolcas "
                          "makes natural orbitals only after convergence)")
    sqd.add_argument("--no-freeze-basis", action="store_true",
                     help="sqd-csf with --natural-orbitals and --freeze-tol: keep updating the natural-orbital working "
                          "basis after the subspace is frozen (default: freeze it with the subspace)")
    sqd.add_argument("--prune-patience", type=int, default=1,
                     help="drop a configuration only after this many consecutive solutions below --prune")
    sqd.add_argument("--final-shots", type=int, default=None,
                     help="shots for the call after convergence (socket transport only)")
    sqd.add_argument("--sqdrift-groups", type=int, default=10, help="SqDRIFT: drawn terms (groups) per circuit")
    sqd.add_argument("--sqdrift-randomizations", type=int, default=20, help="SqDRIFT: circuits per Krylov power")
    sqd.add_argument("--sqdrift-time", type=float, default=1.0)
    sqd.add_argument("--sqdrift-k", type=int, default=1,
                     help="SqDRIFT: Krylov powers k = 1..K, each circuit evolves for k * --sqdrift-time")
    sqd.add_argument("--sqdrift-no-filter", action="store_true",
                     help="SqDRIFT: plain qDRIFT draws (as in the noiseless simulations of arXiv:2508.02578); default: "
                          "draws that cannot move an electron are redrawn")
    sqd.add_argument("--sqdrift-keep-diagonal", action="store_true",
                     help="SqDRIFT: draw the diagonal (number-operator) terms as well, so that the circuits average to "
                          "exp(-iHt) (default: diagonal terms removed, as qiskit-fermions recommends)")
    sqd.add_argument("--sqdrift-expm", default="expm_multiply", choices=["expm_multiply", "lanczos"],
                     help="SqDRIFT (ffsim): exponential of each drawn group; lanczos is exact after 1-4 products and "
                          "much faster for large active spaces")
    sqd.add_argument("--skqd-krylov-dim", type=int, default=10, help="SKQD: number of Krylov states per reference")
    sqd.add_argument("--skqd-dt", type=float, default=None,
                     help="SKQD time step (default pi / spectral range of the active-space Hamiltonian)")
    sqd.add_argument("--skqd-dt-scale", type=float, default=1.0, help="SKQD: multiple of the default time step")
    sqd.add_argument("--skqd-evolution", default="trotter", choices=["trotter", "exact"])
    sqd.add_argument("--skqd-trotter-steps", type=int, default=1, help="SKQD: Trotter steps per time step")
    sqd.add_argument("--skqd-trotter-order", type=int, default=1,
                     help="SKQD: ffsim Trotter order: 0 first order, 1 second-order symmetric (default), 2 fourth-order Suzuki")
    sqd.add_argument("--skqd-reference", default="rhf",
                     help="SKQD reference: rhf (active-space RHF Slater determinant), uhf (lowest active-space UHF, "
                          "broken symmetry if lower), bs-localized (broken-symmetry determinant of a dimer in localised "
                          "orbitals, rebuilt each iteration), occupation, or 2n 0/1 mode "
                          "occupations (alpha block, beta block); several separated by commas")
    sqd.add_argument("--shots", type=int, default=1000)
    sqd.add_argument("--seed", type=int, default=0)
    sqd.add_argument("--accumulate", action="store_true", help="keep the union of sampled configurations")
    sqd.add_argument("--configuration-set", default="sampled", choices=["sampled", "product"],
                     help="sqd-csf: sampled configurations or those of the alpha x beta string product")
    sqd.add_argument("--extra-spins", default="", help="sqd-csf: comma-separated 2S values also solved each iteration")
    sqd.add_argument("--pool-file", default=None, help="sqd-csf: write the current configuration pool (.npz)")
    sqd.add_argument("--noise-fidelity", type=float, default=None,
                     help="simulated noise: probability that a shot is noise-free before readout (global depolarizing)")
    sqd.add_argument("--readout-p01", type=float, default=0.0, help="simulated readout error 0->1 per bit")
    sqd.add_argument("--readout-p10", type=float, default=0.0, help="simulated readout error 1->0 per bit")
    sqd.add_argument("--recovery", default="postselect", choices=["postselect", "score"])
    sqd.add_argument("--det-subspace", default="product", choices=["product", "sampled"],
                     help="sqd-det: product of the sampled alpha and beta strings (qiskit-addon-sqd, PySCF selected CI) "
                          "or only the sampled determinants (NECI-based subspace solver)")
    var = p.add_argument_group("vqe / varqite options")
    var.add_argument("--ansatz", default="lucj", choices=["lucj", "uccsd"])
    var.add_argument("--n-reps", type=int, default=2, help="LUCJ layers")
    var.add_argument("--no-warm-start", action="store_true", help="always start from CCSD, not from the last parameters")
    var.add_argument("--vqe-method", default="linear-method",
                     help="linear-method (ffsim, exact vectors) or any scipy.optimize.minimize method")
    var.add_argument("--vqe-maxiter", type=int, default=2000)
    var.add_argument("--estimator", default="exact", choices=["exact", "statevector"],
                     help="vqe: energies and RDMs exactly from ffsim vectors, or measured with Qiskit's StatevectorEstimator")
    var.add_argument("--varqite-dt", type=float, default=0.1)
    var.add_argument("--varqite-max-time", type=float, default=200.0)
    var.add_argument("--varqite-rate-tol", type=float, default=1e-8, help="converged when |dE/dtau| is below this")


def solver_factory(args):
    """A function returning a fresh solver configured from the command line options."""

    def make():
        kwargs = {}
        if args.solver in ("sqd-csf", "sqd-det"):
            kwargs = dict(sampler=args.sampler, shots=args.shots, seed=args.seed, accumulate=args.accumulate,
                          recovery=args.recovery)
            if args.noise_fidelity is not None or args.readout_p01 or args.readout_p10:
                from omq.sqd import ReadoutDepolarizingNoise

                fid = 1.0 if args.noise_fidelity is None else args.noise_fidelity
                kwargs["noise"] = ReadoutDepolarizingNoise(fidelity=fid, p01=args.readout_p01, p10=args.readout_p10)
            if args.solver == "sqd-csf":
                kwargs.update(configuration_set=args.configuration_set, pool_file=args.pool_file, prune=args.prune,
                              prune_patience=args.prune_patience, final_shots=args.final_shots,
                              extra_spins=tuple(int(x) for x in args.extra_spins.split(",") if x.strip()),
                              freeze_tol=args.freeze_tol, freeze_after=args.freeze_after,
                              natural_orbitals=args.natural_orbitals,
                              freeze_basis=not args.no_freeze_basis,
                              sector=None if args.sector is None else
                              (args.sector if args.sector in ("reference", "lowest") else int(args.sector)))
            if args.solver == "sqd-det":
                kwargs.update(subspace=args.det_subspace, freeze_tol=args.freeze_tol, freeze_after=args.freeze_after)
            if args.sampler == "sqdrift":
                kwargs["sampler_kwargs"] = dict(num_groups=args.sqdrift_groups,
                                                num_randomizations=args.sqdrift_randomizations,
                                                time=args.sqdrift_time, seed=args.seed, krylov_powers=args.sqdrift_k,
                                                filter_trivial=not args.sqdrift_no_filter,
                                                expm=args.sqdrift_expm, keep_diagonal=args.sqdrift_keep_diagonal,
                                                reference=None if args.sqdrift_reference is None
                                                else "bs-localized" if args.sqdrift_reference == "bs-localized"
                                                else [[c == "1" for c in r.strip()]
                                                      for r in args.sqdrift_reference.split(",")])
            if args.sampler in ("lucj", "lucj-uhf"):
                kwargs["sampler_kwargs"] = dict(n_reps=args.lucj_reps)
                if args.sampler == "lucj-uhf" and args.lucj_uhf_guess is not None:
                    kwargs["sampler_kwargs"]["uhf_guess"] = [c == "1" for c in args.lucj_uhf_guess.strip()]
            if args.sampler == "external":
                if not args.external_command:
                    raise SystemExit("--sampler external needs --external-command")
                kwargs["sampler_kwargs"] = dict(command=args.external_command, workdir=args.external_dir)
            if args.sampler == "skqd":
                refs = [r.strip() for r in args.skqd_reference.split(",")]
                refs = [r if r in ("rhf", "uhf", "occupation", "bs-localized") else [c == "1" for c in r] for r in refs]
                kwargs["sampler_kwargs"] = dict(krylov_dim=args.skqd_krylov_dim, dt=args.skqd_dt, dt_scale=args.skqd_dt_scale,
                                                evolution=args.skqd_evolution, trotter_steps=args.skqd_trotter_steps,
                                                trotter_order=args.skqd_trotter_order,
                                                reference=refs if len(refs) > 1 else refs[0])
        if args.solver == "pyscf-fci" and args.fci_warm_start:
            kwargs = dict(warm_start=True)
        if args.solver in ("vqe", "varqite"):
            kwargs = dict(ansatz=args.ansatz, n_reps=args.n_reps, warm_start=not args.no_warm_start)
            if args.solver == "vqe":
                kwargs.update(method=args.vqe_method, maxiter=args.vqe_maxiter)
                if args.estimator == "statevector":
                    from qiskit.primitives import StatevectorEstimator

                    kwargs["estimator"] = StatevectorEstimator()
            else:
                kwargs.update(dt=args.varqite_dt, max_time=args.varqite_max_time, rate_tol=args.varqite_rate_tol)
        return make_solver(args.solver, **kwargs)

    return make


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="omq")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run pymolcas and serve its external-solver requests (file transport)")
    run.add_argument("inp")
    run.add_argument("--workroot", required=True)
    run.add_argument("--nroots", type=int, default=1)
    run.add_argument("--molcas", default=None, help="OpenMolcas build dir (default: $MOLCAS)")
    add_solver_options(run)

    serve = sub.add_parser("serve", help="long-running solver server for the socket transport")
    serve.add_argument("--listen", required=True, help="unix:/path/omq.sock or tcp:host:port")
    serve.add_argument("--heartbeat", type=float, default=5.0, help="seconds between PROGRESS messages while solving")
    serve.add_argument("--token", default=os.environ.get("OMQ_TOKEN"), help="shared secret (default: $OMQ_TOKEN)")
    add_solver_options(serve)

    neci = sub.add_parser("neci", help="Stochastic-CASSCF: run the real NECI on RASSCF's NECI input (file transport)")
    neci.add_argument("inp")
    neci.add_argument("--workroot", required=True)
    neci.add_argument("--neci", required=True, help='NECI command, e.g. "/path/dneci" or "srun --mpi=pmix -n 8 /path/dneci"')
    neci.add_argument("--seed", type=int, default=None, help="fixed NECI seed (identical trajectories across variants)")
    neci.add_argument("--biased-rdms", action="store_true", help="add biased-rdms (needed by single-replica neci)")
    neci.add_argument("--drop-hdf5-pops", action="store_true", help="remove hdf5-pops (NECI built without HDF5)")
    neci.add_argument("--reuse-pops", action="store_true",
                      help="start from the previous call's walkers when OpenMolcas would for its embedded NECI "
                           "(iteration >= 5, max rotation < 1e-2)")
    neci.add_argument("--calc", action="append", default=[], metavar="LINE",
                      help='extra line for NECI\'s calc block, repeatable, e.g. "load-balance-interval 100"')
    neci.add_argument("--molcas", default=None, help="OpenMolcas build dir (default: $MOLCAS)")

    args = ap.parse_args(argv)
    if args.cmd == "neci":
        from omq.transport.neci_fciqmc import NECIDriver

        driver = NECIDriver(args.inp, args.neci, args.workroot, seed=args.seed, biased_rdms=args.biased_rdms,
                            drop_hdf5_pops=args.drop_hdf5_pops, reuse_pops=args.reuse_pops,
                            calc_lines=args.calc, molcas=args.molcas)
        rc = driver.run()
        print(f"[omq] OpenMolcas exited with {rc}; {len(driver.calls)} NECI calls")
        return rc
    factory = solver_factory(args)
    if args.cmd == "serve":
        from omq.transport.socket import SolverServer

        SolverServer(factory, args.listen, token=args.token, heartbeat=args.heartbeat).serve_forever()
        return 0

    from omq.transport.files import MolcasFileDriver

    driver = MolcasFileDriver(args.inp, factory(), args.workroot, nroots=args.nroots, molcas=args.molcas)
    rc = driver.run()
    print(f"[omq] OpenMolcas exited with {rc}; {len(driver.calls)} solver calls")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
