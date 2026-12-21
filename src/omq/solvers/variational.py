"""Variational active-space solvers: VQE and variational imaginary-time evolution (VarQITE, McLachlan).

Both solvers optimise the parameters of an ffsim ansatz and return the energy and the spin-free RDMs of
the final state, so OpenMolcas can use them like any other external CI solver.

Ansatz: LUCJ (``ffsim.UCJOpSpinBalanced``) or UCCSD (``ffsim.UCCSDOpRestrictedReal``) acting on the
Hartree-Fock determinant of the active-space RHF, followed by the fixed rotation from the RHF orbitals
to the CASSCF active orbitals (OpenMolcas orders active orbitals by irrep, so the Hartree-Fock
determinant in its orbitals is not a good reference). Start parameters come from CCSD (MP2 if CCSD does
not converge), as for the LUCJ sampler. Closed-shell targets only (MS2 = 0).

Expectation values: exact on ffsim vectors in the (N_alpha, N_beta) sector by default. With
``estimator=...`` (any Qiskit ``BaseEstimatorV2``) the VQE energy and the final RDMs are measured on the
Jordan-Wigner circuit instead (LUCJ only); VarQITE always uses the exact vectors.

Between CASSCF macroiterations the solver keeps its last parameters and starts from whichever is lower
in energy: those parameters or the fresh CCSD start (orbital signs may change between iterations, which
can spoil a warm start).
"""

from __future__ import annotations

import time

import numpy as np

from omq.conventions import ActiveSpaceProblem
from omq.solvers.base import Solver, SolverResult, energy_from_rdms


def active_space_rhf(problem: ActiveSpaceProblem):
    """RHF of the active-space Hamiltonian (orthonormal active orbitals); returns the PySCF RHF object
    (omq.sqd._active_scf: second-order SCF if the default SCF does not converge)."""
    from omq.sqd import _active_scf

    return _active_scf(problem, conv_tol=1e-10)


def ccsd_amplitudes(mf):
    """(t1, t2, label): CCSD amplitudes, or (None, MP2 t2, "mp2") if CCSD fails or diverges."""
    from pyscf import cc, mp

    try:
        ccsd = cc.CCSD(mf).run()
    except (AttributeError, np.linalg.LinAlgError):
        # singular DIIS extrapolation; PySCF's own handler references numpy.linalg.linalg (gone in numpy >= 2.5)
        ccsd = cc.CCSD(mf)
        ccsd.diis = False
        ccsd.run()
    if ccsd.converged and np.all(np.isfinite(ccsd.t1)) and np.all(np.isfinite(ccsd.t2)):
        return ccsd.t1, ccsd.t2, "ccsd"
    return None, mp.MP2(mf).run().t2, "mp2"


def align_orbitals(c: np.ndarray, c_prev: np.ndarray, energies: np.ndarray, nocc: int,
                   degeneracy_tol: float = 1e-6) -> np.ndarray:
    """Fix the gauge of RHF orbitals ``c`` (columns) to resemble ``c_prev`` (the previous call's orbitals in
    the previous active basis; OpenMolcas' active orbitals change only slightly between macroiterations).

    The eigensolver returns each orbital with an arbitrary sign, and degenerate orbitals (e.g. pi pairs) in an
    arbitrary orientation; the ansatz parameters refer to that gauge, so the previous parameters only make a
    good start if the gauge is carried over. Within each group of degenerate orbitals (never mixing occupied
    and virtual ones) the orthogonal rotation closest to c_prev is applied (Procrustes; a sign for a single
    orbital). The result is still a set of RHF orbitals with the same energies.
    """
    c = c.copy()
    n = c.shape[1]
    start = 0
    while start < n:
        stop = start + 1
        while stop < n and stop != nocc and abs(energies[stop] - energies[start]) < degeneracy_tol:
            stop += 1
        g = slice(start, stop)
        u, _, vt = np.linalg.svd(c[:, g].T @ c_prev[:, g])
        c[:, g] = c[:, g] @ (u @ vt)
        start = stop
    return c


class Ansatz:
    """Parametrised state |psi(theta)> = R_MO U(theta) |HF> in the problem's active orbitals."""

    name = "abstract"

    def prepare(self, problem: ActiveSpaceProblem) -> np.ndarray:
        """Set up reference and orbitals for ``problem``; return the CCSD-based start parameters."""
        na, nb = problem.nelec_ab
        if na != nb:
            raise NotImplementedError(f"{self.name}: closed-shell targets only (MS2 = 0), got MS2 = {problem.ms2}")
        self.norb, self.nelec = problem.norb, (na, nb)
        mf = active_space_rhf(problem)
        prev = getattr(self, "mo_coeff", None)
        if prev is not None and prev.shape == mf.mo_coeff.shape:
            mf.mo_coeff = align_orbitals(mf.mo_coeff, prev, mf.mo_energy, na)
        self.mo_coeff = mf.mo_coeff
        t1, t2, self.init = ccsd_amplitudes(mf)
        return self._start_parameters(t1, t2)

    def operator(self, params: np.ndarray):
        raise NotImplementedError

    def state(self, params: np.ndarray) -> np.ndarray:
        import ffsim

        vec = ffsim.hartree_fock_state(self.norb, self.nelec)
        vec = ffsim.apply_unitary(vec, self.operator(params), self.norb, self.nelec, copy=False)
        # active-space RHF orbitals -> CASSCF active orbitals: a+_{MO i} = sum_p C_pi a+_p
        return ffsim.apply_orbital_rotation(vec, self.mo_coeff, self.norb, self.nelec, copy=False)

    def circuit(self, params: np.ndarray):
        raise NotImplementedError(f"{self.name}: no Qiskit circuit; use the exact (estimator=None) path")


class LUCJAnsatz(Ansatz):
    """Spin-balanced (L)UCJ; ``interaction_pairs=None`` = all pairs (UCJ), with a final orbital rotation."""

    name = "lucj"

    def __init__(self, n_reps: int = 2, interaction_pairs=None):
        self.n_reps = n_reps
        self.interaction_pairs = interaction_pairs

    def _start_parameters(self, t1, t2) -> np.ndarray:
        import ffsim

        op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, t1=t1, n_reps=self.n_reps,
                                                       interaction_pairs=self.interaction_pairs)
        if op.final_orbital_rotation is None:  # MP2 start: no t1, identity final rotation
            op = ffsim.UCJOpSpinBalanced(op.diag_coulomb_mats, op.orbital_rotations,
                                         final_orbital_rotation=np.eye(self.norb))
        return op.to_parameters(interaction_pairs=self.interaction_pairs)

    def operator(self, params):
        import ffsim

        return ffsim.UCJOpSpinBalanced.from_parameters(params, norb=self.norb, n_reps=self.n_reps,
                                                       interaction_pairs=self.interaction_pairs,
                                                       with_final_orbital_rotation=True)

    def circuit(self, params):
        import ffsim
        from qiskit import QuantumCircuit, QuantumRegister

        qubits = QuantumRegister(2 * self.norb)
        qc = QuantumCircuit(qubits)
        qc.append(ffsim.qiskit.PrepareHartreeFockJW(self.norb, self.nelec), qubits)
        qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(self.operator(params)), qubits)
        qc.append(ffsim.qiskit.OrbitalRotationJW(self.norb, self.mo_coeff), qubits)
        return qc


class UCCSDAnsatz(Ansatz):
    """Restricted real UCCSD, exp(T - T^+) with spin-adapted singles and doubles."""

    name = "uccsd"

    def _start_parameters(self, t1, t2) -> np.ndarray:
        import ffsim

        nocc = self.nelec[0]
        if t1 is None:
            t1 = np.zeros((nocc, self.norb - nocc))
        return ffsim.UCCSDOpRestrictedReal(t1=t1, t2=t2).to_parameters()

    def operator(self, params):
        import ffsim

        return ffsim.UCCSDOpRestrictedReal.from_parameters(params, norb=self.norb, nocc=self.nelec[0])


def make_ansatz(name: str, n_reps: int = 2) -> Ansatz:
    if name == "lucj":
        return LUCJAnsatz(n_reps=n_reps)
    if name == "uccsd":
        return UCCSDAnsatz()
    raise ValueError(f"unknown ansatz {name!r} (lucj, uccsd)")


class _VariationalSolver(Solver):
    """Shared parts: ansatz set-up, warm start, exact/Estimator expectation values, RDMs."""

    def __init__(self, ansatz: str | Ansatz = "lucj", n_reps: int = 2, estimator=None, warm_start: bool = True):
        self.ansatz = make_ansatz(ansatz, n_reps) if isinstance(ansatz, str) else ansatz
        self.estimator = estimator
        self.warm_start = warm_start
        self.last_params: np.ndarray | None = None

    def _setup(self, problem: ActiveSpaceProblem, nroots: int):
        import ffsim

        if nroots != 1:
            raise NotImplementedError(f"{self.name}: one root only (state averaging is not implemented)")
        x_ccsd = self.ansatz.prepare(problem)
        self._ham = ffsim.linear_operator(ffsim.MolecularHamiltonian(problem.h1, problem.eri, problem.ecore),
                                          problem.norb, problem.nelec_ab)
        x0, start = x_ccsd, self.ansatz.init
        e0 = self._energy_exact(x0)
        if self.warm_start and self.last_params is not None and len(self.last_params) == len(x_ccsd):
            e_warm = self._energy_exact(self.last_params)
            if e_warm < e0:
                x0, start, e0 = self.last_params.copy(), "previous parameters", e_warm
        return x0, start, e0

    def _energy_exact(self, params) -> float:
        vec = self.ansatz.state(params)
        return float(np.real(np.vdot(vec, self._ham @ vec)))

    def _energy_estimator(self, params, h_qubit) -> float:
        return float(self.estimator.run([(self.ansatz.circuit(params), h_qubit)]).result()[0].data.evs)

    def _result(self, problem: ActiveSpaceProblem, params, metadata: dict) -> SolverResult:
        import ffsim

        vec = self.ansatz.state(params)
        n, nelec = problem.norb, problem.nelec_ab
        if self.estimator is None:
            dm1, dm2 = ffsim.rdms(vec, n, nelec, rank=2, spin_summed=True)
            dm1, dm2 = np.real(dm1), np.real(dm2)
        else:
            from omq.solvers.qiskit_statevector import QiskitStatevectorSolver

            meas = QiskitStatevectorSolver(estimator=self.estimator)
            d1, d2 = meas._measure_rdms(None, n, circuit=self.ansatz.circuit(params))
            dm1 = d1["a"] + d1["b"]
            dm2 = d2["aa"] + d2["bb"] + d2["ab"] + d2["ab"].transpose(2, 3, 0, 1)
        e_vec = float(np.real(np.vdot(vec, self._ham @ vec)))
        s2 = float(ffsim.spin_square(vec, n, nelec))
        self.last_params = np.asarray(params).copy()
        metadata.update(solver=self.name, ansatz=self.ansatz.name, n_params=int(len(params)),
                        e_state=e_vec, spin_square=s2, estimator=None if self.estimator is None
                        else type(self.estimator).__name__)
        return SolverResult(np.array([energy_from_rdms(problem, dm1, dm2)]), [dm1], [dm2], metadata=metadata)


class VQESolver(_VariationalSolver):
    """Minimise <psi(theta)|H|psi(theta)>.

    ``method="linear-method"`` (default, exact vectors only): ffsim's linear method, a second-order
    optimiser for wave-function parameters. Any SciPy ``minimize`` method otherwise (central-difference
    gradients); with an Estimator the SciPy path is used (L-BFGS-B unless another SciPy method is given).
    """

    name = "vqe"

    def __init__(self, ansatz: str | Ansatz = "lucj", n_reps: int = 2, estimator=None, warm_start: bool = True,
                 method: str = "linear-method", maxiter: int = 2000, gtol: float = 1e-7):
        super().__init__(ansatz, n_reps, estimator, warm_start)
        self.method, self.maxiter, self.gtol = method, maxiter, gtol

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        from scipy.optimize import minimize

        t0 = time.perf_counter()
        x0, start, e_start = self._setup(problem, nroots)
        method = self.method
        if self.estimator is None and method == "linear-method":
            import ffsim

            opt = ffsim.optimize.minimize_linear_method(self.ansatz.state, self._ham, x0, maxiter=self.maxiter,
                                                        gtol=self.gtol)
            return self._result(problem, opt.x, dict(
                start=start, e_start=e_start, e_optimizer=float(opt.fun), converged=bool(opt.success),
                message=str(opt.message), nfev=int(opt.nfev), nit=int(opt.nit), method=method,
                solver_seconds=time.perf_counter() - t0))
        if method == "linear-method":
            method = "L-BFGS-B"
        if self.estimator is None:
            fun = self._energy_exact
        else:
            import ffsim

            h_q = ffsim.qiskit.jordan_wigner(
                ffsim.fermion_operator(ffsim.MolecularHamiltonian(problem.h1, problem.eri, problem.ecore)),
                norb=problem.norb)
            fun = lambda x: self._energy_estimator(x, h_q)  # noqa: E731
        opt = minimize(fun, x0, method=method, jac="3-point", options=dict(maxiter=self.maxiter, gtol=self.gtol))
        return self._result(problem, opt.x, dict(
            start=start, e_start=e_start, e_optimizer=float(opt.fun), converged=bool(opt.success),
            message=str(opt.message), nfev=int(opt.nfev), nit=int(opt.nit), method=method,
            solver_seconds=time.perf_counter() - t0))


class VarQITESolver(_VariationalSolver):
    """Variational imaginary-time evolution (McLachlan) of the ansatz parameters, exact vectors.

    Per step:  A theta_dot = C  with
      A_ij = Re<d_i psi|d_j psi> - Re(<d_i psi|psi><psi|d_j psi>),   C_i = -Re<d_i psi|(H - E)|psi>,
    the derivatives |d_i psi> by central differences, solved by least squares (cutoff ``rcond`` relative to
    the largest singular value of A; redundant ansatz parameters make A singular). Explicit Euler steps:
    the step size is halved (same direction) while the energy rises, and grows by ``grow`` after each
    accepted step, up to ``dt_max``. Converged when the predicted energy change per unit imaginary time,
    dE/dtau = -2 C . theta_dot, is below ``rate_tol``; otherwise stops at ``max_time`` or ``max_steps``.
    C is written with the full H, which is also the form needed for a non-Hermitian H later.
    """

    name = "varqite"

    def __init__(self, ansatz: str | Ansatz = "lucj", n_reps: int = 2, warm_start: bool = True, dt: float = 0.1,
                 dt_max: float = 1.0, grow: float = 1.25, max_time: float = 200.0, max_steps: int = 2000,
                 rate_tol: float = 1e-8, rcond: float = 1e-6, fd_step: float = 1e-5):
        super().__init__(ansatz, n_reps, None, warm_start)
        self.dt, self.dt_max, self.grow, self.max_time, self.max_steps = dt, dt_max, grow, max_time, max_steps
        self.rate_tol, self.rcond, self.fd_step = rate_tol, rcond, fd_step

    def _step_direction(self, x):
        psi = self.ansatz.state(x)
        h_psi = self._ham @ psi
        e = float(np.real(np.vdot(psi, h_psi)))
        eye = np.eye(len(x))
        d = np.array([(self.ansatz.state(x + self.fd_step * u) - self.ansatz.state(x - self.fd_step * u))
                      / (2 * self.fd_step) for u in eye])
        dpsi = d.conj() @ psi
        a = (d.conj() @ d.T).real - np.outer(dpsi, dpsi.conj()).real
        c = -(d.conj() @ (h_psi - e * psi)).real
        v = np.linalg.lstsq(a, c, rcond=self.rcond)[0]
        return v, e, float(-2 * c @ v)

    def solve(self, problem: ActiveSpaceProblem, nroots: int = 1) -> SolverResult:
        t0 = time.perf_counter()
        x, start, e_start = self._setup(problem, nroots)
        dt, tau, steps, halvings, converged, rate = self.dt, 0.0, 0, 0, False, None
        while tau < self.max_time and steps < self.max_steps:
            v, e, rate = self._step_direction(x)
            if abs(rate) < self.rate_tol:
                converged = True
                break
            while True:  # step-size control along the same direction
                x_new = x + dt * v
                e_new = self._energy_exact(x_new)
                if e_new <= e + 1e-12 or dt < 1e-6:
                    break
                dt *= 0.5
                halvings += 1
            x, tau, steps = x_new, tau + dt, steps + 1
            dt = min(dt * self.grow, self.dt_max)
        return self._result(problem, x, dict(
            start=start, e_start=e_start, imaginary_time=tau, steps=steps, final_dt=dt, halvings=halvings,
            final_rate=rate, converged=converged, solver_seconds=time.perf_counter() - t0))
