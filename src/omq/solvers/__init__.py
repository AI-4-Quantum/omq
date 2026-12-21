from omq.solvers.base import Solver, SolverResult, energy_from_rdms


def make_solver(name: str, **kwargs) -> Solver:
    if name == "pyscf-fci":
        from omq.solvers.pyscf_fci import PySCFFCISolver

        return PySCFFCISolver(**kwargs)
    if name == "qiskit-statevector":
        from omq.solvers.qiskit_statevector import QiskitStatevectorSolver

        return QiskitStatevectorSolver(**kwargs)
    if name in ("vqe", "varqite"):
        from omq.solvers.variational import VarQITESolver, VQESolver

        return (VQESolver if name == "vqe" else VarQITESolver)(**kwargs)
    if name == "neci-guga":
        from omq.solvers.neci_guga import NECIGUGASubspaceSolver

        return NECIGUGASubspaceSolver(**kwargs)
    if name in ("sqd-csf", "sqd-det"):
        from omq.sqd import (ExactStateSampler, ExternalSampler, GUGAExactSampler, LUCJSampler, LUCJUHFSampler,
                             SKQDSampler, SQDCSFSolver, SQDDetSolver, SqDRIFTSampler)

        sampler = kwargs.pop("sampler", "exact")
        sampler_kwargs = kwargs.pop("sampler_kwargs", {})
        if isinstance(sampler, str):
            sampler = {"exact": ExactStateSampler, "guga-exact": GUGAExactSampler, "lucj": LUCJSampler,
                       "lucj-uhf": LUCJUHFSampler, "sqdrift": SqDRIFTSampler,
                       "skqd": SKQDSampler, "external": ExternalSampler}[sampler](**sampler_kwargs)
        return (SQDCSFSolver if name == "sqd-csf" else SQDDetSolver)(sampler, **kwargs)
    raise ValueError(f"unknown solver {name!r}")


__all__ = ["Solver", "SolverResult", "energy_from_rdms", "make_solver"]
