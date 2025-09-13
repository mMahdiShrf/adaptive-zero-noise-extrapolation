# show_figs.py
from qiskit import QuantumCircuit ,transpile
from qiskit_ibm_runtime import SamplerV2 as Sampler_Bck
from qiskit_aer.primitives import SamplerV2 as Sampler_plain 
from qiskit.visualization import plot_histogram
from qiskit_ibm_runtime.fake_provider import FakeMumbaiV2
import matplotlib.pyplot as plt
from typing import Dict
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import Estimator 
from typing import Dict
import math
import numpy as np
from qiskit.circuit import QuantumCircuit, CircuitInstruction
import random
from typing import Iterable, Tuple, Optional



_NONUNITARY = {"measure","reset","barrier","delay","initialize","kraus"}

_TWOQ_NAMES = {
    "cx","cz","ecr","swap","iswap","rxx","ryy","rzz","cp","crx","cry","crz","xx","yy","zz"
}

# Build a Bell circuit
def build_circuit(n) :
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(0,n-1):
        qc.cx(i,i+1)
    qc.measure(range(0,n,1), range(0,n,1))
    return qc

def run_circuit_plain(qc):
    sampler = Sampler_plain()
    counts = sampler.run([qc], shots=2048).result()[0].join_data().get_counts()
    return counts
    # fig_hist = plot_histogram(counts, title="GHZ state counts")
    # fig_circ = qc.draw(output="mpl")
    # return fig_hist,fig_circ,counts


def run_circuit_with_backend(qc, backend):
    # Determine system size: number of qubits in the quantum circuit
    n_qubits = len(qc.qubits)

    # Dynamically adjust the number of shots based on the number of qubits
    base_shots = 2048
    shot_scaling_factor = 2  # Increase by a factor of 2 for each 5 qubits

    # Scale shots based on qubit count
    shots = base_shots * (shot_scaling_factor ** (n_qubits // 5))  # Increase shots exponentially by system size

    # Run the circuit with the dynamically adjusted shot count
    sampler = Sampler_Bck(backend)
    my_tqc = transpile(qc, backend=backend, optimization_level=0)
    counts = sampler.run([my_tqc], shots=shots).result()[0].join_data().get_counts()
    return counts
    # fig_hist = plot_histogram(counts, title="GHZ state counts")
    # fig_circ = qc.draw(output="mpl")
    # return fig_hist,fig_circ,counts



def expectation(counts: Dict[str, int], n: int) -> float:
    total = sum(counts.values())
    num = 0
    for k, c in counts.items():
        s = k.replace(" ", "")
        if len(s) < n:
            s = s.zfill(n)
        elif len(s) > n:
            s = s[-n:]

        pop = int(s or "0", 2).bit_count()   # number of '1's
        eig = 1 if (pop % 2 == 0) else -1
        num += eig * c

    return num / total



# assume _NONUNITARY is a set/list of op names like {"measure", "reset", "barrier", "delay", ...}

def _split_unitary_tail(circ: QuantumCircuit) :
    """
    Split the circuit's instruction list into a maximal unitary prefix and the remaining tail.
    Returns (unitary_prefix, tail), both as lists of CircuitInstruction.
    """
    data = circ.data  # list[CircuitInstruction]
    cut = next((i for i, inst in enumerate(data) if inst.operation.name in _NONUNITARY), len(data))
    return data[:cut], data[cut:]

def fold_random(circ: QuantumCircuit, s: float, seed: int | None = None) -> QuantumCircuit:
    """
    Global folding for the integer part; *random local folding* for the fractional remainder.
    Uses probabilistic rounding so that E[s_eff] = s exactly, matching standard “random local
    folding” in the ZNE unitary-folding literature.
    """
    if s < 1:
        raise ValueError("scale s must be >= 1")
    if abs(s - 1.0) < 1e-12:
        F = circ.copy()
        F.metadata = dict(getattr(circ, "metadata", {}) or {})
        F.metadata["s_eff"] = 1.0
        return F

    rng = random.Random(seed)

    # --- split and build U (same as your version) ---
    U_ops, tail = _split_unitary_tail(circ=circ)  # lists of CircuitInstruction
    L = len(U_ops)

    U = QuantumCircuit(*circ.qregs, *circ.cregs)
    U.global_phase = circ.global_phase
    for inst in U_ops:
        U.append(inst.operation, inst.qubits, inst.clbits)

    F = QuantumCircuit(*circ.qregs, *circ.cregs, name=f"{circ.name}_fold{s}")
    F.global_phase = circ.global_phase

    # --- integer (global) part ---
    k   = int((s - 1) // 2)
    rem = s - (1 + 2 * k)  # in [0, 2)

    # --- fractional (random local) part with probabilistic rounding ---
    fold_counts = [0] * L
    if rem > 1e-12 and L > 0:
        target_pairs = rem * L / 2.0              # real value
        m0 = int(math.floor(target_pairs + 1e-12))# floor
        p  = max(0.0, min(1.0, target_pairs - m0))# fractional part in [0,1)
        m  = m0 + (1 if rng.random() < p else 0)  # randomize m so E[m]=target_pairs
        m  = min(m, L)                             # guard
        if m > 0:
            idxs = rng.sample(range(L), k=m)       # distinct chosen gates
            for idx in idxs:
                fold_counts[idx] += 1

    # --- lay down U with inline local folds ---
    for i, inst in enumerate(U_ops):
        F.append(inst.operation, inst.qubits, inst.clbits)
        for _ in range(fold_counts[i]):
            F.barrier()
            F.append(inst.operation.inverse(), inst.qubits, inst.clbits)
            F.barrier()
            F.append(inst.operation, inst.qubits, inst.clbits)
    F.barrier()

    # --- exact global folds ---
    for _ in range(k):
        F.compose(U.inverse(), inplace=True); F.barrier()
        F.compose(U,           inplace=True); F.barrier()

    # --- tail untouched ---
    for inst in tail:
        F.append(inst.operation, inst.qubits, inst.clbits)

    # realized scale for this *particular draw* (random m)
    s_eff = (1.0 + 2.0 * k + (2.0 * sum(fold_counts) / max(L, 1))) if L > 0 else (1.0 + 2.0 * k)
    F.metadata = dict(getattr(circ, "metadata", {}) or {})
    F.metadata["s_eff"] = float(s_eff)
    return F


def fold_global(circ: QuantumCircuit, s: float) -> QuantumCircuit:
    """
    Global folding for the integer part (s = 1 + 2k) and
    deterministic local folding for the fractional remainder.
    No randomness. Ensures s_eff <= s (monotone w.r.t. s).
    """
    if s < 1:
        raise ValueError("scale s must be >= 1")
    if abs(s - 1.0) < 1e-12:
        F = circ.copy()
        F.metadata = dict(getattr(circ, "metadata", {}) or {})
        F.metadata["s_eff"] = 1.0
        return F

    # split into unitary prefix and tail (as CircuitInstruction lists)
    U_ops, tail = _split_unitary_tail(circ=circ)
    L = len(U_ops)

    # build U (for global folds)
    U = QuantumCircuit(*circ.qregs, *circ.cregs)
    U.global_phase = circ.global_phase
    for inst in U_ops:
        U.append(inst.operation, inst.qubits, inst.clbits)

    F = QuantumCircuit(*circ.qregs, *circ.cregs, name=f"{circ.name}_fold{s}")
    F.global_phase = circ.global_phase

    # integer part: global folds
    k = int((s - 1) // 2)
    rem = s - (1 + 2 * k)  # in [0,2)

    # fractional remainder: deterministic local folds
    m = 0
    fold_counts = [0] * L
    if rem > 1e-12 and L > 0:
        target_pairs = rem * L / 2.0
        m = int(math.floor(target_pairs + 1e-12))
        if m > 0:
            # Evenly spread m indices across [0, L-1]
            # idx_t = round((t+1)*L/(m+1)) - 1  for t=0..m-1
            idxs = [max(0, min(L - 1, int(round((t + 1) * L / (m + 1)) - 1))) for t in range(m)]
            for idx in idxs:
                fold_counts[idx] += 1

    # Base U with inline local folds (use CircuitInstruction directly)
    for i, inst in enumerate(U_ops):
        F.append(inst.operation, inst.qubits, inst.clbits)
        for _ in range(fold_counts[i]):
            F.barrier()
            F.append(inst.operation.inverse(), inst.qubits, inst.clbits)
            F.barrier()
            F.append(inst.operation, inst.qubits, inst.clbits)
    F.barrier()

    # exact global folds for k
    for _ in range(k):
        F.compose(U.inverse(), inplace=True); F.barrier()
        F.compose(U,           inplace=True); F.barrier()

    # tail (as-is)
    for inst in tail:
        F.append(inst.operation, inst.qubits, inst.clbits)

    # realized scale
    s_eff = (1.0 + 2.0 * k + (2.0 * sum(fold_counts) / max(L, 1))) if L > 0 else (1.0 + 2.0 * k)
    F.metadata = dict(getattr(circ, "metadata", {}) or {})
    F.metadata["s_eff"] = float(s_eff)
    return F

# --- main routine: stable ZNE aligned with folding (uses s_eff) ------------


import numpy as np

def zne_poly_extrapolate(qc, n_qubits, s_values, folder, backend, degree=1, seeds=1, seed_base=0):
    # Collect (s_eff, E, shots)
    s_eff_list, E_list, shots_list = [], [], []
    for s in s_values:
        for r in range(seeds):
            fqc = folder(qc, s) if seeds == 1 else folder(qc, s, seed=seed_base + r)
            counts = run_circuit_with_backend(fqc, backend=backend)
            shots = max(1, int(sum(counts.values())))
            E = expectation(counts, n_qubits)
            s_eff = float(getattr(fqc, "metadata", {}).get("s_eff", s))
            s_eff_list.append(s_eff); E_list.append(E); shots_list.append(shots)

    # Group identical s_eff (within rounding) and shot-weight the mean
    by = {}
    for s_eff, E, shots in zip(s_eff_list, E_list, shots_list):
        key = round(s_eff, 12)
        by.setdefault(key, {"s": s_eff, "E": [], "shots": []})
        by[key]["E"].append(E); by[key]["shots"].append(shots)

    items   = sorted(by.items())
    s_u     = np.array([v["s"] for _, v in items], float)
    y_u     = np.array([np.average(v["E"], weights=v["shots"]) for _, v in items], float)
    shots_u = np.array([sum(v["shots"]) for _, v in items], float)

    # Shot-noise weights for parity-type estimators: Var ~ (1 - y^2)/shots
    var     = np.maximum(1e-12, (1.0 - np.clip(y_u, -1, 1)**2) / np.maximum(1.0, shots_u))
    inv_var = 1.0 / var

    # Fit y(s) ≈ a0 + a1 s + a2 s^2 (degree=1 or 2); return y(0)=a0
    deg = int(max(1, min(degree, len(s_u) - 1)))
    coeffs = np.polynomial.polynomial.Polynomial.fit(s_u, y_u, deg, w=inv_var).convert().coef
    E0 = float(np.clip(coeffs[0], -1.0, 1.0))  # physical clip for Pauli expectation

    info = {"s_eff": s_u.tolist(), "y": y_u.tolist(), "shots": shots_u.tolist(), "deg": deg}
    return E0, info


if __name__ == "__main__" :
    # n_q = 14
    # my_qc = build_circuit(n_q)
    # # noise model
    # my_backend = FakeMumbaiV2()
    # fig_hist,fig_circ,counts_noisy = run_circuit_with_backend(qc=my_qc,backend=my_backend)
    # fig_hist,fig_circ,counts_plain = run_circuit_plain(qc=my_qc)
    # print(abs(expectation(counts_noisy,n_q)))

    noisy_exps = {}
    plain_exps = {}
    mitigated_global_exps = {}
    mitigated_multi_exps ={}
    n_q_max = 17

    

    for n_q in range(2,n_q_max,2):
        my_qc = build_circuit(n_q)
        s_values = [1, 3,5]
        # noise model
        my_backend = FakeMumbaiV2()
        counts_noisy = run_circuit_with_backend(qc=my_qc,backend=my_backend)
        counts_plain = run_circuit_plain(qc=my_qc)
        E0_g, info_g = zne_poly_extrapolate(
            my_qc, n_q, s_values=[1.0, 1.5, 2.0, 2.5],
            folder=fold_global, backend=my_backend, degree=1
        )


        E0_r, info_r = zne_poly_extrapolate(
        my_qc, n_q, s_values=[1.0, 1.5, 2.0, 2.5],
        folder=lambda c, s, seed=None: fold_random(c, s, seed=seed),
        backend=my_backend, degree=1, seeds=1, seed_base=123
    )




        noisy_exps[n_q] = expectation(counts_noisy, n_q)
        plain_exps[n_q] = expectation(counts_plain, n_q)
        mitigated_global_exps[n_q] = E0_g
        mitigated_multi_exps[n_q] = E0_r
        

    xs1 = sorted(noisy_exps.keys())
    ys1 = [noisy_exps[k] for k in xs1]
    xs2 = sorted(plain_exps.keys())
    ys2 = [plain_exps[k] for k in xs2]
    xs3 = sorted(mitigated_global_exps.keys())
    ys3 = [mitigated_global_exps[k] for k in xs3]
    xs4 = sorted(mitigated_multi_exps.keys())
    ys4 = [mitigated_multi_exps[k] for k in xs4]

    plt.figure()
    plt.plot(xs1, ys1, marker='o', linestyle='-', label="Noisy")   # markers at each point
    plt.plot(xs2, ys2, marker='s', linestyle='--', label="Plain")  # different marker style
    plt.plot(xs3, ys3, marker='+', linestyle='-', label="global folding mitigated")  # different marker style
    plt.plot(xs4, ys4, marker='h', linestyle='-', label="rando folding mitigated")  # different marker style
    plt.xlabel('n_q (qubits in Z block)')
    plt.ylabel(r'$\langle Z^{\otimes n_q}\rangle$')
    plt.title('Expected Value vs. system size')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

        
