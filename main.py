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


def run_circuit_with_backend(qc,backend):
    sampler = Sampler_Bck(backend)
    my_tqc = transpile(qc,backend=backend,optimization_level=0)
    counts = sampler.run([my_tqc], shots=2048).result()[0].join_data().get_counts()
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

def _split_unitary_tail(circ: QuantumCircuit):
    data = _ops_list(circ)
    cut = next((i for i,(op,_,_) in enumerate(data) if op.name in _NONUNITARY), len(data))
    return data[:cut], data[cut:]

def _new_like(circ: QuantumCircuit, name=None):
    qc = QuantumCircuit(*circ.qregs, *circ.cregs, name=name or circ.name)
    qc.global_phase = circ.global_phase
    return qc

_TWOQ_NAMES = {
    "cx","cz","ecr","swap","iswap","rxx","ryy","rzz","cp","crx","cry","crz","xx","yy","zz"
}
def _is_two_qubit_like(op):
    name = getattr(op, "name", "").lower()
    try:
        return getattr(op, "num_qubits", 1) >= 2 or name in _TWOQ_NAMES
    except Exception:
        return name in _TWOQ_NAMES

def _ops_list(circ):
    return [(ins.operation, ins.qubits, ins.clbits) for ins in circ.data]

_NONUNITARY = {"measure","reset","barrier","delay","initialize","kraus"}



def fold_local_multinomial(
    circ: QuantumCircuit,
    s: float,
    seed: int | None = None,
    twoq_bias: float = 2.0,
) -> QuantumCircuit:
    if s < 1:
        raise ValueError("scale s must be >= 1")
    if abs(s - 1.0) < 1e-12:
        return circ.copy()

    U_ops, tail = _split_unitary_tail(circ)
    N = len(U_ops)
    F = _new_like(circ, name=f"{circ.name}_multi{s}")

    rng = np.random.default_rng(seed)
    # total expected fold-pairs over the circuit
    total_pairs = int(round(((s - 1) / 2.0) * N))
    if N > 0 and total_pairs > 0:
        w = np.array([twoq_bias if _is_two_qubit_like(op) else 1.0 for (op,_,_) in U_ops], dtype=float)
        w = w / w.sum()
        pair_counts = rng.multinomial(total_pairs, w)
    else:
        pair_counts = np.zeros(N, dtype=int)

    for i, (op, q, c) in enumerate(U_ops):
        F.append(op, q, c)
        for _ in range(pair_counts[i]):
            F.append(op.inverse(), q, c); F.barrier()
            F.append(op,           q, c); F.barrier()

    for op, q, c in tail:
        F.append(op, q, c)

    return F


def fold_global(circ: QuantumCircuit, s: float) -> QuantumCircuit:
    if s < 1: raise ValueError("scale s must be >= 1")
    if abs(s - 1.0) < 1e-12: return circ.copy()

    # 1) split circuit into unitary prefix U and tail (measure/reset/etc.)
    data = _ops_list(circ)
    cut = next((i for i,(op,_,_) in enumerate(data) if op.name in _NONUNITARY), len(data))
    U_ops, tail = data[:cut], data[cut:]

    U = QuantumCircuit(*circ.qregs, *circ.cregs); U.global_phase = circ.global_phase
    for op, q, c in U_ops: U.append(op, q, c)

    F = QuantumCircuit(*circ.qregs, *circ.cregs, name=f"{circ.name}_fold{s}")
    F.global_phase = circ.global_phase
    F.compose(U, inplace=True); F.barrier()

    # 2) exact global folds for odd-integer part: s = 1 + 2k
    k = int((s - 1)//2)
    for _ in range(k):
        F.compose(U.inverse(), inplace=True); F.barrier()
        F.compose(U, inplace=True);          F.barrier()

    # 3) fractional leftover via suffix fold (optional)
    rem = s - (1 + 2*k)
    if rem > 1e-12 and U.data:
        L = len(U.data)
        m = max(1, min(L, round(rem * L / 2)))
        V = QuantumCircuit(*circ.qregs, *circ.cregs)
        for ins in list(U.data)[-m:]:
            if hasattr(ins, "operation"):
                V.append(ins.operation, ins.qubits, ins.clbits)
            else:
                V.append(ins[0], ins[1], ins[2])
        F.compose(V.inverse(), inplace=True); F.barrier()
        F.compose(V, inplace=True);           F.barrier()

    for op, q, c in tail: F.append(op, q, c)
    return F

def run_zne_expectations_random(qc, n_qubits, s_values, folder, backend, n_reps=7, seed0=42):
    rng = np.random.default_rng(seed0)
    Es_mean = []
    for s in s_values:
        Es = []
        for _ in range(n_reps):
            seed = int(rng.integers(0, 2**32 - 1))
            fqc = folder(qc, s, seed=seed)
            counts = run_circuit_with_backend(fqc, backend=backend)
            Es.append(expectation(counts, n_qubits))
        Es_mean.append(float(np.mean(Es)))

    s_arr = np.asarray(s_values, dtype=float)
    y = np.asarray(Es_mean, dtype=float)
    # Richardson/Lagrange weights
    w = []
    for i, si in enumerate(s_arr):
        li = 1.0
        for j, sj in enumerate(s_arr):
            if j != i:
                li *= (0.0 - sj) / (si - sj)
        w.append(li)
    w = np.array(w)
    E0 = float(np.dot(w, y))
    return E0, w, dict(zip(s_values, Es_mean))


def run_zne_expectations(qc, n_qubits, s_values, folder,backend):
    """runner: a function like lambda circ: run_circuit_plain(circ) or
       lambda circ: run_circuit_with_backend(circ, backend)"""
    Es = []
    for s in s_values:
        fqc = folder(qc, s)
        counts = run_circuit_with_backend(fqc,backend=backend)
        Es.append(expectation(counts, n_qubits))

    s = np.asarray(s_values, dtype=float)
    y = np.asarray(Es, dtype=float)
    w = []
    for i, si in enumerate(s):
        li = 1.0
        for j, sj in enumerate(s):
            if j != i:
                li *= (0.0 - sj) / (si - sj)
        w.append(li)
    w = np.array(w)
    E0 = float(np.dot(w, y))
    return E0, w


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
    n_reps   = 7                  # 5–10 good; increase if variance is high
    twoq_bias = 2.0  
    multi_folder = lambda c, s, seed=None: fold_local_multinomial(c, s, seed=seed, twoq_bias=twoq_bias)
    

    for n_q in range(2,n_q_max,2):
        my_qc = build_circuit(n_q)
        s_values = [1, 3,5]
        # noise model
        my_backend = FakeMumbaiV2()
        counts_noisy = run_circuit_with_backend(qc=my_qc,backend=my_backend)
        counts_plain = run_circuit_plain(qc=my_qc)
        E0, _ = run_zne_expectations(my_qc, n_q, s_values, folder=lambda c, s: fold_global(c, s),backend=my_backend)
        E0_multi, _, _ = run_zne_expectations_random(
        my_qc, n_q, s_values, folder=multi_folder, backend=my_backend, n_reps=n_reps, seed0=123
    )


        noisy_exps[n_q] = expectation(counts_noisy, n_q)
        plain_exps[n_q] = expectation(counts_plain, n_q)
        mitigated_global_exps[n_q] = E0
        mitigated_multi_exps[n_q] = E0_multi
        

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

        
