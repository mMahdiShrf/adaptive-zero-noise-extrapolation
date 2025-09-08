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
    my_tqc = transpile(qc,backend=my_backend)
    counts = sampler.run([my_tqc], shots=2048).result()[0].join_data().get_counts()
    return counts
    # fig_hist = plot_histogram(counts, title="GHZ state counts")
    # fig_circ = qc.draw(output="mpl")
    # return fig_hist,fig_circ,counts

from typing import Dict
import math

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

    for n_q in range(2,15,2):
        my_qc = build_circuit(n_q)
        # noise model
        my_backend = FakeMumbaiV2()
        counts_noisy = run_circuit_with_backend(qc=my_qc,backend=my_backend)
        counts_plain = run_circuit_plain(qc=my_qc)

        noisy_exps[n_q] = expectation(counts_noisy, n_q)
        plain_exps[n_q] = expectation(counts_plain, n_q)
        

    xs1 = sorted(noisy_exps.keys())
    ys1 = [noisy_exps[k] for k in xs1]
    xs2 = sorted(plain_exps.keys())
    ys2 = [plain_exps[k] for k in xs2]

    plt.figure()
    plt.plot(xs1, ys1, marker='o', linestyle='-', label="Noisy")   # markers at each point
    plt.plot(xs2, ys2, marker='s', linestyle='--', label="Plain")  # different marker style
    plt.xlabel('n_q (qubits in Z block)')
    plt.ylabel(r'$\langle Z^{\otimes n_q}\rangle$')
    plt.title('All-Z correlator vs. system size')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
        
