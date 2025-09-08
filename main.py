# show_figs.py
from qiskit import QuantumCircuit ,transpile
from qiskit_ibm_runtime import SamplerV2       
from qiskit.visualization import plot_histogram
from qiskit_ibm_runtime.fake_provider import FakeManilaV2
import matplotlib.pyplot as plt



# Build a Bell circuit
def build_circuit(n) :
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(0,n-1):
        qc.cx(i,i+1)
    qc.measure(range(0,n,1), range(0,n,1))
    return qc



def run_circuit(qc,backend):
    sampler = SamplerV2(backend)
    my_tqc = transpile(qc,backend=my_backend)
    counts = sampler.run([my_tqc], shots=1024).result()[0].join_data().get_counts()
    fig_hist = plot_histogram(counts, title="GHZ state counts")
    print(counts)
    fig_circ = qc.draw(output="mpl")
    return fig_hist,fig_circ



if __name__ == "__main__" :
    my_qc = build_circuit(5)
    # noise model
    my_backend = FakeManilaV2()
    fig_hist,fig_circ = run_circuit(qc=my_qc,backend=my_backend)
    plt.show()

