# show_figs.py
from qiskit import QuantumCircuit
from qiskit_aer.primitives import SamplerV2
from qiskit.visualization import plot_histogram
import matplotlib.pyplot as plt

# Build a Bell circuit
def build_circuit() :
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def run_circuit(qc):
    sampler = SamplerV2()
    counts = sampler.run([qc], shots=2000).result()[0].join_data().get_counts()
    fig_hist = plot_histogram(counts, title="Bell state counts")
    fig_circ = qc.draw(output="mpl")
    return fig_hist,fig_circ



if __name__ == "__main__" :
    my_qc = build_circuit()
    fig_hist,fig_circ = run_circuit(my_qc)
    plt.show()

