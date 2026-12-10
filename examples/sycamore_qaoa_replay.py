"""Replay Google's 2020 SK-model QAOA (Harrigan et al., Nature Physics 17, 332, 2021) on Rainbow.

Builds an n-qubit Sherrington-Kirkpatrick instance as Google did: a linear swap network of
ZZ-then-SWAP layers on the line (7,6), (7,5), (7,4), (7,3), (7,2), (6,2), compiled to Sycamore
gates by Cirq. It then evaluates the score <C>_noisy / <C>_ideal with Rainbow's per-qubit
calibration and with its median values, lists the outliers the compile report flags, and, with
--cirq, compares with Cirq's density-matrix simulation under NoiseModelFromGoogleNoiseProperties.

    python examples/sycamore_qaoa_replay.py [--n 6] [--p 1] [--cirq]

Needs cirq-google and scipy. The instance is a fixed sample (+-1 couplings), not Google's.
"""
import argparse
import math

import cirq
import cirq_google as cg
import numpy as np
from scipy.optimize import minimize

from quantum_circuit_simulator import devices
from quantum_circuit_simulator.compiler import compile_circuit
from quantum_circuit_simulator.interop import from_cirq

LINE = [(7, 6), (7, 5), (7, 4), (7, 3), (7, 2), (6, 2)]
EDGES = {4: [(0, 1, -1), (0, 2, -1), (0, 3, 1), (1, 2, 1), (1, 3, 1), (2, 3, 1)],
         6: [(0, 1, -1), (0, 2, 1), (0, 3, -1), (0, 4, 1), (0, 5, 1), (1, 2, -1), (1, 3, 1), (1, 4, -1), (1, 5, 1),
             (2, 3, 1), (2, 4, -1), (2, 5, -1), (3, 4, -1), (3, 5, -1), (4, 5, -1)]}


def costs(n, edges):
    z = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
    return sum(w * z[:, u] * z[:, v] for u, v, w in edges).astype(float)


def ideal_angles(n, c, p, seed=0):
    """Minimise <C> noiselessly from several starts; returns gammas, betas and the ideal energy."""
    def energy(x):
        psi = np.full(1 << n, 2 ** (-n / 2), complex)
        for g, b in zip(x[:p], x[p:]):
            psi = (psi * np.exp(-1j * g * c)).reshape([2] * n)
            for ax in range(n):
                a0, a1 = np.take(psi, 0, ax), np.take(psi, 1, ax)
                psi = np.stack([np.cos(b) * a0 - 1j * np.sin(b) * a1, -1j * np.sin(b) * a0 + np.cos(b) * a1], ax)
            psi = psi.reshape(-1)
        return float(np.real(np.vdot(psi, c * psi)))
    rng = np.random.default_rng(seed)
    starts = [np.r_[np.linspace(0.05, 0.2, p), -np.linspace(0.4, 0.1, p)]]
    starts += [np.r_[rng.uniform(0, math.pi / 2, p), rng.uniform(-math.pi / 4, math.pi / 4, p)] for _ in range(12)]
    best = min((minimize(energy, x0, method="L-BFGS-B") for x0 in starts), key=lambda r: r.fun)
    return best.x[:p], best.x[p:], best.fun


def swap_network(line, n, edges, gammas, betas):
    """ZZ(gamma w) then SWAP on alternating pairs, n layers per QAOA layer; returns the circuit and
    the qubit holding each logical qubit at the end."""
    weight = {frozenset((u, v)): w for u, v, w in edges}
    at = list(range(n))
    circuit = cirq.Circuit(cirq.H.on_each(line))
    for g, b in zip(gammas, betas):
        for layer in range(n):
            moment = []
            for k in range(layer % 2, n - 1, 2):
                w = weight.get(frozenset((at[k], at[k + 1])), 0)
                moment += [cirq.ZZPowGate(exponent=2 * g * w / math.pi, global_shift=-0.5).on(line[k], line[k + 1]),
                           cirq.SWAP(line[k], line[k + 1])]
                at[k], at[k + 1] = at[k + 1], at[k]
            circuit.append(moment, strategy=cirq.InsertStrategy.NEW_THEN_INLINE)
        circuit.append(cirq.rx(2 * b).on_each(line))
    syc = cirq.optimize_for_target_gateset(circuit, gateset=cg.SycamoreTargetGateset())
    syc = cirq.merge_single_qubit_gates_to_phxz(cirq.eject_z(cirq.eject_phased_paulis(syc)))
    # Z rotations after a qubit's last physical gate do not change Z-basis statistics; Cirq's noise
    # model would charge them time and error, so drop them, and keep SYC and one-qubit gates in
    # separate moments as the hardware does.
    last = {}
    ops = list(syc.findall_operations(lambda op: True))
    for i, op in ops:
        if not isinstance(op.gate, cirq.ZPowGate):
            for q in op.qubits:
                last[q] = i
    syc = syc.copy()
    syc.batch_remove([(i, op) for i, op in ops if isinstance(op.gate, cirq.ZPowGate) and i > last.get(op.qubits[0], -1)])
    syc = cirq.drop_empty_moments(cirq.drop_negligible_operations(syc))
    syc = cirq.stratified_circuit(syc, categories=[lambda op: len(op.qubits) == 2])
    return syc, {q: line[k] for k, q in enumerate(at)}


def cirq_score(circuit, props, final, edges, ideal):
    model = cg.NoiseModelFromGoogleNoiseProperties(props)
    model.noise_models = model.noise_models[:3]    # thermal, coherent fSim, depolarizing; readout below
    qubits = sorted(circuit.all_qubits())
    rho = cirq.DensityMatrixSimulator(noise=model, dtype=np.complex128).simulate(circuit, qubit_order=qubits)
    probs = np.clip(np.real(np.diag(rho.final_density_matrix)), 0, None).reshape([2] * len(qubits))
    for ax, q in enumerate(qubits):
        e0, e1 = props.readout_errors[q]
        probs = np.moveaxis(np.tensordot([[1 - e0, e1], [e0, 1 - e1]], probs, axes=([1], [ax])), 0, ax)
    probs = probs.reshape(-1)
    n, idx = len(qubits), np.arange(1 << len(qubits))
    z = {q: 1 - 2 * ((idx >> (n - 1 - k)) & 1) for k, q in enumerate(qubits)}
    return sum(w * probs @ (z[final[u]] * z[final[v]]) for u, v, w in edges) / ideal


def median_properties(props):
    import dataclasses
    med = lambda values: float(np.median(list(values)))  # noqa: E731
    by_type = {}
    for k, v in props.gate_pauli_errors.items():
        by_type.setdefault((k.gate_type, len(k.qubits)), []).append(v)
    theta, phi = med(g.theta for g in props.fsim_errors.values()), med(g.phi for g in props.fsim_errors.values())
    return dataclasses.replace(
        props, t1_ns={q: med(props.t1_ns.values()) for q in props.t1_ns},
        tphi_ns={q: med(props.tphi_ns.values()) for q in props.tphi_ns},
        readout_errors={q: np.median(np.array(list(props.readout_errors.values())), axis=0).tolist()
                        for q in props.readout_errors},
        gate_pauli_errors={k: med(by_type[k.gate_type, len(k.qubits)]) for k in props.gate_pauli_errors},
        fsim_errors={k: cirq.PhasedFSimGate(theta=theta, phi=phi) for k in props.fsim_errors})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=6, choices=sorted(EDGES))
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--cirq", action="store_true", help="also simulate with Cirq's density matrix")
    args = parser.parse_args()
    n, edges = args.n, EDGES[args.n]
    gammas, betas, ideal = ideal_angles(n, costs(n, edges), args.p)
    line = [cirq.GridQubit(*rc) for rc in LINE[:n]]
    circuit, final = swap_network(line, n, edges, gammas, betas)
    program = from_cirq(circuit)
    wire = {q: i for i, q in enumerate(program.labels)}
    observable = " + ".join(f"{w}*Z{wire[final[u]]}*Z{wire[final[v]]}" for u, v, w in edges)
    print(f"SK n={n}, p={args.p}: {sum(1 for op in circuit.all_operations() if len(op.qubits) == 2)} SYC gates")
    props = cg.engine.load_device_noise_properties("rainbow") if args.cirq else None
    for noise in ("calibrated", "median"):
        chip = devices.get("google_rainbow", noise=noise)
        compiled = compile_circuit(program, chip, layout=chip.grid_index(program.labels))
        line_out = f"  {noise:10s} score {compiled.expectation(observable).value / ideal:.3f}"
        if props is not None:
            cal = props if noise == "calibrated" else median_properties(props)
            line_out += f"   Cirq {cirq_score(circuit, cal, final, edges, ideal):.3f}"
        print(line_out)
        for o in compiled.report["noise_budget"].get("outliers", []):
            print(f"    outlier {o['label']:12s} {o['quantity']:22s} {o['value']:+.4f} (median {o['median']:+.4f}, "
                  f"{o['ratio']:.1f}x)")


if __name__ == "__main__":
    main()
