"""Sycamore-family chips: native fSim gates, coherent offsets, median noise and outlier flags."""
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from quantum_circuit_simulator import design, devices
from quantum_circuit_simulator.compiler import compile_circuit
from quantum_circuit_simulator.interop import Program, convert
from quantum_circuit_simulator.statevector import statevector

SYC = (math.pi / 2, math.pi / 6)
LINE_2020 = [(7, 6), (7, 5), (7, 4), (7, 3), (7, 2), (6, 2)]   # Google's SK line in Harrigan et al. 2021


def fsim_matrix(theta, phi):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0, 0, 0], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [0, 0, 0, np.exp(-1j * phi)]])


def two_qubit_state(gate):
    """|psi> = gate (H x RY(0.7)) |00>, wire 0 the least significant bit, by plain matrices."""
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    ry = np.array([[math.cos(0.35), -math.sin(0.35)], [math.sin(0.35), math.cos(0.35)]])
    psi = np.kron(ry, h) @ np.array([1, 0, 0, 0], complex)
    return gate @ psi


def zz(psi):
    return float(np.real(np.vdot(psi, np.diag([1, -1, -1, 1]) @ psi)))


def head(gate):
    return Program(2, [("h", [0], []), ("ry", [1], [0.7]), gate])


def test_rainbow_and_weber_calibrate_syc_and_sqrt_iswap():
    for name in ("google_rainbow", "google_weber"):
        chip = devices.get(name)
        assert {"syc", "sqrt_iswap"} <= set(chip.native_gates["two_qubit"])
        syc = chip.gate_calibrations["syc"]
        assert syc["angles"] == (SYC,)
        assert syc["time_2q"] == pytest.approx(12e-9)
        assert len(syc["coupler_errors"]) == len(chip.edges) == len(syc["coupler_offsets"])
        assert chip.keeps_fsim()
        again = devices.Device.from_dict(json.loads(chip.to_json()))
        assert again.gate_calibrations == chip.gate_calibrations
    assert devices.get("google_willow_pink").gate_calibrations == {}
    assert not devices.get("google_willow_pink").keeps_fsim()


def test_rainbow_defective_coupler_values():
    """Rainbow (16 Nov 2021): coupler (6,2)-(7,2) has SYC Pauli error 0.143 and theta offset -0.59 rad."""
    chip = devices.get("google_rainbow")
    a, b = chip.grid_index([(6, 2), (7, 2)])
    error, (theta, phi) = chip.coupler_gate("syc", a, b)
    assert error * 5 / 4 == pytest.approx(0.1426, abs=1e-3)   # stored as average infidelity, 4/5 of Pauli error
    assert theta == pytest.approx(-0.5905, abs=1e-3)
    assert chip.qubit(b, "readout")[1] == pytest.approx(0.3872)


@pytest.mark.parametrize("gate", [("syc", [0, 1], []), ("fsim", [0, 1], [0.3, 1.1]),
                                  ("sqrt_iswap", [0, 1], []), ("iswap", [0, 1], [])])
def test_fsim_gates_native_and_decomposed_match_matrices(gate):
    theta, phi = {"syc": SYC, "sqrt_iswap": (-math.pi / 4, 0), "iswap": (-math.pi / 2, 0)}.get(gate[0], gate[2])
    expected = two_qubit_state(fsim_matrix(theta, phi))
    direct = np.asarray(statevector(convert(head(gate)).circuit))
    assert abs(np.vdot(expected, direct)) ** 2 == pytest.approx(1, abs=1e-12)
    on_cz = compile_circuit(head(gate), devices.get("line", n=2), noise=False, layout="trivial")
    assert abs(np.vdot(expected, np.asarray(statevector(on_cz.circuit)))) ** 2 == pytest.approx(1, abs=1e-12)
    assert on_cz.report["two_qubit_gates"] > 1    # decomposed into CZ gates


def test_syc_stays_native_on_rainbow():
    chip = devices.get("google_rainbow")
    layout = chip.grid_index([(7, 6), (7, 5)])
    compiled = compile_circuit(head(("syc", [0, 1], [])), chip, layout=layout)
    assert compiled.report["two_qubit_gates"] == 1
    entry = compiled.report["noise_budget"]["couplers"][f"{min(layout)}-{max(layout)}"]
    assert entry["gate_types"] == {"syc": 1}
    assert entry["gate_error"] == pytest.approx(chip.coupler_gate("syc", *layout)[0])
    assert entry["syc_offset_rad"] == pytest.approx(list(chip.coupler_gate("syc", *layout)[1]))
    noiseless = compile_circuit(head(("syc", [0, 1], [])), chip, layout=layout, noise=False)
    assert noiseless.expectation("Z0*Z1").value == pytest.approx(zz(two_qubit_state(fsim_matrix(*SYC))), abs=1e-12)


def test_coherent_offset_is_applied():
    """A chip whose only error is a SYC theta/phi offset turns SYC into fSim(pi/2 + dtheta, pi/6 + dphi)."""
    offset = (-0.59, 0.21)
    chip = design.from_edges("offset-pair", 2, [(0, 1)], native_gates={"one_qubit": ["rz"], "two_qubit": ["syc"]})
    chip = chip.with_noise(gate_calibrations={"syc": {"angles": [SYC], "coupler_offsets": [[0, 1, *offset]]}})
    compiled = compile_circuit(head(("syc", [0, 1], [])), chip, layout="trivial")
    expected = zz(two_qubit_state(fsim_matrix(SYC[0] + offset[0], SYC[1] + offset[1])))
    assert compiled.expectation("Z0*Z1").value == pytest.approx(expected, abs=1e-12)
    assert compile_circuit(head(("syc", [0, 1], [])), chip, layout="trivial", noise_scale=0).expectation(
        "Z0*Z1").value == pytest.approx(zz(two_qubit_state(fsim_matrix(*SYC))), abs=1e-12)


def test_median_noise_replaces_every_qubit_and_coupler():
    chip = devices.get("google_rainbow")
    median = devices.get("google_rainbow", noise="median")
    assert median.qubit_overrides == {} and median.coupler_errors == {}
    m = chip.medians()
    assert median.readout == pytest.approx(m["readout"])
    syc = median.gate_calibrations["syc"]
    assert syc["coupler_errors"] == {} and syc["offset"] == pytest.approx(m["gates"]["syc"]["offset"])
    assert median.coupler_gate("syc", *chip.grid_index([(6, 2), (7, 2)]))[0] == pytest.approx(
        m["gates"]["syc"]["error_2q"])
    assert median.outliers() == []
    assert median.summary()["noise_values"] == "median"
    with pytest.raises(ValueError):
        devices.get("google_rainbow", noise="typical")
    with pytest.raises(ValueError):
        devices.get("google_rainbow", rows=3)


def test_outliers_name_the_broken_qubit_and_coupler_on_googles_sk_line():
    chip = devices.get("google_rainbow")
    line = list(range(len(LINE_2020)))
    program = Program(len(line), [("h", [q], []) for q in line] + [("syc", [q, q + 1], []) for q in line[:-1]])
    compiled = compile_circuit(program, chip, layout=chip.grid_index(LINE_2020))
    budget = compiled.report["noise_budget"]
    found = {(o["label"], o["quantity"]) for o in budget["outliers"]}
    assert ("(7,2)", "readout_p10") in found
    assert {("(6,2)-(7,2)", "syc_error"), ("(6,2)-(7,2)", "syc_theta_offset_rad")} <= found
    assert all(o["ratio"] >= 5 for o in budget["outliers"])
    assert "median" in budget["outlier_note"]
    median = compile_circuit(program, devices.get("google_rainbow", noise="median"), layout=chip.grid_index(LINE_2020))
    assert median.report["noise_budget"]["outliers"] == []
    off = compile_circuit(program, chip, layout=chip.grid_index(LINE_2020), outlier_factor=None)
    assert "outliers" not in off.report["noise_budget"]


def test_design_edits_keep_calibrations_on_the_right_couplers():
    chip = devices.get("google_rainbow")
    a, b = chip.grid_index([(6, 2), (7, 2)])
    smaller = design.remove_qubits(chip, [0])
    renumber = {int(k): v for k, v in smaller.parameters["renumbering"].items()}
    assert smaller.coupler_gate("syc", renumber[a], renumber[b]) == chip.coupler_gate("syc", a, b)


def test_cli_compiles_syc_and_takes_median_noise(tmp_path):
    path = tmp_path / "syc.qasm"
    path.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\nsyc q[0],q[1];\n')
    run = lambda *extra: json.loads(subprocess.run(  # noqa: E731
        [sys.executable, "-m", "quantum_circuit_simulator", "compile", str(path), "--device", "google_rainbow", *extra],
        capture_output=True, text=True, timeout=60).stdout)
    calibrated, median = run(), run("--device-param", "noise=median")
    assert calibrated["ok"] and median["ok"]
    (entry,) = calibrated["compile"]["noise_budget"]["couplers"].values()
    assert entry["gate_types"] == {"syc": 1}
    assert median["compile"]["device"] == "google_rainbow (median noise)"
    assert "outliers" in calibrated["compile"]["noise_budget"]


def test_from_cirq_matches_cirq():
    cirq = pytest.importorskip("cirq")
    qubits = [cirq.GridQubit(7, 4), cirq.GridQubit(7, 5), cirq.GridQubit(7, 6)]
    a, b, c = qubits
    circuit = cirq.Circuit(
        cirq.H(a), cirq.ry(0.5)(b), cirq.rx(1.1)(c),
        cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=-0.2)(a), cirq.T(c),
        cirq.FSimGate(math.pi / 2, math.pi / 6)(a, b), cirq.ZZ(b, c) ** 0.37, cirq.SWAP(a, b),
        cirq.ISWAP(b, c) ** 0.5, cirq.CZ(a, c) ** 0.4, cirq.PhasedFSimGate(0.2, 0, 0, 0, 0.4)(a, b),
        cirq.Y(a) ** 0.33, cirq.measure(*qubits))
    from quantum_circuit_simulator.interop import from_cirq
    program = from_cirq(circuit)
    assert program.labels == qubits
    expected = cirq.final_state_vector(cirq.drop_terminal_measurements(circuit), qubit_order=qubits[::-1],
                                       dtype=np.complex128)
    psi = np.asarray(statevector(convert(program).circuit))
    assert abs(np.vdot(expected, psi)) ** 2 == pytest.approx(1, abs=1e-10)
    chip = devices.get("google_rainbow")
    compiled = compile_circuit(circuit, chip, layout=chip.grid_index(program.labels), noise=False)
    gates = {g for e in compiled.report["noise_budget"]["couplers"].values() for g in e["gate_types"]}
    assert {"syc", "sqrt_iswap"} <= gates


def test_observable_with_a_signed_coefficient_after_plus():
    """"a + -1*b" once added a hidden constant term of 1; SK observables with negative weights hit it."""
    from quantum_circuit_simulator.interop import ConversionError, parse_observable
    assert parse_observable("-1*Z0*Z1 + -1*Z0*Z2", 3) == [(-1.0, {0: "Z", 1: "Z"}), (-1.0, {0: "Z", 2: "Z"})]
    assert parse_observable("Z0 - -0.5*Z1", 2) == [(1.0, {0: "Z"}), (0.5, {1: "Z"})]
    with pytest.raises(ConversionError):
        parse_observable("Z0 +", 1)
