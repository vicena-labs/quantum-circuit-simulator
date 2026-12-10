# Validation of source alphas 0.2.0a1 and 0.2.0a2

Recorded November 19, 2026, on Linux x86_64 with Python 3.12.14, NumPy 2.5.5, GCC 14.2 and pytest 9.2.0. This is a local qualification record, not a claim that hosted CI or every operating system passed.

## Numerical and integration checks

- The core/public-API/CLI suite passes **192 tests** from the working tree.
- Building a source distribution and local wheel succeeds. Installing that wheel into a separate environment and running the same suite passes **192 tests**. The tested runtime is the installed package, not the editable checkout.
- The optional external-adapter suite passes **14 tests** with the pinned packages in `benchmarks/requirements.txt`.
- Native C++ passes strict warning/syntax checks. The retained experimental fresh constructor and its reference to the maintained kernel compile through syntax checking; this does not qualify the experimental parser for untrusted service use.
- The final external comparison records 84 requested backend/output pairs, including 67 eligible successes and all unsupported, capped, truncated and timeout outcomes. There are no accuracy failures among returned comparisons. Source hashes match the delivered runtime and harness.

Tests cover independent Kraus density calculations, analytic noisy products, gradients through zero angles, repeated shared parameters, reversed and noncontiguous wires, internal plus inputs, masks above 64 wires, scalar ABI output boundaries, dense/graph budgets, preparation and evaluation fallbacks, idle readout, small graph coefficients and complete CLI error handling.

The final revision comparison builds both old and new native kernels with the same compiler, uses eleven distinct vectors and clears each worker's angle-transfer cache before timing. See [performance evidence](performance.md) and [complete external tables](../benchmarks/results/README.md) for scope and measurements.

## Source and release checks

The source export is selected from the standalone Git checkout. It contains source, tests, examples, documentation, license text and benchmark JSON. Compiled libraries, wheels, environment files, private calibration data and imported private repository history are excluded.

The built-in source hygiene checker passes the tracked tree and exported source. An additional detect-secrets 1.5.0 scan runs with live credential verification disabled. Entropy findings are reviewed against the benchmark's explicit SHA-256 fields; source/library digests are not credentials. No unresolved credential finding remains. These static checks cannot prove absence of unknown or intentionally obfuscated secrets.

The mechanical release check confirms Apache-2.0 metadata, LICENSE, NOTICE and security guidance. It does not determine ownership or trademark rights. Future contributed source and third-party material still need appropriate permission and notices.

No binary build is included in the source release. A clean local commit and downloadable source archive do not by themselves establish that a public repository exists; publication must be verified separately in GitHub.

## Remaining qualifications

The graph is experimental and can be slower or require more preparation memory. Dense fallback is deliberately bounded. Numeric filtering is declared, and no global numerical-error certificate is claimed. GPU/Julia/MPO/trajectory performance, the historical calibrated 127-wire family, hosted application latency and other operating systems remain outside this run's qualification. See [comparison methodology](comparison-methodology.md).

## Developer-toolkit extension: 0.2.0a2 (November 19, 2026)

Version 0.2.0a2 adds a validated undirected topology helper, an architecture
playground (line/grid/custom coupling graphs), a small MaxCut QAOA circuit, a
toy variational-energy loop and a short correctness-checked backend comparison.
The sparse numerical kernel, reference backend, graph and dense backends were
not modified. The original 0.2.0a1 performance numbers above do not acquire
new scope from these examples.

The complete Python test suite ran against an **installed copy** on Linux
x86_64 with CPython 3.13.5, NumPy 2.3.5 and pytest 9.0.2: **208 passed**.
The new tests check topology validation/edge matching, a custom graph,
architecture-probe parity, zero-parameter MaxCut expectations, analytic QAOA
gradients against independent finite differences and the bounded dense
backend, toy variational energy, and a five-backend smoke comparison. The
source build and example CLIs were also run successfully.

No hosted hardware, physical calibration, general chip routing, quantum error
correction, gate sampling or full-state simulations were added or validated.
The source release must pass its scanner again after any changes.

Return to [README](../README.md).

## Large-register extension: 0.3.0a1 (November 19–20, 2026)

The logical width increases to 16,384 without changing native 256-wire Pauli masks. A shared reverse query-bitset pass remaps every selected local cone into the existing native engine and adds opt-in trusted external backend registration. Wide-register tests include analytic/local-reference correctness, 4,096/16,384-wire examples, resource refusals, custom backends and topology limits. See [large-register qualification](large-register-validation.md) for exact coverage and observed local timings. This extension has no independent state-of-the-art head-to-head or live Vicena qualification.

## Sycamore gate and median noise (10 December 2026)

Unreleased; on the branch after 0.5.0rc5. Google's Rainbow and Weber models gain the Sycamore gate (`syc`, fSim(π/2, π/6)) with each coupler's error and coherent θ/φ offset from cirq-google 1.7.0's `load_device_noise_properties`, a median-noise variant of every chip, and outlier flags in the compile report.

**Gate conventions.** `fsim(θ, φ)`, `syc`, `sqrt_iswap` and `iswap` match Cirq's `FSimGate`, `SYC`, `SQRT_ISWAP` and `ISWAP` to state fidelity 1 − 1e-12, both as one native stage and decomposed into CZ gates for other chips (`tests/test_sycamore.py`, against plain matrices). `interop.from_cirq` reproduces Cirq's state vector for a circuit mixing PhasedXZ, T, Y powers, SYC, ZZ powers, SWAP, √iSWAP, CZ powers and PhasedFSim. A chip whose only error is a SYC offset gives exactly fSim(π/2 + δθ, π/6 + δφ).

**Google's 2020 SK line on Rainbow.** The SK circuits of Harrigan et al. (Nature Physics 17, 332, 2021) ran on the line (7,6), (7,5), (7,4), (7,3), (7,2), (6,2). In Rainbow's 16 November 2021 snapshot, qubit (7,2) has readout p(0|1) = 0.387 and the SYC on (6,2)–(7,2) has a Pauli error of 0.143 and a θ offset of −0.59 rad, against medians of 0.0088 and −0.036 rad. `examples/sycamore_qaoa_replay.py --cirq` builds a sample SK instance (couplings ±1), optimises its angles noiselessly, compiles the swap network to SYC gates with Cirq, and evaluates the score ⟨C⟩noisy / ⟨C⟩ideal with this package and with Cirq's density-matrix simulator under `NoiseModelFromGoogleNoiseProperties` (thermal, coherent fSim and depolarizing parts, readout applied to the probabilities):

| Circuit | Rainbow values | This package | Cirq |
| --- | --- | ---: | ---: |
| n = 4, p = 1, on (7,6)–(7,3), avoiding (7,2) | per qubit | 0.698 | 0.714 |
| same | median | 0.748 | 0.740 |
| n = 6, p = 1, through (7,2) and (6,2) | per qubit | 0.079 | 0.078 |
| same | median | 0.650 | 0.620 |
| n = 6, p = 2, same line | per qubit | 0.006 | −0.001 |
| same | median | 0.462 | 0.444 |

- The Cirq column equals the MirrorThink evaluation's independent check with the same instance and angles. The per-qubit model erases the signal on the line through (7,2), and the median model gives 0.62–0.65 and 0.44–0.46, near the 0.62 and 0.48 the evaluated run read from Google's published data for n = 6.
- The compile report's `noise_budget.outliers` names qubit (7,2) (readout p10, 7.6× the median) and coupler (6,2)–(7,2) (SYC error 16×, θ offset 16×, φ offset 5.9×), and also (7,2)–(7,3) (SYC error 7.6×, φ 5.6×) and (7,3)–(7,4) (φ 6.1×). On the median chip it is empty.
- The two simulators differ by up to 0.03. About 0.008 of it is Cirq's dephasing time T_phi, which Cirq infers from randomized benchmarking and this package does not model (Google publishes no T2). Most of the rest is that Cirq charges every Z rotation 25 ns and a one-qubit error, while this package keeps Z rotations virtual, as on the hardware; Cirq's result also depends on how the circuit is split into moments (without separating SYC and one-qubit moments and dropping trailing Z rotations, its median score at n = 6, p = 1 falls to 0.52), whereas this package schedules each gate as soon as its qubits are free.
- Times on an Apple M-series laptop, one thread: 1.4 s (n = 6, p = 1) and 4.7 s (p = 2) for this package's exact Pauli propagation of the full SK energy; 1–2 s for Cirq's density matrix.

**What it does not cover.** Two-qubit gates other than fSim-type ones still become CZ gates charged the chip's √iSWAP error, so a circuit should be compiled to SYC before replaying a Sycamore experiment. The √iSWAP offsets keep θ and φ only; Cirq's small ζ and γ phases for that gate are left out. Willow Pink's CZ offsets are not imported. The full suite after the change: 556 passed, 1 skipped (cvxpy not installed).

