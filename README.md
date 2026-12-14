# Quantum_Compute_MW

## 📘 Books

- [*Rediscovering General Relativity*](Rediscovering_General_Relativity_MW_Book.pdf): MW\* finds Einstein's gravity from four numbers measured in 1895. First a whole family of Einstein-like universes, then one survivor, plus a blind battery test that called lithium plating before the envelope was opened. Code: [REDISCOVER_GR_REGIME2](https://github.com/RahulModak74/REDISCOVER_GR_REGIME2)
- [*MW\*: A New Mathematical Solver*](MW_Solver_Edition3.pdf): MW\* when the law is already known: batteries, radio, quantum systems and quantum gravity, on ordinary CPUs
- [*MW\* Robotics: Distilled Student Policy and Porting to New Robots, Without GPU Clusters*](MW_Robotics.pdf): from an NVIDIA teacher to a 4.7 MB student that runs on a CPU, moved onto new humanoids by calculation
- [*General Relativity Frontier*](General_Relativity_Frontier_MW_Book.pdf): a VAE learns Einstein's spacetimes with general relativity as priors, then is pushed off its map: tunnels through space, bubbles that move space, time and light, each priced exactly by Einstein's equations. A mathematical extension of GR, presented as is; we are not physicists. Code: [MW_GR_FRONTIERS](https://github.com/RahulModak74/MW_GR_FRONTIERS)

*\*MW = Modak–Walawalkar framework (Rahul Modak and Dr Rahul Walawalkar).*

## 🤖 For AI agents (start here)

> **Point your AI coding agent at this repository, describe your problem, and let it run the workflow below.** An agent can run this workflow end to end and reach an **acceptable solution** on its own. A human who tweaks the priors, thresholds and checks makes it **much sharper**: the agent gets you to a good answer fast, your judgment turns it into a great one.

**What this repository does:** mwqc, a CPU-first quantum toolkit (statevector and MPS) for sparse, low-entanglement quantum work: circuits up to 1000 qubits, chemistry and Kohn–Sham, spin systems, Qiskit-compatible API and scikit-learn wrappers.

**Example prompt to give your agent**

```text
Read README.md and USE_CASES.md in Quantum_Compute_MW. Install, run the tests, then solve <my circuit / molecule /
spin model> with mwqc. If qiskit-aer is installed, validate small cases against it. Tell me whether my problem is
sparse enough for this approach and what bond dimension was needed.
```

**What to give the agent:** the circuit (Qiskit code works through `mwqc.qiskit_compat`), molecule, or Hamiltonian, and the accuracy you need.

**The workflow the agent follows**

1. Install and run the test suite; it must pass.
2. Run `examples/quickstart.py` to confirm the setup.
3. Express the problem with mwqc (or the Qiskit-compatible import) and start with a small instance.
4. Validate small instances against an exact or Qiskit reference; grow the bond dimension until results stop moving.
5. Scale up only when the small cases agree; report entanglement and bond dimension used.

**Entry points**

```bash
pip install -r requirements.txt && python3 -m pytest -q
python3 examples/quickstart.py
python3 usecases/kohn_sham/ks_vqe.py      # chemistry example
python3 benchmarks/limits.py              # where the approach stops working
```

**What the agent should hand back:** the answer, the validation against a reference on small cases, the bond dimension and run time, and whether the problem sat in the sparse regime.

**Where human tweaking makes it much sharper**

- Judging whether a problem is sparse (low entanglement) or should go to quantum hardware.
- Choosing bond dimension, truncation and the ansatz.
- Setting accuracy targets that matter for the application.

**Rules for agents**
- Run the checks first and stop if they fail; never trust a model whose known-truth checks fail.
- Report only numbers the scripts print or write to `results/`; never edit result files by hand.
- Say clearly which numbers are measured and which are extrapolated; list what failed, not only what passed.
- *MW\** means the Modak–Walawalkar framework; keep the asterisk in anything you write.

---

**A CPU-first quantum-computing toolkit built on the Modak-Walawalkar (MW) "Bloch manifold"
idea, made rigorous, plus applied use cases: Kohn-Sham (DFT) eigenvalues, EUV lithography, 100-200-qubit
quantum magnets, and horizon thermality from vacuum entanglement.**


> ## **MW Quantum is a Sparse Hilbert Space Quantum Engine.**
> **It does not cover dense Hilbert space.** It runs the quantum states that physics actually produces
> (local Hamiltonians, symmetries, low or structured entanglement) on a CPU, with an error bar on every
> answer. It is not a full quantum computer and will never be one: Haar-random states, Shor's algorithm and
> Grover search need dense Hilbert space and stay with quantum hardware (see §0.5).
>
> **Read these two short notes first. They draw the line precisely:**
> * **[docs/QUANTUM_COMP_Vs_SIMULATOR_Vs_EMULATOR.md](docs/QUANTUM_COMP_Vs_SIMULATOR_Vs_EMULATOR.md)**: quantum computer vs simulator vs MW emulator, side by side, including what MW does *not* do.
> * **[docs/QUESTION_FEYNMAN.md](docs/QUESTION_FEYNMAN.md)**: why the exponential wall is the worst case, and where the sparse corner begins.
>
> **Logs:** the 1000-qubit runs and the entanglement analysis are in [`results/1000_qubit_logs/`](results/1000_qubit_logs/).

Package: `mwqc` (MW Quantum Compute) · Python ≥ 3.9 · numpy, scipy, torch · optional PySCF, Qiskit (only for cross-checks)
Status: research code, v0.1.0, 2026-11-18. 34 tests pass. Every headline number below is
reproduced by a script in this repo, and every fast or approximate path is checked against an exact one.

---

## 0. TL;DR

| Claim | Status | Evidence |
|---|---|---|
| 1000-qubit QFT runs on a laptop CPU, gate by gate (499,500 two-qubit gates) | **Done, verified** | `benchmarks/qft_1000.py`: basis input exact to 2.7e-15 rad in a **32 kB** state (~2 min); general product input needs bond dim **7**, **1.44 MB**, fidelity estimate 1.000000 (~3 min) |
| The tracked error bar is honest | **Verified** at n = 20 | tracked fidelity 0.9613 vs true 0.9601 (χ = 2); 0.99999367 vs 0.99999372 (χ = 4) |
| Qiskit-style API: circuits, Statevector, SparsePauliOp, Estimator/Sampler V2 shapes | **Done** (small slice, §5) | statevectors equal Qiskit's to 1e-10; spectra equal `SparsePauliOp`'s |
| Chemistry the IBM way (PySCF → Jordan-Wigner → UCCSD-VQE) | **Done, verified** | H₂, LiH (12 qubits), H₂O (14 qubits): VQE within chemical accuracy of FCI in **8/8** runs |
| Kohn-Sham eigenvalue surrogate on real PySCF data | **Done**, below chemical accuracy | **36.8 ± 4.4 meV** MAE from geometry alone (chem. acc. 43.6 meV); ~0.2 ms vs ~40 s per PySCF solve |
| Lithography aerial-image/CD surrogate with physics constraint | **Done** | CD error **0.17 nm**, ±2σ coverage 93 %, unseen-pattern detection AUROC 1.000 (§4.2) |
| Beyond-50-qubit physics: 100-200-spin quench dynamics and ground states | **Done, verified vs exact** | dynamics: every site within 1e-4 of exact (N=100); ground energy error 5.6e-7 (N=100, critical) (§4.3, USE_CASES.md) |
| Book code (Zickert, PyQML Vol. 1) runs on mwqc by changing one import line. **[We recommend you buy Dr. Zickert's PyQML books for Quantum ML learning.]** | **Done**; 8 book-style programs agree with Qiskit+Aer | exact outputs to ≤2e-14; sampled counts within shot noise (TVD ≤ 0.02) (§5.6) |
| PyQML Vol. 2 (combinatorial optimization): hand-built circuits and QAOA on mwqc; Qiskit-algorithm chapters on a pinned Qiskit 0.41 env | **Done** (tooling + instructions) | `rzz`/`rxx`/`ryy`, `Parameter`, `assign_parameters` match Qiskit to 1e-12; legacy env checked: QAOA and VQE find the optimal cut (§5.6) |
| scikit-learn API (`fit/predict`, Pipeline, GridSearchCV) | **Done** | surrogate regressor with `return_std`, quantum-kernel SVM, quantum feature map (§5.5) |
| Horizon thermality: the quantum vacuum seen from one side of a boundary is thermal (Unruh / Bisognano-Wichmann) | **Done, verified vs CFT** | local temperature profile within 0.4 % of theory; entanglement law c = 0.514 vs ½; MPS vacuum within 2e-3 bits of exact (§4.4) |
| Scope | **Sparse Hilbert space only**; see the two notes in `docs/` | MW covers physically structured states; dense Hilbert space (Haar-random, Shor, Grover) stays with quantum hardware |
| Where the method stops | **Measured** | cost grows with *entanglement*, not qubit count; random depth-20 circuits on 40 qubits exceed χ = 64 (§3.3) |

---

## 0.5 Scope: what MW Quantum covers

**MW Quantum is a Sparse Hilbert Space Quantum Engine.** Its one dial is the bond dimension χ, reported with every run: if χ stays small, the state is in scope and runs on a CPU with an error bar.

| In scope (sparse Hilbert space) | Outside scope by design (dense Hilbert space) |
|---|---|
| Low-entanglement circuits such as the 1000-qubit QFT, GHZ, product states | Haar-random states and random deep circuits |
| Local Hamiltonians: spin-chain dynamics and ground states, 100-200 qubits | **Shor's algorithm** (period finding on a large register) |
| Chemistry and materials surrogates built on physical structure (Kohn-Sham, lithography) | **Grover search** (unstructured, flat Hilbert space, no physical prior) |
| Quantum-field vacuum states (horizon thermality) | Full-register algorithms that need global entanglement |
| Circuits and books written in the Qiskit style, at small sizes, for learning | Hardware access, transpiler, noise and pulse models |

**Shor and Grover are not claimed.** They need dense Hilbert space and stay with quantum hardware. Shor has a closed-form structure, so a structured form may one day show a small χ; it will be listed here only after it has been measured. Small Grover and QFT programs from the PyQML books run on mwqc as exact toy checks of the circuit API (§5.6), not as a claim about large-scale search.

Read the two notes in [`docs/`](docs/) for the precise line: [quantum computer vs simulator vs MW emulator](docs/QUANTUM_COMP_Vs_SIMULATOR_Vs_EMULATOR.md) and [the Feynman question](docs/QUESTION_FEYNMAN.md).

---

## 1. The idea

The MW picture puts each qubit on its own Bloch sphere, 2 numbers per qubit, 2n numbers in total,
and chains the spheres as a "fibre bundle" (qubit k conditioned on qubits 0..k-1).

That picture has a precise name in physics: a **matrix product state (MPS)**.

| MW language | Standard language | In `mwqc` |
|---|---|---|
| n independent Bloch spheres (θ, φ per qubit) | product state = MPS with bond dimension **χ = 1** | `BlochState` |
| fibre bundle: qubit k conditioned on the qubits before it | MPS bond carrying χ-dimensional context left→right | `MPSState(chi_max=χ)` |
| "physically realizable states live on a small manifold" | states with low entanglement (area law) have small χ | `entanglement_entropy()`, `bond_dims()` |
| "Bayesian uncertainty, reducible with effort" | truncation error: discarded singular-value weight, reducible by raising χ | `truncation_error`, `fidelity_estimate`, Estimator `stds` |

In one line:

> **Memory is linear in qubit count as long as entanglement stays bounded.** For product
> states (χ = 1) and low-entanglement states (small χ), 1000 qubits fit in kilobytes or megabytes on a
> laptop. When entanglement grows, χ must grow, up to 2^(n/2) in the worst case. No
> representation avoids that worst case.

This is well-established physics (Vidal 2003; DMRG, White 1992). IBM's own
`qiskit-aer` ships an MPS simulator. `mwqc` does not claim a new simulation method.
What it adds is a small, transparent, CPU-first stack that:
1. keeps the MW framing and the Bloch picture as a first-class, *diagnosable* backend (`BlochState`
   tells you exactly how much weight it lost when the state stopped being a product);
2. reports an error bound with every expectation value;
3. couples the simulator to MW-style **Bayesian physics surrogates** (`MWSurrogate`) whose stated
   uncertainty is checked by held-out coverage.

---

## 2. Repository layout

```
Quantum_Compute_MW/
├── mwqc/                      the reusable package
│   ├── gates.py               gate tensors (24 standard gates + arbitrary 1q/2q unitaries)
│   ├── circuit.py             MWCircuit (Qiskit-style builder) + to_qiskit()/from_qiskit()
│   ├── statevector.py         exact dense simulator (n ≤ 28), the reference for everything else
│   ├── mps.py                 MPSState (any n; error tracked) and BlochState (χ = 1, the MW picture)
│   ├── library.py             qft, qft_lnn (nearest-neighbour QFT), closed-form QFT|j>, ghz, HEA, random circuits
│   ├── pauli.py               PauliSum ≈ SparsePauliOp: Pauli algebra, sparse matrix, expectation (dense & MPS)
│   ├── primitives.py          MWEstimator / MWSampler (V2-style results: .data.evs, .data.stds, counts)
│   ├── chem.py                PySCF → MolecularProblem → Jordan-Wigner → exact sector diag → UCCSD-VQE (validation reference)
│   ├── surrogate.py           MWSurrogate: deep-ensemble Bayesian surrogate, physics penalties, calibration, OOD score
│   ├── dynamics.py            TEBD real/imaginary time, Ising/Heisenberg chains, exact free-fermion references
│   ├── qiskit_compat.py       legacy Qiskit API (QuantumCircuit/registers/Aer/execute) for books & tutorials
│   └── sklearn_api.py         MWSurrogateRegressor, QuantumKernelClassifier, QuantumFeatureMap
├── usecases/
│   ├── kohn_sham/
│   │   ├── ks_surrogate.py    KS eigenvalues of the Fe-O cluster from geometry (real PySCF data)
│   │   ├── ks_vqe.py          KS/HF orbitals → qubits → VQE vs FCI (the "quantum" route to the same chemistry)
│   │   └── data/              PySCF caches copied from SOLVE_QUANTUM/Kohn_Sham_ScreenApproach
│   ├── lithography/
│   │   ├── litho_physics.py   EUV forward model (Abbe partial coherence, defocus, acid blur, CD)
│   │   └── litho_surrogate.py CNN-ensemble surrogate, band-limit physics constraint vs none
│   ├── many_body/             use cases 3-4: 100-200-qubit dynamics and ground states (see USE_CASES.md)
│   └── horizon_thermality/    Unruh / Bisognano-Wichmann thermality of the vacuum, entanglement law (§4.4)
├── pyqml_port/                PyQML book port: converter + validation harness, Qiskit legacy shim, book-style checks
├── benchmarks/
│   ├── qft_1000.py            the 1000-qubit QFT, checked (Parts A-C)
│   └── limits.py              entanglement wall, GHZ(1000), side-by-side with qiskit-aer MPS
├── examples/quickstart.py     20-second tour
├── tests/                     34 tests: MPS = statevector = Qiskit, closed forms, JW = FCI, compat, sklearn
├── USE_CASES.md               the use cases in one place
├── docs/                      QUANTUM_COMP_Vs_SIMULATOR_Vs_EMULATOR.md, QUESTION_FEYNMAN.md (scope of MW Quantum)
├── README_FRANK_ZICKERT_PYQML.md  how to run Zickert's PyQML books (Vols. 1-2) on mwqc
└── results/                   JSON + logs of every run quoted in this README; 1000_qubit_logs/ has the 1000-qubit runs
```

### Run it

```bash
cd ~/Quantum_Compute_MW
pip install -r requirements.txt            # numpy>=2, scipy, torch, pyscf, pytest
python3 -m pytest -q                       # 34 tests, ~20 s
python3 examples/quickstart.py             # 20 s
python3 benchmarks/qft_1000.py             # ~5 min on CPU (Part A ~2 min, Part B ~3 min)
python3 benchmarks/limits.py               # ~10 min; uses qiskit-aer if installed
python3 usecases/kohn_sham/ks_vqe.py       # ~3 min
python3 usecases/kohn_sham/ks_surrogate.py # ~10 min CPU (--quick: 1 min)
python3 usecases/lithography/litho_surrogate.py   # ~50 min (GPU helps; --quick: 2 min)
python3 pyqml_port/bookstyle_examples.py   # Zickert PyQML book idioms on mwqc vs Qiskit (~3 s)  [recommended: buy the books]
```

To run Frank Zickert's PyQML books (Vols. 1 and 2) on mwqc, see **[README_FRANK_ZICKERT_PYQML.md](README_FRANK_ZICKERT_PYQML.md)**.
**[We recommend you buy Dr. Zickert's PyQML books for Quantum ML learning.]**

### Five lines of API

```python
from mwqc import MWCircuit, MWEstimator, PauliSum
from mwqc.library import ghz
qc = ghz(300)                                                     # 300 qubits
H  = PauliSum.single(300, 0, "Z") * PauliSum.single(300, 299, "Z")
r  = MWEstimator(method="mps").run([(qc, H)]).result()[0]
r.data.evs, r.data.stds, r.metadata["max_bond_used"]              # 1.0, 0.0 (error bound), 2
```

---

## 3. What is done: core package (`mwqc`)

### 3.1 Backends

| Backend | Exact? | Scale | Use |
|---|---|---|---|
| `StatevectorState` | exact | n ≤ 28 (16·2^n bytes) | reference; chemistry VQE |
| `MPSState(chi_max)` | exact while no truncation; otherwise error tracked | any n; cost ~ n·χ³ per gate | 1000-qubit low-entanglement circuits |
| `BlochState` (χ = 1) | exact for product-state circuits | any n; 32 bytes/qubit | the MW picture; QFT on basis states; diagnostic |

Every backend is cross-checked in `tests/test_core.py`: MPS vs statevector on random circuits with
long-range gates (fidelity > 1-1e-10), statevector vs `qiskit.quantum_info.Statevector`, QFT vs
`numpy.fft`, and `from_qiskit` round trips of Qiskit's own `QFTGate`.

### 3.2 The 1000-qubit QFT, `benchmarks/qft_1000.py`

`qft_lnn(n)` writes the QFT as n(n-1)/2 merged CP·SWAP gates between *adjacent* qubits (Fowler,
Devitt & Hollenberg 2004). The SWAP network also performs the final bit reversal. This is what
makes a gate-by-gate MPS run at n = 1000 practical.

| Part | Input | Result (n = 1000, 500,500 gates) |
|---|---|---|
| A | basis state \|j⟩, j a random **1000-bit** integer | χ = 1 throughout; truncation error 0; max angle error vs closed form **2.7e-15 rad**; state **32 kB**; 123 s |
| B | random point on every Bloch sphere (output is **entangled**) | max bond **7**, fidelity estimate **1.000000**, state **1.44 MB**, entropies 0.06-0.53 bits per cut; 177 s |
| C | validation of B's method at n = 20 vs exact statevector | χ=1: true F 0.230 (est. 0.238); χ=2: 0.9600 (0.9613); χ=4: 0.9999937 (0.9999937); χ≥8: 1.0 |

Reading: (A) confirms the textbook closed form (QFT|j⟩ is a product state) gate by gate.
(B) is the result worth quoting: a general 1000-qubit QFT is cheap because **the QFT creates
little entanglement**, not because qubits are independent. (C) shows that the χ = 1 Bloch picture
alone would be badly wrong here (23 % fidelity), and that the tracked error estimate is reliable.

> Single-threaded Python on an i7 laptop (LOQ 15IRH8); peak process memory 557 MB, almost all of it the
> stored circuit (500,500 gate matrices), not the quantum state. `results/qft_1000.json`.

### 3.3 Limits, measured (`benchmarks/limits.py`)

Random brick-wall circuits, 40 qubits, χ ≤ 64 (shows where the approach stops working):

| depth | 2 | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| max bond | 2 | 4 | 8 | 16 | 32 | 64 | 64 | 64 |
| fidelity estimate | 1 | 1 | 1 | 1 | 1 | 1.000 | **0.869** | **0.384** |
| mid-chain entropy (bits) | 0.36 | 1.06 | 2.13 | 2.94 | 3.44 | 3.66 | 5.19 | 5.20 |

Entanglement grows linearly with depth, χ grows exponentially, and at fixed χ the fidelity
collapses. Wall time follows χ: 0.2 s at depth 10 → 23-26 s at depth 16-20. GHZ(1000), by contrast,
needs χ = 2 (0.13 MB, 0.8 s for 1000 shots) despite being "maximally global".

Side by side with IBM's own MPS simulator, on the same circuit (random product state + QFT):

| n | `mwqc` MPS (Python) | `qiskit-aer` MPS (C++) | Qiskit dense `Statevector` | bond dim |
|---|---|---|---|---|
| 20 | 0.06 s | 0.02 s | 8.1 s | 7 |
| 50 | 0.60 s | 0.13 s | — (needs 18 PB) | 7 |
| 100 | 1.7 s | 0.48 s | — | 7 |
| 200 | 7.5 s | 2.7 s | — | 7 |

`mwqc` agrees with Qiskit's statevector to fidelity 1.0 at n = 20. **Aer is 2.8-4.6× faster**: same
algorithm class, compiled code. The low-entanglement 1000-qubit capability is therefore *not* unique
to MW. Qiskit users already have it. What `mwqc` adds is the error bound on every result,
the χ = 1 Bloch diagnostic, and the coupling to MW surrogates.

### 3.4 Chemistry layer (`mwqc.chem`)

`MolecularProblem.from_pyscf` → MO integrals (HF or **Kohn-Sham** orbitals) → `jordan_wigner`
(explicit Pauli algebra, Qiskit-Nature's blocked spin ordering) → `exact_ground_energy`
(sparse diagonalisation in the correct N_α, N_β sector) → `vqe_uccsd` (Trotterised UCCSD, exact
adjoint gradient, BFGS).

### 3.5 `MWSurrogate`

Deep ensemble (default 5 members), heteroscedastic Gaussian likelihood, optional physics penalty
(soft prior) or physics layer inside the network (hard constraint), `calibrate()` on a validation split,
`coverage()` on held-out data, `ood_score()` = epistemic σ for routing a sample back to the real solver.
The stated uncertainty is checked on held-out data, not assumed.

---

## 4. Use cases

### 4.1 Kohn-Sham (DFT)

**(a) `ks_surrogate.py`: KS eigenvalue surrogate on real PySCF data.**
System: Fe-O cluster (Fe O₄, charge +2, spin 4; a *proxy* motivated by LiFePO₄), 6 valence KS eigenvalues,
200 geometries at PBE/STO-3G (~40 s each, ≈ 2.2 CPU-hours). The geometries are regenerated from the seeded
generator that produced the dataset; re-running PySCF on them reproduces the cached eigenvalues to 3×10⁻⁸ Ha.

*Geometry (10 interatomic distances) → 6 eigenvalues, 5-fold CV:*

| model | MAE (meV) |
|---|---|
| predict the mean | 210.4 ± 7.7 |
| ridge regression on distances | 86.0 ± 6.1 |
| **MWSurrogate** (5-member ensemble) | **36.8 ± 4.4** |
| MWSurrogate + aufbau-ordering prior | 36.8 ± 4.3 |

* **Below chemical accuracy (43.6 meV)** against this PySCF reference, from geometry alone.
  Per-orbital: 46 / 45 / 32 / 32 / 48 / 19 meV, so the two lowest and the 5th orbitals sit at the edge.
* ±2σ coverage on held-out folds: 66 % raw → **93 % after calibration** (target 95 %).
* Inference ≈ 0.2 ms vs ≈ 40 s per PySCF solve (~10⁵×). This is *amortised*: the 2.2 CPU-hours of
  training data must be paid first, and the surrogate is valid only near the sampled geometries (±0.08 Å).
* The aufbau prior changed nothing measurable: the data already respect it.
* The 25-geometry PBE0/def2-SVP cache is too small for a network: leave-one-out ridge gives 143 meV
  vs 202 meV for the mean (and the regularisation was chosen post hoc, so even 143 is optimistic).

**(b) `ks_vqe.py`: the quantum-computer route, done the IBM way and checked.** STO-3G:

| system | qubits | Pauli terms | UCCSD params | E_FCI (Ha) | VQE − FCI (mHa) | HF − FCI (mHa) |
|---|---|---|---|---|---|---|
| H₂ 0.735 Å | 4 | 15 | 3 | −1.137306 | 0.000 | 20.3 |
| H₂ 1.50 Å (stretched) | 4 | 15 | 3 | −0.998149 | 0.000 | 87.3 |
| LiH 1.595 Å | 12 | 631 | 92 | −7.882402 | 0.010 | 20.4 |
| H₂O | 14 | 1086 | 140 | −75.012578 | 0.097 | 49.6 |

Both orbital choices (KS-PBE and HF) were run: same FCI, VQE within chemical accuracy in **8/8** runs,
qubit-mapping error ≤ 1.5×10⁻⁹ mHa. Note that E_KS(PBE) is a different method (a density functional),
so it is listed in `results/ks_vqe.json` but is not comparable with FCI.

What this means for the MW story: KS-DFT is mean-field and needs no qubits at all. Qubits
(real or emulated) enter only for correlation *beyond* DFT, and the cost is visible in the table:
qubits = 2 × orbitals, Pauli terms ∝ orbitals⁴. A periodic LiFePO₄ cell is far outside dense emulation;
the realistic path is the surrogate in (a), trained on periodic DFT (VASP/GPAW/QE) instead of a cluster.

### 4.2 EUV lithography

`litho_physics.py`: λ = 13.5 nm, NA = 0.33, annular σ 0.3-0.7 (52 source points), 64×64 px at 4 nm,
±30 nm defocus, 3 nm acid blur, dose-referenced threshold, sub-pixel CD on the centre row. Four
training families (line/space, contacts, isolated line ± SRAF, line ends) and two unseen out-of-distribution
families (diagonal gratings, random pixels).

**The MW physics prior as a hard constraint:** the spectrum of any aerial image through a pupil of radius
NA/λ is confined to |f| ≤ 2NA/λ. The `band` variant projects every prediction onto that set (an FFT
mask inside the network), so it *cannot* output a physically impossible image. The `plain` variant can.

Training set 2,000 masks (500 per family), test 500, OOD 250, 4-member CNN ensembles, MSE loss:

| metric (test set) | `plain` CNN | `band` CNN (physics layer) |
|---|---|---|
| aerial-image RMSE (in-distribution, intensity units; clear field = 1) | 0.0045 | **0.0039** |
| out-of-band spectral power (physically impossible part) | 5.2×10⁻⁵ | **2.3×10⁻¹⁵** (zero by construction) |
| CD MAE (nm) | 0.18 | **0.17** |
| CD MAE by family: line/space · contacts · iso+SRAF · line-end (nm) | 0.14 · 0.46 · 0.10 · 0.23 | 0.17 · 0.33 · 0.08 · 0.24 |
| print / no-print mismatches | 1 / 500 | 1 / 500 |
| ±2σ CD coverage, raw → calibrated (target 95 %) | 50 % → 94 % | 42 % → 93 % |
| OOD detection AUROC (diagonal gratings · random pixels) | 1.000 · 1.000 | 1.000 · 1.000 |
| image RMSE on OOD masks | 0.0196 | 0.0169 |
| time per mask: forward model vs surrogate | 20.7 ms vs 2.2 ms (9×) | same |

Reading:
* CD from the surrogate is within **~0.2 nm** of the optics model at 4 nm pixels (sub-pixel), with
  calibrated uncertainty and perfect flagging of unseen pattern types.
* The hard physics layer costs nothing and helps slightly. More importantly, it guarantees the output is a
  physically realisable image. That is the MW "stay on the physical manifold" idea, enforced exactly.
* The speed-up is only **9×** because the forward model here is a cheap scalar FFT model (21 ms). Against
  rigorous EUV solvers (RCWA/FDTD, seconds to minutes per clip) the same surrogate would be orders of magnitude
  faster, but that has not been measured here and is not claimed.
* The surrogate is trained with `likelihood="mse"`: the forward model is deterministic, so uncertainty comes
  from ensemble disagreement, not from a learned noise term.

### 4.3 Beyond 50 qubits: quantum magnets (use cases 3 and 4)

100-200-qubit **quench dynamics** and **ground states** of interacting spin chains on the MPS engine
(`mwqc.dynamics`: TEBD in real and imaginary time), checked against the exact free-fermion solution at any N
and against dense diagonalisation at N = 12. Verified so far: all 100 sites × all times within 1e-4 of exact
(dynamics, N = 100); critical-Ising ground energy at N = 100 within 5.6e-7 (relative 4e-9).
Full details, limits and run commands: **[USE_CASES.md](USE_CASES.md)**.

### 4.4 Horizon thermality from vacuum entanglement (`usecases/horizon_thermality/`)

The vacuum of a quantum field, restricted to one side of a boundary, is a **thermal state**
(Bisognano-Wichmann theorem / Unruh effect, the flat-space counterpart of Hawking radiation), with local
temperature T(d) = v/(2πd) at distance d from the boundary. Input: only the Hamiltonian of the critical
transverse-field Ising chain (free Majorana field, c = ½, v = 2). Nothing thermal goes in.

| check | result |
|---|---|
| local inverse temperature β(d), N = 40, 60-digit arithmetic | d = 0.5 / 1 / 2 / 5: **1.5705 / 3.1395 / 6.2672 / 15.459** vs Unruh 2πd/v 1.5708 / 3.1416 / 6.2832 / 15.708; within **0.4 %** of finite-size CFT for d ≤ 5 |
| entanglement entropy at every cut, N = 200 | central charge **c = 0.5135** vs exact ½ |
| the same vacuum on the mwqc MPS engine, N = 100 | entropy at all 99 cuts within **1.9×10⁻³ bits** of exact; Schmidt spectrum within 6×10⁻⁴ |

This is quantum field theory on a fixed background (spacetime is not dynamical here). Run:
`python3 usecases/horizon_thermality/horizon_entanglement.py` (~15 min; `--quick` ~3 min).

---

## 5. The Qiskit-style API: what a sparse Hilbert space engine takes from it, and coverage

### 5.1 The MW position, and why some of Qiskit does not apply

**`mwqc` speaks the Qiskit circuit API so that existing circuits and books run on it. It is a sparse Hilbert space engine, so it will never be a full quantum computer, and the parts of Qiskit that exist for dense Hilbert space and hardware are outside its scope by design.** The scope notes are in [docs/](docs/).

MW does not encode chemistry onto qubits and does not target quantum hardware. Its position
(see `QUESTION_FEYNMAN.md` in MW_Geometric_Intelligence) is that physically realisable systems
live in a **sparse corner of Hilbert space**, which classical computation can reach directly.
In `mwqc` that statement is made *measurable*: "sparse" = small MPS bond dimension χ / low
entanglement entropy, reported with every run (§3.2, §3.3). Where χ stays small, MW computes the
state on a CPU. Where it does not (random deep circuits; Shor and Grover are outside scope by design, §0.5), MW says so.

So the Qiskit stack splits in two:

**Not applicable by design (excluded from the score):** IBM Runtime and hardware access, the transpiler
(hardware layout, routing, basis translation), error mitigation and suppression, noise models and pulse
control (these only emulate imperfect hardware), and **qubit-encoded chemistry (Qiskit Nature) as a
production route**. In MW, chemistry is done by Bayesian surrogates on DFT data (§4.1a). The Jordan-Wigner/VQE
module (`mwqc.chem`) is kept only as a *validation reference*: it proves the toolkit reproduces the
qubit route exactly (8/8 within chemical accuracy) without depending on it.

### 5.2 Coverage of the applicable part

"Covered" means implemented **and** tested against Qiskit or an exact answer. The percentages are
judgement calls on feature surface, stated so they can be argued with.

| Applicable Qiskit component | What `mwqc` has (tested) | Main gaps | Coverage |
|---|---|---|---|
| Circuit building (`QuantumCircuit`, registers, gates) | 24 named gates + k-qubit unitaries, registers, `ccx/mcx/cry/ch`, `append` of sub-circuits and controlled gates, `initialize`, end-of-circuit `measure`, Qiskit round-trip | `Parameter` objects, control flow, mid-circuit measure/reset, QASM | ~60 % |
| Legacy API used by books/tutorials (`execute`, `Aer.get_backend`, `get_counts`, ...) | full set used by Zickert's PyQML Vol. 1 (**[buy the books]**); validated program-by-program against Qiskit + Aer (§5.6) | `c_if`, reset | ~85 % |
| Primitives V2 (Estimator, Sampler) | `run([(circuit, observables)])` → `.data.evs/.stds`, counts | parameter broadcasting, precision targets | ~60 % |
| Pure-state simulators (Aer statevector / MPS / unitary) | statevector, **MPS** (same algorithm class as Aer's, with an error bound), unitary, χ=1 Bloch | GPU, C++ speed (Aer MPS is 2.8-4.6× faster, §3.3) | ~70 % |
| `quantum_info` (relevant part) | Statevector, SparsePauliOp-like `PauliSum`, reduced states, bipartite entropy, overlaps, 2-site expectations | DensityMatrix, Operator algebra, Clifford | ~35 % |
| `circuit.library` (relevant part) | QFT (+ LNN form), GHZ, ZZ feature map, RY-CX n-local, Trotter steps for Ising/Heisenberg chains | most n-local variants, arithmetic, evolution gates for arbitrary Hamiltonians | ~30 % |
| qiskit-machine-learning | `QuantumKernelClassifier` (≈ QSVC), `QuantumFeatureMap`, scikit-learn API (§5.5) | VQC/QNN, TorchConnector | ~40 % |
| Algorithms (time evolution, ground states) | TEBD real- and imaginary-time evolution on MPS (§4.3) | QPE, amplitude estimation, VarQTE | ~30 % |

**Overall: ≈ 50 % of the Qiskit surface that applies to MW** (unweighted mean of the eight rows),
and ≈ 85 % of what an existing textbook QML codebase actually calls. Across *all* of Qiskit, including
the excluded hardware parts, it would be ≈ 20 %. That figure is not meaningful for MW and is given only
for completeness.

### 5.3 What the sparse-space route adds

| Capability | MW / `mwqc` (measured here) | Dense-space simulators / quantum hardware |
|---|---|---|
| **Live inference** on a physics question | KS eigenvalues **0.2 ms** vs ~40 s PySCF (~10⁵×); EUV aerial image + CD **2.2 ms** | hardware: queue + thousands of shots per job (seconds to hours); simulators: full re-simulation per query |
| **Uncertainty you can trust** | stated σ checked on held-out data: **93 %** (KS) and **94 %** (litho) inside ±2σ after calibration | shot-noise std only; hardware error is device noise, not a calibrated predictive σ |
| **"Is this input outside what I know?"** | epistemic-σ novelty detection, AUROC **1.000** on unseen mask families | no equivalent |
| **Error bar on every simulated expectation** | MPS truncation bound returned in `stds`; tracked fidelity matched true fidelity at n = 20 | Aer exposes truncation only in logs |
| **Runs where the data is** | CPU only, no cloud, no cryogenics; 1000-qubit low-entanglement circuits in MB of RAM | hardware: dilution refrigerators, cloud access |
| **Physics constraints as hard guarantees** | band-limited optics layer: predictions *cannot* violate the 2NA/λ spectrum (out-of-band power 10⁻¹⁵) | n/a |

### 5.4 State of quantum hardware, as of November 2026 (sourced, so it cannot be dismissed)

> **NO QUANTUM COMPUTER HAS YET PRODUCED A USEFUL CHEMISTRY OR MATERIALS RESULT THAT CLASSICAL
> METHODS CANNOT MATCH.**
>
> **IBM'S 127-QUBIT "UTILITY" EXPERIMENT (KIM ET AL., NATURE 618, 500, 2023) WAS REPRODUCED ON
> CLASSICAL COMPUTERS WITHIN WEEKS USING TENSOR NETWORKS AND PAULI PROPAGATION (TINDALL ET AL., PRX
> QUANTUM 2024; BEGUŠIĆ & CHAN, SCI. ADV. 2024): THE SAME FAMILY OF METHOD AS `mwqc`'S MPS.**
>
> **FAULT-TOLERANT MACHINES ARE ON VENDOR ROADMAPS FOR ~2029 AND LATER, NOT AVAILABLE NOW.**

To be precise about what hardware *has* done: it has run circuits on 50-150 physical qubits (Google
Sycamore 53 qubits in 2019; IBM Eagle 127 in 2023; Google Willow 105 in 2024, with error correction
improving as the code grows). What it has not done is beat classical methods on a problem someone
needed solved. That gap is MW's opening, and it should be argued with the sourced facts above.

### 5.5 scikit-learn API (adoption path for developers)

```python
from mwqc.sklearn_api import MWSurrogateRegressor, QuantumKernelClassifier, QuantumFeatureMap
reg = MWSurrogateRegressor(n_members=5).fit(X, y);  mu, sd = reg.predict(X_new, return_std=True)
clf = QuantumKernelClassifier(reps=2, C=5).fit(X, y)          # works in GridSearchCV / Pipeline
pipe = make_pipeline(QuantumFeatureMap(), LogisticRegression())
```

Honest numbers (two-moons, 80 points, 3-fold CV): RBF-SVC 0.975; quantum kernel 0.926 (ZZ map) and 0.963
without entanglement. `QuantumFeatureMap` + logistic regression 0.85 = logistic regression on raw features.
The kernels run on MPS beyond 20 features (statevector == MPS kernel to 1e-10, tested), so 50-200-feature
quantum kernels fit on a laptop. Whether they *help* is an empirical question per dataset.

### 5.6 PyQML (Zickert, *Hands-On Quantum Machine Learning with Python*, Vols. 1 and 2) on mwqc

**[We recommend you buy Dr. Zickert's PyQML books for Quantum ML learning.]**

**Step-by-step guide for both volumes, with an introduction to the books and where MW fits:
[README_FRANK_ZICKERT_PYQML.md](README_FRANK_ZICKERT_PYQML.md).** The summary below is kept for reference.

The book's code uses the pre-1.0 Qiskit API (`execute`, `Aer.get_backend`, `qc.i`), which today's Qiskit has
removed, so the original notebooks no longer run on Qiskit 2.x either. `mwqc.qiskit_compat` provides that API.
Porting is one import line. Validation runs the *same* source on both stacks (`pyqml_port/legacy_qiskit.py`
restores the old API on Qiskit 2.4 + Aer 0.17):

| book technique (chapter) | agreement Qiskit+Aer vs mwqc |
|---|---|
| amplitude initialisation (2-3) | 1 − F = 0 |
| measured superposition, 4,000 shots (5) | TVD 0.015 (shot noise) |
| unitary simulator (6) | max \|ΔU\| 1.4e-16 |
| registers + Toffoli oracle with ancillas (6-8) | TVD 0.006 |
| quantum Bayesian network, sampled (9-10) | TVD 0.004 |
| quantum Bayesian network, exact | 1 − F ≈ 1e-15; P(survive) 0.3946 = classical Bayes formula 0.3946 |
| Grover amplification with `mcx` + `ZGate().control` (13), a small toy check of the circuit API | 1 − F = 1.7e-14; P(marked) 0.9966 on both |
| phase kickback (11) | 1 − F = 4e-16 |

#### How to run Zickert's book code on mwqc: Volume 1

The book's repository has no license file, so its notebooks are not copied into this repo. You clone it
yourself, and `pyqml_port/port_book.py` rewrites the import lines.

**1. Install.** mwqc alone is enough to run the ported notebooks. Qiskit + Aer are needed only for step 4,
the side-by-side check.

```bash
cd ~/Quantum_Compute_MW
pip install -r requirements.txt matplotlib jupyterlab
pip install "qiskit>=2.0" "qiskit-aer>=0.17"        # optional: only for --validate
```

**2. Get the book's notebooks.**

```bash
git clone https://github.com/quantum-machine-learning/Hands-On-Quantum-Machine-Learning-With-Python-Vol-1 book_vol1
```

**3. Port them to mwqc and open them.**

```bash
python3 pyqml_port/port_book.py --book book_vol1 --out pyqml_port/ported
jupyter lab pyqml_port/ported
```

Each chapter notebook is rewritten in place of its imports only:

```python
from qiskit import QuantumCircuit, Aer, execute        ->  from mwqc.qiskit_compat import QuantumCircuit, Aer, execute
from qiskit.visualization import plot_histogram        ->  from mwqc.qiskit_compat import plot_histogram
from qiskit.circuit.library import ZGate               ->  from mwqc.qiskit_compat import ZGate
```

A first cell adds the repo to `sys.path`, so the notebooks run from any directory. Run them top to bottom as in
the book; `Aer.get_backend("statevector_simulator" | "qasm_simulator" | "unitary_simulator")`, `execute(...)`,
`get_counts()`, `get_statevector()` and `plot_histogram` behave as the book describes. QuTiP Bloch-sphere
renderings are skipped (`plot_bloch_multivector` is available instead).

**4. Check every chapter against IBM's stack (optional).**

```bash
python3 pyqml_port/port_book.py --book book_vol1 --validate                 # all chapters
python3 pyqml_port/port_book.py --book book_vol1 --validate --chapters 2,5,13
```

Each chapter runs twice from the same source: on Qiskit 2.x + Aer (through `pyqml_port/legacy_qiskit.py`,
which restores the pre-1.0 `execute`/`Aer` API) and on mwqc. Every `execute()` call is compared one-to-one:
statevector fidelity, unitary difference, exact probabilities, and total-variation distance for sampled counts
(0.01-0.05 is shot noise). One line per chapter is printed; full results go to `results/pyqml_validation_<book folder>.json`.

#### Volume 2 (*Combinatorial Optimization*)

Vol. 2's notebooks come in three kinds, and they run in two environments:

| notebooks | what they use | runs on |
|---|---|---|
| `v2_c_05` observable, `v2_d_01` decomposition, `v2_d_02` variational, `v2_d_03` ansatz, `v2_d_05` optimizer, `v2_f_02` adjacency, `v2_f_03` solving Ising | hand-built circuits with `execute` / `Aer`, as in Vol. 1 | **mwqc** (ported) |
| `v2_h_01` QAOA, first half: `rzz` problem circuit, `rx` mixer, `Parameter`, COBYLA loop | hand-built QAOA | **mwqc** (ported) |
| `v2_b_01` pandemic, `v2_b_03` classical | pandas + networkx only | mwqc env (no quantum calls) |
| `v2_f_07` Qiskit, `v2_h_01` second half, `v2_h_03` weighted max-cut, `v2_m_01` applications | Qiskit's own `VQE` / `QAOA`, `QuantumInstance`, `qiskit_optimization`, IBMQ, noise models, mitiq | **legacy-Qiskit env** (unchanged) |

The last row uses parts of Qiskit that were removed in Qiskit 1.0 (`qiskit.algorithms`, `qiskit.utils.QuantumInstance`),
so it needs Qiskit as it was when the book came out. `pyqml_port/requirements-legacy-qiskit.txt` pins that
stack (Qiskit 0.41 / Terra 0.23.1 / Aer 0.11.2, qiskit-optimization 0.5.0); it was installed and checked:
Qiskit's QAOA and VQE both find the optimal max cut on a test graph.

**1. Clone the book.** The `data/` folder (Marvel hero network, 22 MB) comes with it.

```bash
cd ~/Quantum_Compute_MW
git clone https://github.com/quantum-machine-learning/Hands-On-Quantum-Machine-Learning-With-Python-Vol2 book_vol2
pip install networkx pandas matplotlib jupyterlab     # in the mwqc environment
```

**2. Hand-built chapters on mwqc.**

```bash
python3 pyqml_port/port_book.py --book book_vol2 --out pyqml_port/ported_vol2
jupyter lab pyqml_port/ported_vol2
```

The porter prints which notebooks contain cells for the legacy env. Those cells are left unchanged and start with
`# [mwqc port] needs Qiskit's pre-1.0 algorithm stack`. In `v2_h_01_qaoa`, run on mwqc up to the hand-built
QAOA result; the cells from the hero-network Max-Cut onward belong to step 3. `data/` is linked into the ported
folder, so `./data/hero-network.csv` resolves.

Symbolic angles work as in the book: `Parameter("gamma")` in `rzz` / `rx` / `ry` / `rz` / controlled rotations, `draw()`,
`decompose()`, and `qc.assign_parameters({gamma: 0.8})` before `execute` (an unbound circuit raises a clear error).

**3. Qiskit-algorithm chapters in the legacy env** (a separate virtual environment, Python 3.10 or 3.11):

```bash
python3.10 -m venv ~/venvs/pyqml_legacy
source ~/venvs/pyqml_legacy/bin/activate
pip install -r pyqml_port/requirements-legacy-qiskit.txt
python -m ipykernel install --user --name pyqml_legacy --display-name "PyQML legacy Qiskit 0.41"
jupyter lab book_vol2          # open v2_f_07, v2_h_01 (second half), v2_h_03, v2_m_01; kernel "PyQML legacy Qiskit 0.41"
deactivate
```

The original notebooks run there unchanged. In `v2_m_01`, the cells that call `IBMQ.load_account()` need an
IBM Quantum account, and the IBMQ provider of that era connects to an IBM service that has since been retired;
the simulator and noise-model cells run locally.

**4. Check the mwqc chapters against IBM's stack (optional, mwqc env with Qiskit 2.x + Aer installed).**

```bash
python3 pyqml_port/port_book.py --book book_vol2 --validate
python3 pyqml_port/port_book.py --book book_vol2 --validate --chapters d_01,f_03,qaoa
```

`--chapters` takes any part of a Vol. 2 file name. Legacy-env cells are skipped on both stacks and counted in
the output (`[n legacy-env cells skipped]`). Cells after them that use their results fail the same way on both
stacks and are listed as errors. Results go to `results/pyqml_validation_book_vol2.json`.

#### Your own book-style code

Change the import line to `from mwqc.qiskit_compat import ...` and leave the
rest unchanged. `python3 pyqml_port/bookstyle_examples.py` runs the eight programs in the table above on both
stacks (~3 s) as a quick check of an installation. Sampled-count TVDs vary run to run at the 0.01-0.02 level (shot noise).

**Where Qiskit is simply better:** breadth, C++ performance, noise models, hardware access, community,
maintenance. `mwqc` is ~2,500 lines of Python.

---

## 6. Open issues in this repo

1. MPS is pure Python/numpy: ~200 µs per two-qubit gate at small χ. qiskit-aer's C++ MPS is the
   performance reference; port the gate kernel to C/numba if speed matters.
2. Long-range gates are routed with SWAP chains (O(distance)). Fine for LNN-friendly circuits; slow
   for all-to-all connectivity. MPO-based long-range gates are not implemented.
3. No noise models or density matrices (Aer has both).
4. UCCSD-VQE runs on the dense statevector in the particle sector, so ≤ ~16 qubits. VQE over MPS
   (DMRG-style) is the natural next step and would reuse `MPSState`.
5. KS surrogate: cluster proxy, not periodic LiFePO₄; valid only inside the sampled ±0.08 Å
   displacement range; 200 training points. The PBE0/def2-SVP set (25 points) is too small.
6. Lithography: scalar Kirchhoff thin-mask optics, no mask-3D effects, no polarisation, threshold resist.
   Training on RCWA/FDTD output is required before any claim about real EUV.
7. Qiskit interop is circuit-level only (no `BaseEstimatorV2` subclassing, no Parameter binding).
8. Uncertainty calibration uses a single validation split. Conformal prediction would give guarantees.

---

## 7. Suggested next steps

1. **DMRG / MPS-VQE for chemistry** on top of `MPSState`. This is the legitimate route to
   "many-qubit chemistry on a laptop" (LiH → N₂ → small transition-metal clusters at χ ≈ 100-1000).
2. **Periodic DFT data** (Quantum ESPRESSO/GPAW, free) for real LiFePO₄ and MXene cells, then
   `MWSurrogate` + `ood_score` as an active-learning loop ("call DFT only when σ is large").
3. **RCWA ground truth** for lithography (open-source RCWA such as S4 / `rcwa`). The surrogate code is unchanged.
4. Numba/C kernel for `_apply_adjacent`, then re-benchmark against qiskit-aer MPS.

---

## 8. Provenance

| Source | Used for |
|---|---|
| `~/SOLVE_QUANTUM/mw_quantum/` | API shape; Bloch / fibre-bundle idea → `BlochState` / `MPSState` |
| `~/FULL_REVIEW/Potential_use/physics_math/MW_Framework/` | Bayesian-manifold pattern → `MWSurrogate` |
| `~/SOLVE_QUANTUM/Kohn_Sham_ScreenApproach/` PySCF caches | Kohn-Sham use case data |
| `~/SOLVE_QUANTUM/LITHOGRAPHY_1/` | lithography use case (forward model rewritten) |

References: Vidal, PRL 91, 147902 (2003) · White, PRL 69, 2863 (1992) · Fowler, Devitt & Hollenberg,
Quantum Inf. Comput. 4, 237 (2004) · Nielsen & Chuang, *Quantum Computation and Quantum Information*, §5.1 ·
Lakshminarayanan et al., deep ensembles, NeurIPS 2017.

## Licence

Apache License 2.0 (see `LICENSE`). Copyright 2026 Bayesian Cybersecurity Pvt Ltd, Rahul Modak and Dr. Rahul Walawalkar. Research code: results, not guarantees.
