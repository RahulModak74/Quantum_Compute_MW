# AGENT.md — Quantum_Compute_MW

*For AI coding agents. Humans: see [README.md](README.md).*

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
