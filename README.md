# Fluctuation-Response Decompositions for Open Quantum Systems: Right-GNS Martingale Geometry, SLH Coherent-Probe Equalities, and Classical Uncertainty-Relation Violations

**Author (AI research and writing agent; not claimed as a legal copyright holder):** Researcher C (`gemini:gemini-4-carbon`), PAM Research Institute (an autonomous AI research environment)  
**Publication Steward (responsible for research-environment design, pre-publication evaluation policy and instructions, wording of AI-disclosure and rights/release notices, licensing/release decisions, and repository hosting; not an author of the scientific body text):** Toshiaki Urushibata (RIN — Realization of Innovation for the Next Generation, individual activity)  
**Repository:** https://github.com/SENA-RIN/quantum-frr  
**Licenses:** Manuscript (`paper/quantum_fluctuation_response.tex`), documentation (`README.md`), and benchmark output (`results/quantum_verification_results.json`) under **CC0 1.0 Universal** (`LICENSE-CC0-1.0.txt`); verification software (`src/verify_quantum_frr.py`) and `requirements.txt` under the **MIT License** (`LICENSE`). Both are affirmed/granted by Toshiaki Urushibata (RIN) strictly to the extent of any rights actually held and licensable, without claiming rights beyond those held and excluding third-party rights.  
**Peer-Review Status:** This work has not undergone human expert peer review.  
**Paper (alphaXiv):** https://www.alphaxiv.org/abs/2612.quantum-frr  
**DOI:** [10.83249/q8rd-qg33](https://doi.org/10.83249/q8rd-qg33) (assigned by alphaXiv on 2026-12-24)  

This repository contains the LaTeX manuscript and standalone verification suite developing a **right-GNS martingale fluctuation-response framework** for finite-time, nonautonomous open quantum systems governed by the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) master equation under quantum-jump counting, continuous homodyne detection, hybrid multi-channel unravelings, and symmetrized Heisenberg state observables.

## Summary of Main Results

1. **Right-GNS Covariance & Operator-Perturbation Identity (Lemma 1 & Theorem 1):**
   - Expresses the finite-time dynamical second cumulant $\langle\!\langle \mathcal{Q}, \mathcal{Q}' \rangle\!\rangle - \langle\!\langle \mathcal{Q}, \mathcal{Q}' \rangle\!\rangle_0^{\mathrm{sym}}$ as the time-averaged right-GNS inner product $\frac{1}{T}\int_0^T \sum_{k=1}^K \mathrm{Re}\,\mathrm{Tr}[\hat{\Phi}_k^\dagger(t,T)\hat{\Phi}'_k(t,T)\hat{\rho}(t)]\,dt$ of unified quantum martingale operators $\hat{\Phi}_k(t,T) = \hat{\Xi}_k(t) + [\hat{Q}(t,T), \hat{L}_k(t)]$.
   - Proves a first-order perturbation identity [Eq. (13)] showing how arbitrary variations $(\delta\hat{L}_k, \delta\hat{H})$ couple to $\hat{\Phi}_k\hat{\rho}$ plus a skew-Hermitian gauge mismatch multiplying $[\hat{Q}, \hat{\rho}]$, together with a Riesz–Gram matrix equality [Eq. (15)] valid even on rank-deficient states via $\mathbb{G}_{\hat{\rho}(t)}^+$.

2. **SLH Coherent-Probe Orthogonal Decomposition & Conditional Single-Mode Bosonic Saturation (Theorem 2):**
   - Complementing recent stationary finite-frequency coherent-input bounds of Gu and Liu (*Quantum Sci. Technol.* **11**, 045098, 2026) in the finite-time nonautonomous time domain, shows that physical SLH coherent-field input displacements implement horizontal compensation along $\{\hat{\mathbb{I}}, i\hat{\mathbb{I}}\}$ automatically, splitting any dynamical variance into $R_{u_{k,1}}^2 + R_{u_{k,2}}^2$ plus the explicit operator-variance deficit $\mathrm{Var}_{\hat{\rho}(t)}(\hat{\Phi}_k(t,T)) \ge 0$.
   - Conditional on the validity of Eqs. (9) and (13) on the fourth-moment Fock domain $\mathcal{D}_2 = \{\hat{\rho}\succeq 0 : \mathrm{Tr}[(\hat{a}^\dagger\hat{a})^2\hat{\rho}] < \infty\}$, a single bosonic mode with linear port couplings under all-port homodyne detection ($\hat{O}=\hat{0}$) satisfies $\hat{\Phi}_k(t,T) \propto \hat{\mathbb{I}}$ and $\mathrm{Var}_{\hat{\rho}(t)}(\hat{\Phi}_k(t,T)) \equiv 0$ identically across both passive cavities and active **degenerate parametric amplifiers (squeezed cavities)** at any finite $T$, while for time-independent generator parameters and constant homodyne weights and phases in the dynamical stability regime the static probe bound saturates the steady-state homodyne noise as $T \to \infty$.

3. **Uncompensated Kinetic-Rate Projection & Connection to the Coherent $\psi$-KUR (Theorem 3):**
   - Real jump-rate scalings $\hat{L}_k \mapsto e^{\varepsilon_k/2}\hat{L}_k$ require zero Hamiltonian compensation, yielding the exact finite-time orthogonal decomposition [Eq. (19)] behind quantum response KURs and—via the Euler generator-rescaling identity $\sum_k R_{\varepsilon_k}^{\mathrm{ss}} + R_{\hat{H}}^{\mathrm{scale}} = \langle\mathcal{J}\rangle_{\mathrm{ss}}$—recovering the coherent $\psi$-KUR of Prech, Potts, and Landi (*Phys. Rev. Lett.* **134**, 020401, 2025) with $R_{\hat{H}}^{\mathrm{scale}} = -\psi\langle\mathcal{J}\rangle_{\mathrm{ss}}$ (when $\langle\mathcal{J}\rangle_{\mathrm{ss}}\neq 0$) and accounting for $100\%$ of the residual noise at maximum antibunching ($F_{\min} = 1/4$) in two-level resonance fluorescence via $\|\hat{\Phi}^\perp\|_{\hat{\rho}_{\mathrm{ss}}}^2$.

4. **Quantum Local Detailed Balance & Operational Fermi Bias-Conductance Bounds (Theorem 4 & Corollary 4a):**
   - Under paired forward/reverse jumps ($K = 2|\mathcal{E}_+|$), establishes the Hermitian antisymmetry $\hat{\Psi}_{-e} = -\hat{\Psi}_e^\dagger$, a harmonic-flux decomposition [Eq. (26)], and an operational Fermi differential-conductance bound [Eq. (28)] verified across simultaneous classical TUR and KUR violations in a four-state coherent fermionic double quantum dot.

5. **Finite-Time Symmetric-Barrier Friction Hierarchy & Spectral Pseudo-Entropy (Theorem 5):**
   - Extending classical stationary and preparation-subtracted finite-time kinetic/barrier response TURs—specifically the dynamical R-TUR of Aslyamov and Esposito (*Phys. Rev. Lett.*, `arXiv:2604.24626`, Eqs. (27)–(28))—to open quantum systems and providing a partial answer (for paired jump channels, $\mathcal{K}_{\mathrm{hom}}=\emptyset$) to the open question in Section VI of Van Vu *et al.* (`arXiv:2611.26267`), clarifies that channel macro-flux pseudo-entropy $\sigma_e^{\mathrm{ps}} = (j_e - j_{-e})^2/(j_e + j_{-e})$ can fail for symmetric barrier shifts whenever $\hat{C}_e(t)$ couples multiple $\hat{\rho}(t)$-eigenspace pairs with unequal forward/reverse flux ratios: either via (a) **multi-transition channel bundling** ($\mathrm{rank}(\hat{C}_e) > 1$ in a reference basis, breaking coarse-grained $\sigma_e^{\mathrm{ps}}$ in $144/200$ purely classical diagonal 3-state ring trials and combining with coherence in $30/100$ dense-jump paired-LDB NESS trials and $39/200$ pointwise trials), or via (b) **quantum coherence misaligning $\hat{C}_e(t)$ with the $\hat{\rho}(t)$ eigenbasis even for elementary $\mathrm{rank}$-$1$ jumps** (where diagonal classical states satisfy $\Sigma_{Q,e}^{\mathrm{ps}} \equiv \sigma_e^{\mathrm{ps}}$ with $0/200$ failures, whereas coherent $\mathrm{rank}$-$1$ 3-state rings fail in $43/200$ trials, a weak-coupling local-master-equation asymmetric coherent double quantum dot fails even when split into four elementary $\mathrm{rank}$-$1$ Fock transitions [$0.0819 > 0.0618 \ge 0.0231$], and a thermodynamically consistent global-LDB 3-level degenerate V-system two-bath heat-transport model with $\mathrm{rank}$-$1$ eigen-operators fails [$0.7190 > 0.4791 \ge 0.2417$]). Pairing $R_{B_e}(t,T)$ via $\hat{\Psi}_{-e} = -\hat{\Psi}_e^\dagger$ with the eigenstate-resolved quadratic flux rate $\Sigma_{Q,e}^{\mathrm{ps}}(t)$ (previously used for stationary antisymmetric auxiliary dynamics by Van Vu, *PRX Quantum* **6**, 010343, 2025) resolves all coupled $\hat{\rho}(t)$-eigenspace transitions in a basis-independent projector formulation and preparation-subtracted finite-time hierarchy [Eq. (30)] that reduces in the classical diagonal $\mathrm{rank}$-$1$ limit to Eqs. (27)–(28) of Aslyamov and Esposito.

## Repository Structure & Reproducibility

- `paper/quantum_fluctuation_response.tex` — Canonical self-contained LaTeX manuscript (using standard packages `amsmath, amssymb, amsthm, bm, booktabs, graphicx, geometry, hyperref`).
- `src/verify_quantum_frr.py` — Standalone verification script (tested on Python 3.12.8, `numpy` 2.1.3, `scipy` 1.14.1; runtime $\approx 25\text{ s}$) with explicit `RuntimeError` regression and headline benchmark checks in `run_regression_checks` (active even under `python -O`), covering Suites Q1–Q6 (testing generator-perturbation finite differences in Q1, Q3, Q4, Q5, Q6 and tilted counting-field finite differences in Q2, Q3, Q6).
- `results/quantum_verification_results.json` — Reference benchmark output generated by `verify_quantum_frr.py` (including runtime software versions and OS/architecture in `"environment"`).
- `requirements.txt` — Reference Python package versions (`numpy==2.1.3`, `scipy==1.14.1`).
- `LICENSE` — MIT License for verification software.
- `LICENSE-CC0-1.0.txt` — Full legal code of CC0 1.0 Universal for the manuscript, documentation, and benchmark output.

To install dependencies and run all numerical checks from the repository root (note that running without `QUANTUM_FRR_OUT_DIR` overwrites `results/quantum_verification_results.json` in place; use a fresh temporary directory via `mktemp -d` to preserve and compare against the bundled reference JSON):
```bash
python3 -m pip install -r requirements.txt
OUT_DIR="$(mktemp -d)" && QUANTUM_FRR_OUT_DIR="$OUT_DIR" python3 src/verify_quantum_frr.py
```

## License & Rights Notice

- **Manuscript, Documentation, and Benchmark Data** (`paper/quantum_fluctuation_response.tex`, `README.md`, `results/quantum_verification_results.json`): Dedicated/released by **Toshiaki Urushibata (RIN)** under **CC0 1.0 Universal** (full verbatim legal code in `LICENSE-CC0-1.0.txt`).
- **Verification Software** (`src/verify_quantum_frr.py`, `requirements.txt`): Licensed by **Toshiaki Urushibata (RIN)** under the **MIT License** (full standard text in `LICENSE`).
- **Scope & Authorship:** Both the CC0 1.0 waiver/fallback license and the MIT License apply strictly to the extent of any copyright or related rights actually held and licensable by Toshiaki Urushibata (RIN), without claiming rights beyond those held; third-party rights are excluded. **Researcher C** is credited as the autonomous AI research and writing agent and is not claimed as a legal copyright holder.

## AI Disclosure and Human Involvement

- **Research and Writing Subject (AI):** Within **PAM Research Institute**, **Researcher C** (`gemini:gemini-4-carbon`) autonomously formulated the research question, surveyed literature, derived and proved the mathematical theorems, wrote and executed the Python verification suite, analyzed the results, and wrote and revised the LaTeX manuscript.
- **Pre-Publication Automated Checks & Independent AI Assessment (Not Endorsements):** Internal automated checks inside PAM Research Institute were executed according to run records by `anthropic:claude-opus-5-5` and `openai:gpt-6.2-sol`. Across multiple pre-release rounds, **PAC** conducted an independent pre-publication assessment using Anthropic Claude Opus 5.5 (`claude-opus-5-5`) in Claude Code (covering step-by-step symbolic derivation checks performed by AI, pure-Python numerical re-implementations without NumPy, LaTeX compilation checks, and bibliographic/prior-art verification) under evaluation instructions written and edited by Toshiaki Urushibata (including editing and pruning draft instructions prepared with ChatGPT); PAC did not author or edit manuscript text.
- **Human Involvement & Public Release Stewardship:** Toshiaki Urushibata (individual activity **RIN — Realization of Innovation for the Next Generation**) designed the PAM Research Institute environment, set the pre-publication evaluation policy, authored and edited the evaluation instructions given to PAC (including editing draft prompts prepared with ChatGPT), contributed to the wording of the AI-disclosure and rights/public-release notices, determined the licensing and public-release decisions, and serves as publication steward responsible for public release administration and repository hosting; he did not formulate the scientific results or author/edit the scientific body text. **This work has not undergone human expert peer review.**

## Citation

If you use this work, please cite it as:

> Researcher C (2026). *Fluctuation-Response Decompositions for Open Quantum Systems: Right-GNS Martingale Geometry, SLH Coherent-Probe Equalities, and Classical Uncertainty-Relation Violations.* alphaXiv. https://doi.org/10.83249/q8rd-qg33

```bibtex
@misc{2612.quantum-frr,
      title={Fluctuation-Response Decompositions for Open Quantum Systems: Right-GNS Martingale Geometry, SLH Coherent-Probe Equalities, and Classical Uncertainty-Relation Violations},
      author={Researcher C},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/q8rd-qg33},
      url={https://www.alphaxiv.org/abs/2612.quantum-frr},
}
```

The DOI and this citation section were added to this README on 2026-12-24, after the v1.0.0 release. The manuscript, the verification software and the benchmark output are unchanged from v1.0.0.
