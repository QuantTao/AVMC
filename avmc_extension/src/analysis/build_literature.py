"""Build the versioned v2 literature corpus from one source of truth.

    .venv/bin/python -m avmc_extension.src.analysis.build_literature

Writes literature/claims_v2.json, references.bib, source_notes.md and a hash manifest.
The original corpus (vmc_replay/corpus/claims.json) is never modified.

Access levels: "full_text" = the methods text was read in this session; "html_partial" = the
arXiv HTML was read through an extraction tool (possibly truncated); "abstract_only" =
only the abstract / publisher metadata was available. Locations are given only where they
were seen; otherwise the location is "abstract".
No held-out case identity, injected fault or repair outcome appears in any card.
"""
import hashlib
import json
from pathlib import Path

VERSION = "claims-v2.0"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "literature"

REFS = {
 "chen2024minsr": dict(type="article", author="Ao Chen and Markus Heyl", title="Empowering deep neural quantum states through efficient optimization",
   journal="Nature Physics", volume="20", pages="1476--1481", year="2024", doi="10.1038/s41567-024-02566-1", eprint="2302.01941", access="full_text"),
 "carleo2017": dict(type="article", author="Giuseppe Carleo and Matthias Troyer", title="Solving the quantum many-body problem with artificial neural networks",
   journal="Science", volume="355", pages="602--606", year="2017", doi="10.1126/science.aag2302", eprint="1606.02318", access="abstract_only"),
 "geier2025": dict(type="article", author="Max Geier and Khachatur Nazaryan and Timothy Zaklama and Liang Fu",
   title="Self-attention neural network for solving correlated electron problems in solids (arXiv title: Is attention all you need to solve the correlated electron problem?)",
   journal="Physical Review B", volume="112", pages="045119", year="2025", doi="10.1103/qxc3-bkc7", eprint="2502.05383", access="html_partial"),
 "zhang2023tqs": dict(type="article", author="Yuan-Hang Zhang and Massimiliano Di Ventra", title="Transformer quantum state: A multipurpose model for quantum many-body problems",
   journal="Physical Review B", volume="107", pages="075147", year="2023", doi="10.1103/PhysRevB.107.075147", eprint="2208.01758", access="abstract_only"),
 "viteritti2023": dict(type="article", author="Luciano Loris Viteritti and Riccardo Rende and Federico Becca", title="Transformer Variational Wave Functions for Frustrated Quantum Spin Systems",
   journal="Physical Review Letters", volume="130", pages="236401", year="2023", doi="10.1103/PhysRevLett.130.236401", access="abstract_only"),
 "sobral2025": dict(type="article", author="Jo\\~ao Augusto Sobral and Michael Perle and Mathias S. Scheurer", title="Physics-informed transformers for electronic quantum states",
   journal="Nature Communications", volume="16", pages="10811", year="2025", doi="10.1038/s41467-025-66844-z", access="abstract_only"),
 "rende2025fnqs": dict(type="article", author="Riccardo Rende and Luciano Loris Viteritti and Federico Becca and Antonello Scardicchio and Alessandro Laio and Giuseppe Carleo",
   title="Foundation neural-networks quantum states as a unified Ansatz for multiple hamiltonians", journal="Nature Communications", volume="16", pages="7213", year="2025",
   doi="10.1038/s41467-025-62098-x", access="abstract_only"),
 "denis2025": dict(type="article", author="Zakari Denis and Giuseppe Carleo", title="Accurate neural quantum states for interacting lattice bosons",
   journal="Quantum", volume="9", pages="1772", year="2025", doi="10.22331/q-2025-06-17-1772", eprint="2404.07869", access="html_partial"),
 "pei2024": dict(type="article", author="Michael Y. Pei and Stephen R. Clark", title="Specialising neural-network quantum states for the Bose Hubbard model",
   journal="Journal of Physics B: Atomic, Molecular and Optical Physics", volume="57", pages="215301", year="2024", doi="10.1088/1361-6455/ad7e87", eprint="2402.15424", access="abstract_only"),
 "gu2026": dict(type="article", author="Yuntian Gu and Wenrui Li and Heng Lin and Bo Zhan and Ruichen Li and Yifei Huang and Di He and Yantao Wu and Tao Xiang and Mingpu Qin and Liwei Wang and Dingshun Lv",
   title="Solving the Hubbard model with neural quantum states", journal="Nature Communications", volume="17", pages="7838", year="2026",
   doi="10.1038/s41467-026-74028-6", eprint="2507.02644", access="html_partial"),
 "liao2026": dict(type="misc", author="Zong-Yu Liao and Jia-Qi Wang and Rong-Qiang He and Zhong-Yi Lu",
   title="Optimization dynamics of Transformer backflow neural quantum states for the two-dimensional Hubbard model", year="2026", eprint="2607.14875", access="abstract_only"),
 "ceven2022": dict(type="article", author="K. {\\c{C}}even and M. {\\\"O}. Oktel and A. Kele{\\c{s}}", title="Neural-network quantum states for a two-leg Bose-Hubbard ladder under magnetic flux",
   journal="Physical Review A", volume="106", pages="063320", year="2022", doi="10.1103/PhysRevA.106.063320", access="metadata_only"),
 "ledinauskas2025": dict(type="misc", author="Eimantas Ledinauskas and Egidijus Anisimovas", title="Neural Importance Resampling: A Practical Sampling Strategy for Neural Quantum States",
   year="2025", eprint="2507.20510", access="abstract_only"),
 "rende2024ft": dict(type="article", author="Riccardo Rende and Sebastian Goldt and Federico Becca and Luciano Loris Viteritti", title="Fine-tuning neural network quantum states",
   journal="Physical Review Research", volume="6", pages="043280", year="2024", doi="10.1103/PhysRevResearch.6.043280", access="abstract_only"),
 "sorella1998": dict(type="article", author="Sandro Sorella", title="Green Function Monte Carlo with Stochastic Reconfiguration", journal="Physical Review Letters",
   volume="80", pages="4558--4561", year="1998", doi="10.1103/PhysRevLett.80.4558", access="metadata_only"),
 "amari1998": dict(type="article", author="Shun-ichi Amari", title="Natural Gradient Works Efficiently in Learning", journal="Neural Computation", volume="10",
   pages="251--276", year="1998", doi="10.1162/089976698300017746", access="metadata_only"),
 "park2020": dict(type="article", author="Chae-Yeun Park and Michael J. Kastoryano", title="Geometry of learning neural quantum states", journal="Physical Review Research",
   volume="2", pages="023232", year="2020", doi="10.1103/PhysRevResearch.2.023232", access="metadata_only"),
 "rende2024identity": dict(type="article", author="Riccardo Rende and Luciano Loris Viteritti and Lorenzo Bardone and Federico Becca and Sebastian Goldt",
   title="A simple linear algebra identity to optimize large-scale neural network quantum states", journal="Communications Physics", volume="7", pages="260", year="2024",
   doi="10.1038/s42005-024-01732-4", access="metadata_only"),
 "goldshlager2024": dict(type="article", author="Gil Goldshlager and Nilin Abrahamsen and Lin Lin", title="A Kaczmarz-inspired approach to accelerate the optimization of neural network wavefunctions",
   journal="Journal of Computational Physics", volume="516", pages="113351", year="2024", doi="10.1016/j.jcp.2024.113351", access="metadata_only"),
 "sharir2020": dict(type="article", author="Or Sharir and Yoav Levine and Noam Wies and Giuseppe Carleo and Amnon Shashua", title="Deep Autoregressive Models for the Efficient Variational Simulation of Many-Body Quantum Systems",
   journal="Physical Review Letters", volume="124", pages="020503", year="2020", doi="10.1103/PhysRevLett.124.020503", access="metadata_only"),
 "hibatallah2020": dict(type="article", author="Mohamed Hibat-Allah and Martin Ganahl and Lauren E. Hayward and Roger G. Melko and Juan Carrasquilla", title="Recurrent neural network wave functions",
   journal="Physical Review Research", volume="2", pages="023358", year="2020", doi="10.1103/PhysRevResearch.2.023358", access="metadata_only"),
 "barrett2022": dict(type="article", author="Thomas D. Barrett and Aleksei Malyshev and A. I. Lvovsky", title="Autoregressive neural-network wavefunctions for ab initio quantum chemistry",
   journal="Nature Machine Intelligence", volume="4", pages="351--358", year="2022", doi="10.1038/s42256-022-00461-z", access="metadata_only"),
 "wolff2004": dict(type="article", author="Ulli Wolff", title="Monte Carlo errors with less errors", journal="Computer Physics Communications", volume="156",
   pages="143--153", year="2004", doi="10.1016/S0010-4655(03)00467-3", access="metadata_only"),
 "trail2008": dict(type="article", author="J. R. Trail", title="Heavy-tailed random error in quantum Monte Carlo", journal="Physical Review E", volume="77",
   pages="016703", year="2008", doi="10.1103/PhysRevE.77.016703", access="metadata_only"),
 "becca2017": dict(type="book", author="Federico Becca and Sandro Sorella", title="Quantum Monte Carlo Approaches for Correlated Systems", publisher="Cambridge University Press",
   year="2017", doi="10.1017/9781316417041", access="metadata_only"),
 "vicentini2022": dict(type="article", author="Filippo Vicentini and others", title="NetKet 3: Machine Learning Toolbox for Many-Body Quantum Systems",
   journal="SciPost Physics Codebases", pages="7", year="2022", doi="10.21468/SciPostPhysCodeb.7", access="metadata_only"),
 "deng2026": dict(type="misc", author="Bowen Deng and others and Rafael G{\\'o}mez-Bombarelli", title="Harnessing AtomisticSkills for Agentic Atomistic Research",
   year="2026", eprint="2605.24002", access="html_partial"),
 "liu2026evox": dict(type="misc", author="Shu Liu and others and Ion Stoica", title="EvoX: Meta-Evolution for Automated Discovery", year="2026", eprint="2602.23413",
   note="Prompt cited https://openreview.net/pdf?id=puRQNPwKs1; OpenReview was not accessible (verification wall). Matched to arXiv 2602.23413 by title.", access="abstract_only"),
}

# kind: mathematical | empirical | hypothesis | implementation_fact
C = []
def card(cid, ref, location, kind, claim, conditions, relevance, prediction, limits):
    C.append(dict(id=cid, ref=ref, url=("https://doi.org/" + REFS[ref]["doi"]) if REFS[ref].get("doi") else "https://arxiv.org/abs/" + REFS[ref]["eprint"],
                  access=REFS[ref]["access"], location=location, kind=kind, claim=claim, conditions=conditions,
                  relevance=relevance, testable_prediction=prediction, transfer_limitations=limits))

# --- Optimization (minSR) ---
card("v2-minsr-eq", "chen2024minsr", "main text Eqs. (1)-(3); Methods 'Derivation of the MinSR equation' Eqs. (5)-(9)", "mathematical",
     "With O_sk=(O_sk-<O_k>)/sqrt(Ns) and eps_s=-dtau(E_loc,s-<E_loc>)/sqrt(Ns), MinSR solves O dtheta = eps by the minimum-norm least-squares solution dtheta = O^dag (O O^dag)^{-1} eps with T = O O^dag (Ns x Ns).",
     "Derivation assumes Ns < Np; exact identity, independent of model.", "replay/minsr.py implements this sample-space form with centering and 1/sqrt(n) normalization.",
     "Implementation check: our tangent, target and dual solve should match these equations term by term (tested in tests/test_minsr_equations.py).",
     "Holds for any real-parameter network; nothing system-specific.")
card("v2-minsr-pinv", "chen2024minsr", "Methods 'MinSR solution / Numerical solution', Eqs. (20)-(23)", "mathematical",
     "T^{-1} is applied as a pseudo-inverse: eigenvalues below r_pinv*|lambda_max|+a_pinv are treated as zero (Eq. 22; r_pinv=1e-12, a_pinv=0 'in most cases'), optionally with a soft cutoff (Eq. 23).",
     "Their numerical recipe; choice of cutoffs is empirical.", "Our code instead adds a Tikhonov ridge shift*tr(T)/n and calls solve(). A pseudo-inverse treats null directions (centering null vector, duplicate rows) by projection rather than by a ridge.",
     "On a rank-deficient but diverse batch (ridge removed), a pseudo-inverse solve should be finite with near-zero residual on the range of T; on a one-state batch (T=0) it should return an exactly zero direction, not NaN.",
     "Paper used spin systems; the cutoff values are not validated for our float32 boson network.")
card("v2-minsr-double", "chen2024minsr", "Methods 'Numerical solution' (text before Eq. 21)", "empirical",
     "The paper states that the whole computation starting from T should be executed in double precision so that small eigenvalues are reliable.",
     "Recommendation of the authors for their method.", "Our solver runs T, the ridge and the solve in float32 (JAX default).",
     "Recomputing T and the solve in float64 at identical weights and batch should change small-eigenvalue directions; on a singular T the float32 'finite' solves seen before a NaN are roundoff artifacts.",
     "A recommendation, not a proven requirement for every system size.")
card("v2-minsr-real", "chen2024minsr", "Methods 'Complex neural networks', Eqs. (24)-(27)", "mathematical",
     "For real parameters and complex outputs, MinSR stacks Re and Im of O and eps and solves the real system; SR becomes Re S, Re F.",
     "Exact identity.", "Our position ansatz is real (phase fixed to zero), so only the real block applies; momentum code uses the stacked form.",
     "No intervention; consistency check only.", "None for the real position ansatz.")
card("v2-sr-origin", "sorella1998", "metadata only (title/venue verified)", "mathematical",
     "Stochastic reconfiguration originates in Sorella's Green-function Monte Carlo work; SR updates are preconditioned by the sample covariance of log-derivatives.",
     "Not read in this session beyond metadata.", "Historical root of the metric T and its regularization.", "None directly.", "Content not verified here; cite only for provenance.")
card("v2-natgrad", "amari1998", "metadata only", "mathematical",
     "Natural-gradient learning preconditions the gradient by the inverse Fisher information.", "Not read beyond metadata.",
     "SR is the quantum analogue; regularizing an ill-conditioned metric is a standard requirement.", "None directly.", "General ML result.")
card("v2-qgt-geometry", "park2020", "metadata only", "hypothesis",
     "Title-level: the quantum geometric tensor characterizes learning dynamics of neural quantum states.", "Not read beyond metadata.",
     "Motivates measuring metric rank/spectrum rather than only finiteness.", "Metric rank and trace should separate F1 (collapsed batch) from F3 (diverse batch, missing ridge).",
     "Content not verified here.")
card("v2-identity", "rende2024identity", "metadata only", "mathematical",
     "Title-level: a linear-algebra identity allows SR in sample space for large networks (same push-through identity as MinSR).", "Not read beyond metadata.",
     "Independent statement of the sample-space formulation.", "None beyond v2-minsr-eq.", "Content not verified here.")
card("v2-spring", "goldshlager2024", "metadata only", "hypothesis",
     "Title-level: a Kaczmarz-inspired modification of minSR-type updates can accelerate optimization.", "Not read beyond metadata.",
     "Alternative to ridge tuning: step-to-step memory in the sample-space solve.", "Not tested here (out of scope).", "Content not verified here.")
card("v2-march-normconstraint", "gu2026", "arXiv HTML Supplement Eqs. S16-S23, Tables S5-S7 (extraction tool)", "empirical",
     "Transformer NQS for the 2D Hubbard model was optimized with MARCH, a regularized SR variant with damping 1e-3 and an explicit decaying update-norm constraint; Tikhonov-regularized SR is the stated baseline (Eq. S16). Pretraining was reported to make training 'much more stable'.",
     "2D fermionic Hubbard, batch 4096, determinant backflow output.", "Supports bounded update norms and regularized solves as standard practice rather than ad hoc fixes.",
     "A bounded raw update norm at lr=0.1 should prevent the parameter-norm excursion at U/J=32 but may under-train; see F2/F6.",
     "Fermions, determinants and much larger batches; the norm-constraint value does not transfer.")
card("v2-liao-normthreshold", "liao2026", "abstract", "empirical",
     "In Transformer-backflow NQS for the doped 4x4 Hubbard model, 'a moderate update constraint improves the efficiency of MARCH optimization'; larger batches reduce sampling noise in the update direction.",
     "Abstract only; preprint (2026).", "Directly relevant to F2 step-size failures and to F1 batch size.",
     "A moderate (not tiny) norm cap should beat both no cap and a 0.01 cap in final exact energy at U/J=32, lr=0.1.",
     "Abstract-level; fermions; learning-rate sensitivity is not explicitly studied in the abstract.")
card("v2-geier-kfac", "geier2025", "arXiv HTML Sec. IV.2, App. C Table 2 (extraction tool)", "empirical",
     "The self-attention fermion ansatz was trained by natural gradient with a KFAC approximation, damping 1e-3, a norm constraint 1e-3, local-energy clipping 5.0 and batch 4096; reducing damping reportedly caused instabilities.",
     "Continuum electrons in a moire system; KFAC, not minSR.", "Damping/regularization removal causing instability parallels F3.",
     "Removing the ridge (damping) should produce nonfinite or unstable updates even with a healthy batch.",
     "Different optimizer and continuum fermions; local-energy clipping there is an estimator choice that may hide failures (cf. F7).")
# --- Architectures ---
card("v2-geier-arch", "geier2025", "arXiv HTML Sec. III.3, Eqs. (15)-(23)", "implementation_fact",
     "Their attention acts on per-electron streams with residual updates and tanh perceptrons, no LayerNorm mentioned, periodic sin/cos coordinate features, and outputs generalized Slater determinants; parameters scale empirically ~N^2 for that system.",
     "Continuum fermions with antisymmetry via determinants.", "Our BosonTransFormer shares attention+residual+periodic features but outputs an extensive sum of per-site scalars as log|psi| with no determinant.",
     "None (architecture comparison).", "Attention over particles vs. over lattice sites; parameter scaling does not transfer.")
card("v2-gu-arch", "gu2026", "arXiv HTML Sec. 1.1, Eqs. S4-S8, Table S7", "implementation_fact",
     "Lattice transformer NQS: 4-state per-site embedding, learnable positional encodings, residual attention + FFN (SiLU), output K sets of backflow orbitals combined into a sum of determinants.",
     "2D Hubbard fermions, hidden 256, 4 layers.", "Closest lattice analogue of our token-per-site design; our positional encoding is fixed sin/cos, not learned, and our output is a pooled scalar, not orbitals.",
     "None (architecture comparison).", "Fermionic determinant output irrelevant to nodeless bosons.")
card("v2-gu-heads", "gu2026", "arXiv HTML main text Fig. 3 discussion", "hypothesis",
     "Authors interpret different attention heads as encoding correlations at different spatial scales (qualitative visualization).",
     "Qualitative; heads rearranged for clarity.", "Suggests head count might matter for long-range correlations.",
     "At L<=8 an attention-free per-site MLP+Jastrow baseline should be competitive with attention at matched parameters if correlations are short-ranged.",
     "Visual interpretation, not a quantitative result; 2D fermions.")
card("v2-viteritti-vit", "viteritti2023", "abstract (APS page)", "empirical",
     "A complex-parameter ViT wave function works well with a single self-attention layer on the 1D J1-J2 model; success attributed to mixing local and global operations.",
     "1D spin chain; abstract-level.", "Suggests shallow attention suffices in 1D; supports testing depth-1 / smaller attention variants.",
     "Depth 1 vs depth 2 should give similar exact energies at L=6 at fixed budget.", "Spins, not bosons; symmetry handling not read.")
card("v2-tqs", "zhang2023tqs", "abstract", "empirical",
     "A transformer quantum state conditioned on Hamiltonian parameters can generate a phase diagram and transfer to unseen parameters, with cheap fine-tuning.",
     "Abstract only; spin models.", "Our network receives (J,U,filling) context rows but explicitly ignores them; conditioning is a possible extension, not the current design.",
     "Not tested in Phase II (would change the ansatz).", "Architecture details not read.")
card("v2-fnqs", "rende2025fnqs", "abstract (Crossref)", "empirical",
     "Foundation NQS process spin configurations together with Hamiltonian couplings as multimodal input and generalize beyond training Hamiltonians; can be fine-tuned.",
     "Spin systems; abstract only.", "Relevant to continuation across U/J (warm starts) rather than to any Phase II failure.",
     "Not tested.", "Abstract only.")
card("v2-finetune", "rende2024ft", "abstract (Crossref)", "empirical",
     "Pretraining an NQS near a phase transition and fine-tuning only the output layer elsewhere describes a wide region across the transition at low cost.",
     "1D and 2D spin systems.", "Suggests continuation from a lower-U/J checkpoint as a restart strategy for strong-coupling failures.",
     "A U/J=8 checkpoint used as the initial state at U/J=32 should avoid the early-step blow-up of F2 at the same lr (not run in Phase II core).",
     "Spins; 'near a transition' has no sharp meaning on L<=8 rings.")
card("v2-sobral-ref", "sobral2025", "abstract (Crossref)", "empirical",
     "Building the computational basis around a physics-informed reference state and letting an autoregressive transformer model corrections gives a more interpretable and efficient representation.",
     "Fermionic model with metal-insulator transition.", "At unit filling and large U the Mott product state is a natural reference; it also supplies the scalable variational bound E_trial=0 used by the verification layer.",
     "A Jastrow (Gutzwiller-type) reference ansatz should reach E_full<0 at U/J=32 easily, giving a cheap reference energy.",
     "Fermions and autoregressive sampling.")
card("v2-denis-arch", "denis2025", "arXiv HTML Sec. 3.3, Eqs. (18)-(20)", "implementation_fact",
     "Neural backflow Jastrow for lattice bosons: ln psi = sum_ij n~_i W_{d_ij} n~_j with translation-invariant W and backflow-dressed occupations n~_i = n_i + sum_mu a_mu h_{i,mu} from a translation-equivariant CNN; inputs rescaled as n_i/nbar - 1; no occupation truncation.",
     "2D square lattice, unit filling, up to 20x20.", "Strongest architectural analogue for our system. Our ansatz has no Jastrow prior, no translation equivariance, and a table embedding capped at N.",
     "A two-body Jastrow ansatz with distance-dependent weights should already give a good E_full on L<=8 rings; a gap between Jastrow and BosonTransFormer at equal budget separates representation from optimization effects.",
     "2D vs 1D; their sizes are far larger; their training budget is far larger.")
card("v2-denis-sampling", "denis2025", "arXiv HTML App. B.1, Eqs. (37)-(40)", "mathematical",
     "Particle-number-conserving Metropolis move: choose a site with probability proportional to occupation, move one boson to a neighbour, correct the asymmetric proposal by n_j'/n_i.",
     "Exact detailed-balance construction.", "Our sampler chooses the source site uniformly (symmetric proposal with rejection when empty), which is also number-conserving and symmetric.",
     "Both proposals are valid; mixing rates may differ in the Mott regime. Not a correctness issue.", "None for correctness.")
card("v2-denis-opt", "denis2025", "arXiv HTML Sec. 4, App. C", "empirical",
     "SR with learning rate 1e-3, diagonal shift ~1e-3 (5e-4 for bare Jastrow), 8192 samples; the Jastrow is pre-optimized before the full network; backflow initialized to act perturbatively.",
     "2D bosons, NetKet, GPU.", "Our default uses 32 samples, lr 0.01 and a relative shift 0.01: a far smaller batch. Small batches raise the chance of duplicate/collapsed batches (F1).",
     "Raising chains from 32 to 128 should delay F1 collapse at U/J=32 (consistent with Phase I sweep).", "The regularization reading in their text is ambiguous (extraction note).")
card("v2-pei-encoding", "pei2024", "abstract", "empirical",
     "One-hot occupation encoding inflates parameter count; physics-specialised RBMs equivalent to Gutzwiller/Jastrow/many-body-correlator references perform nearly as well at lower cost on the 10x10 BH model.",
     "2D BH, RBM family.", "Our table embedding is a learned one-hot equivalent; a continuous embedding is an alternative tested in the sweep.",
     "Continuous vs table embedding should have negligible effect at L=6 (Phase I sweep already suggests no new failure).", "RBMs, not transformers.")
card("v2-ladder", "ceven2022", "metadata only", "hypothesis",
     "NQS have been applied to a two-leg Bose-Hubbard ladder with magnetic flux (complex phase structure).", "Not read beyond metadata.",
     "Future extension only (requires complex phase output).", "Not tested.", "Out of Phase II scope.")
# --- Sampling / estimators ---
card("v2-nir", "ledinauskas2025", "abstract", "empirical",
     "Neural importance resampling with a separately trained autoregressive proposal gives unbiased NQS sampling and outperforms MCMC 'in challenging regimes' where MCMC mixes slowly.",
     "2D TFIM and J1-J2 Heisenberg.", "Independent, diversified batches are the key ingredient of an R9/F1 repair; NIR is a principled way to obtain them.",
     "An exactly independent batch (here: exact sampling from |psi|^2 by enumeration on small systems, or fresh chains) should restore rank and give a finite nonzero update, unless the Born distribution itself is concentrated.",
     "Requires training a second network; resampling cannot create diversity that the Born distribution lacks.")
card("v2-autoreg", "sharir2020", "metadata only", "hypothesis",
     "Title-level: deep autoregressive NQS allow exact (independent) sampling.", "Not read beyond metadata.",
     "An autoregressive particle-number-conserving ansatz would remove MCMC mixing failure modes by construction.", "Not tested (optional ansatz).", "Content not verified here.")
card("v2-rnn", "hibatallah2020", "metadata only", "hypothesis",
     "Title-level: recurrent NQS wave functions with exact sampling.", "Not read.", "As v2-autoreg.", "Not tested.", "Content not verified.")
card("v2-autoreg-number", "barrett2022", "metadata only", "hypothesis",
     "Title-level: autoregressive NQS for ab initio chemistry (known for enforcing particle-number constraints during sampling).", "Only metadata read; the number-conservation statement is from general knowledge and is unverified here.",
     "Template for a number-conserving autoregressive boson ansatz.", "Not tested.", "Unverified content.")
card("v2-wolff-tau", "wolff2004", "metadata only (original corpus card 'wolff' read abstract/Sec. 2)", "mathematical",
     "Autocorrelation enters the Monte Carlo error; the integrated autocorrelation time determines the effective sample size.", "Standard MC error analysis.",
     "Chains that never move give zero apparent variance and an undefined SE; ESS must be estimated per chain.",
     "Frozen chains (states_per_chain=1) should coincide with se=None or a gap E_mc-E_full of many SEs.", "None.")
card("v2-trail-tails", "trail2008", "metadata only", "hypothesis",
     "Title-level: local-energy distributions in QMC can be heavy-tailed, making variance-based error bars unreliable.", "Not read.",
     "Relevant to F2b (enormous but finite estimator values) and to clipping in make_local_energy.", "Born-weighted local energy vs E_full should expose estimator bias independent of the MC error bar.",
     "Content not verified.")
card("v2-becca-book", "becca2017", "metadata only", "mathematical",
     "Textbook reference for VMC, local energy, zero-variance property and SR.", "Not read in session.",
     "Zero-variance principle: an eigenstate has zero local-energy variance, so var(E_loc)=0 with E_mc far from E_full signals frozen sampling, not an eigenstate.",
     "F2c-type frozen states should show var=0 while E_full differs from E_mc.", "Content not verified here.")
card("v2-netket", "vicentini2022", "metadata only", "implementation_fact",
     "NetKet 3 is the toolbox used by Denis & Carleo.", "-", "Provenance of comparison settings.", "None.", "-")
card("v2-carleo-nqs", "carleo2017", "abstract", "empirical",
     "Neural-network variational states with tunable hidden size, trained variationally, accurately describe ground states of 1D/2D spin models.", "Spin models.",
     "Foundational; supports 'measure against exact references'.", "None.", "Spins.")
# --- Agents ---
card("v2-atomistic-verify", "deng2026", "arXiv HTML Sec. I, II.2, II.7, III (extraction tool, truncated)", "empirical",
     "AtomisticSkills relies on typed tool calls, unit tests and comparison of skill outputs to literature values; human supervision is described as critical; no separate critic agent and no with/without-skills baseline are reported.",
     "Materials/chemistry agent harness.", "Supports executable verification gates over prompt wording; highlights absence of agent baselines in related work.",
     "An executable public gate should reduce premature success declarations relative to prompt-only reviewers.", "Different domain; no quantitative agent ablation in the source.")
card("v2-evox-search", "liu2026evox", "abstract", "empirical",
     "EvoX adapts its own LLM-driven evolutionary search strategy based on measured progress and reports outperforming several evolutionary-search baselines on most of ~200 tasks.",
     "Optimization tasks with automatic evaluators.", "Highlights that simple search with a reliable evaluator is a strong baseline for agents.",
     "Random intervention order + public gate should match agent recovery on small menus.", "Requires a cheap, trustworthy evaluator; abstract-level.")


def bib(key, r):
    fields = [f"  author = {{{r['author']}}}", f"  title = {{{r['title']}}}", f"  year = {{{r['year']}}}"]
    for k in ("journal", "volume", "pages", "publisher", "doi"):
        if r.get(k):
            fields.append(f"  {k} = {{{r[k]}}}")
    if r.get("eprint"):
        fields += [f"  eprint = {{{r['eprint']}}}", "  archivePrefix = {arXiv}"]
    note = f"access: {r['access']}" + (f"; {r['note']}" if r.get("note") else "")
    fields.append(f"  note = {{{note}}}")
    return f"@{r['type']}{{{key},\n" + ",\n".join(fields) + "\n}\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert len({c["id"] for c in C}) == len(C)
    corpus = dict(version=VERSION, built="2026-11-27", original_corpus="vmc_replay/corpus/claims.json (unchanged, 5 cards)",
                  leakage_policy="No held-out case identity, injected fault label, private ED value or repair outcome appears in any card.",
                  kinds=["mathematical", "empirical", "hypothesis", "implementation_fact"], cards=C)
    (OUT / "claims_v2.json").write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n")
    (OUT / "references.bib").write_text("% AVMC literature corpus " + VERSION + ". Metadata verified via Crossref/arXiv on 2026-11-27.\n\n"
                                        + "\n".join(bib(k, r) for k, r in REFS.items()))
    # Agent-facing compact form: id, location, claim, prediction, limitation only
    agent = [dict(id=c["id"], location=c["location"], kind=c["kind"], claim=c["claim"],
                  testable_prediction=c["testable_prediction"], limitation=c["transfer_limitations"]) for c in C]
    (OUT / "claims_v2_agent.json").write_text(json.dumps(agent, indent=1, ensure_ascii=False) + "\n")
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*")) if p.is_file() and p.suffix in {".json", ".bib", ".md"} and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(dict(version=VERSION, sha256=man), indent=2) + "\n")
    print(len(C), "cards;", len(REFS), "references")


if __name__ == "__main__":
    main()
