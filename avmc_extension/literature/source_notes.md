# Source notes for corpus claims-v2.0

Built 2026-11-27. Metadata (title, authors, venue, volume, article number, year) for every entry was checked against Crossref or arXiv in this session. The original five-card corpus `vmc_replay/corpus/claims.json` is unchanged and remains the "v1" literature condition.

**Access levels.** *full_text*: the methods text was read directly (PDF text extraction). *html_partial*: the arXiv HTML was read through an extraction tool, which can truncate long pages and paraphrase. Locations are quoted as the tool reported them and should be spot-checked before they are cited in a paper. *abstract_only*: only the abstract was available. *metadata_only*: only bibliographic data was verified; the claim on the card is title-level and marked as such. No section numbers, equations or quotations were invented. Where a location was not seen, the card says "abstract" or "metadata only".

| Key | Access | What was read | Notes |
|---|---|---|---|
| chen2024minsr | full_text | PDF pp. 1–8 incl. Methods "Derivation of the MinSR equation" and "MinSR solution" | Eqs. (1)–(3), (5)–(9), (20)–(27) verified. Pseudo-inverse cutoff r_pinv = 1e−12, a_pinv = 0; double precision recommended for T. The PDF is archived in `literature/sources/`. |
| denis2025 | html_partial | Sec. 3.3 (Eqs. 18–20), Sec. 4, App. B.1 (Eqs. 37–40), App. C | Closest bosonic analogue. Regularization values: the extraction flagged an ambiguous parenthetical, so the 5e−4 / 1e−3 assignment is uncertain. |
| geier2025 | html_partial | Sec. III.3 (Eqs. 5–8, 15–23), Sec. IV.2, Sec. V.1, App. C Table 2 | The PRB title differs from the arXiv title; both are recorded. The last ~17% of the HTML was not read. |
| gu2026 | html_partial | Sec. 1.1, Supplement Eqs. S4–S23, Tables S5–S7, Fig. 3 discussion | The Nature Communications page was behind a login; the arXiv HTML (2507.02644v2) was read instead. |
| deng2026 | html_partial | Sec. I, II.1–II.7, III, IV.3 (first ~100k characters) | No critic agent and no with/without-skills baseline reported in the part read. |
| liao2026 | abstract_only | arXiv abstract | Preprint, July 2026. |
| ledinauskas2025 | abstract_only | arXiv abstract | No journal reference listed. |
| zhang2023tqs, carleo2017, pei2024, viteritti2023 | abstract_only | arXiv / APS abstract pages | |
| sobral2025, rende2025fnqs, rende2024ft | abstract_only | Crossref abstract | The Nature pages were behind a login. |
| liu2026evox | abstract_only | arXiv 2602.23413 abstract | The prompt's OpenReview link returned a browser-verification wall; the paper was matched by its exact title on arXiv. |
| ceven2022, sorella1998, amari1998, park2020, rende2024identity, goldshlager2024, sharir2020, hibatallah2020, barrett2022, wolff2004, trail2008, becca2017, vicentini2022 | metadata_only | Crossref record | Cards built on these are labelled title-level or general-knowledge and are not used as evidence in reports. |

## How each high-priority source maps onto this project

**Chen & Heyl (minSR).** Our `replay/minsr.py` matches their Eqs. (1)–(3) exactly in its definitions: centered log-derivatives and energies, 1/√Ns normalization, sample-space kernel T = ŌŌᵀ, and update δθ = Ōᵀ T⁻¹ ε̄ (tested in `tests/test_minsr_equations.py`). It differs in how T⁻¹ is applied. The paper uses an eigenvalue-cutoff pseudo-inverse in double precision. Our code uses a Tikhonov ridge 0.01·tr(T)/n with a float32 dense solve. This difference is the root of F1 and F3. Centering makes T rank-deficient by construction (the all-ones vector is always in its null space, verified numerically), and a trace-proportional ridge disappears when T = 0.

**Denis & Carleo (lattice bosons).** This uses a Jastrow prior, translation equivariance, occupations rescaled to n_i/n̄ − 1, an occupation-weighted number-conserving Metropolis move, SR with shift ~1e−3 and 8192 samples. Our run differs on almost every axis that matters for stability: 32 samples, no prior and no symmetry. Their success at large scale does not imply that the BosonTransFormer should behave the same way, and none of their numbers are used as expected values here.

**Gu et al. and Liao et al. (Hubbard transformers).** Both use regularized SR variants with an explicit update-norm constraint. Liao et al. report in the abstract that "a moderate update constraint" helps. This motivates the F2 trust-region and norm-cap arms and gives a literature-grounded reason to expect a very small cap (0.01) to under-train (F6b).

**Ledinauskas & Anisimovas (NIR).** This motivates independent batches as the R9/F1 repair. It also carries a limitation that applies directly here: resampling cannot create diversity that the Born distribution itself lacks. At L = 6, U/J = 32 the exact ground state puts p ≈ 0.98 on the unit-filling configuration (FAULTS.md; `fault_lab.engine.ed` reproduces this), so a collapsed 32-sample batch can be a correct sample of a concentrated state.

## Leakage control

No card names a held-out case, seed, injected knob, private ED energy, or the outcome of any repair on our system. The predictions on the cards are generic ("restoring a ridge should…"). They were written before the live-agent pilot and are frozen by the hash in `literature/manifest.json`.
