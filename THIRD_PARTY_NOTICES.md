# Third-party notices

## Q-stage

The neural wavefunction `bose_qstage.py` is adapted from `q_stage.py` in
[Q-stage](https://github.com/tzaklama1/Q-stage), and `bose_lattice.py` follows the
conventions of its `lattice.py`.

> Copyright (c) 2025 Timothy Zaklama, Massachusetts Institute of Technology, MA, USA
>
> Licensed under the Apache License, Version 2.0.

The full licence text is in [licenses/Q-stage-LICENSE.txt](licenses/Q-stage-LICENSE.txt).

**Modifications.** Q-stage has been changed for softcore bosons and variational Monte Carlo:
occupation embeddings up to `n_max`, log-amplitude output, pooling by a sum over sites, an
optional real-only output and an optional reference term. The header of `solver/bose_qstage.py`
lists the differences. Copies and variants of these files also appear in
`avmc_extension/phase4/sources/` and `avmc_extension/numerical_budget/reproduction/`.

If you use this code, please also cite:

```bibtex
@software{Zaklama2025QStage,
  author = {Zaklama, Timothy},
  title  = {{Q-stage: Foundation Model Architecture for Quantum States}},
  url    = {https://github.com/tzaklama1/Q-stage},
  year   = {2025}
}
```
