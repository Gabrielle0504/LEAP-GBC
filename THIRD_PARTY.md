# Third-party components

- Native evolutionary optimizers and DTLZ reference-front generation are supplied by the separately installed [PlatEMO](https://github.com/BIMK/PlatEMO). This repository contains the MATLAB bridge and evaluation-logging wrappers, not a vendored PlatEMO distribution.
- The RE benchmark family originates from [Ryoji Tanabe's real-world multiobjective problems](https://github.com/ryojitanabe/reproblems). Python/MATLAB definitions and fixed reference data are inherited from the LEAP project. RE91 uses the deterministic nominal convention documented in `docs/REPRODUCIBILITY.md`. The RE42 reference uses the corrected upstream version recorded in the original project documentation (commit `28845742cc72910e301d5c9d1d806ef54185c074`).
- NumPy, SciPy, PyTorch, matplotlib, MATLAB and MATLAB Engine remain subject to their respective licenses and citation requirements.
