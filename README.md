# Bose--Einstein condensation and neutral equilibrium uniqueness in the simple cubic hard-core Bose gas in a uniform field

Paper: [main.pdf](tex/main.pdf)

Zenodo: [doi:10.5281/zenodo.25616702](https://doi.org/10.5281/zenodo.25616702) (all versions).

Does the nearest-neighbor hard-core Bose gas on the three-dimensional simple cubic lattice exhibit Bose--Einstein condensation (off-diagonal long-range order) away from half filling at positive temperature, in both the grand canonical and canonical ensembles?

We prove off-diagonal long-range order across the entire non-saturated uniform chemical-potential interval |mu| < 6t for 0 <= T <= 0.015 ((6 - |mu|/t)/12)^(4/5), purely analytic condensation near saturation (5.88 <= |mu|/t < 6) and at dilute prescribed fillings up to the three-dimensional ideal-gas scale T <= r^(2/3), a unified prescribed-filling bound T <= 0.004 r^(2/3) for all 0 < r <= 1/2, positive-temperature neutral equilibrium uniqueness and C^1 free energy in all dimensions d >= 2, and canonical fixed-filling off-diagonal long-range order at every filling q in (0, 1).

## Contents

- `tex/main.tex` and `tex/main.pdf`: complete manuscript with linked Table of Notation and figures (`tex/figures/`).
- `code/certificate.py` and `code/certificate.txt`: self-contained exact integer-arithmetic certificate for Lemma 5.2 (zero floating-point quadrature).
- `code/verify_certificate_independent.py`: independent second exact-arithmetic cross-check using directed Decimal/integer bounds and symmetry-reduced summation; running it writes `code/independent_cert_summary.json`.
- `code/make_figures.py` and `code/verification_summary.json`: diagnostic finite-box moment test, 3x3 periodic square trace verification, and 4He* optical-lattice time-of-flight forecasts.

## Reproducibility

```bash
python code/certificate.py
python code/verify_certificate_independent.py
python code/make_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## Research program

This work was produced within the Math Brain research program (https://github.com/yspennstate/math-brain-public, https://doi.org/10.5281/zenodo.24156239) and the Brain framework (https://github.com/yspennstate/brain-framework-public), a multi-agent research environment built and run with Claude, Codex, and Gemini agents; see also the Math Brain Atlas (https://yspennstate.github.io/math-brain/).
