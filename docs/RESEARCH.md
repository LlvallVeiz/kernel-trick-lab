# Research notes — the kernel trick

## The idea

Many learning algorithms only ever touch data through inner products
⟨x, z⟩. If we replace every inner product with a **kernel function**
K(x, z) = ⟨φ(x), φ(z)⟩, the algorithm silently runs in the feature space
of φ — which can be high- or infinite-dimensional — without ever
constructing φ. A linear model in feature space becomes a nonlinear model
in input space. The catch (Mercer's condition): K must be positive
semidefinite on every finite dataset, i.e. every Gram matrix must be PSD,
otherwise no such φ exists.

This repo implements **kernel ridge regression in the dual**:
(K + λI)α = y, f(x) = ΣαᵢK(xᵢ, x). It is the least-squares sibling of the
SVM (LS-SVM family): same dual machinery, squared loss instead of hinge,
λ playing the role of 1/C. Chosen over a full SVM because the dual is one
linear system — solvable exactly with the hand-written Gaussian elimination
in `src/linalg.ts` — so the kernel effect is isolated from optimizer noise.

## Sources

- **Aizerman, M. A., Braverman, E. M., & Rozonoer, L. I. (1964).**
  "Theoretical Foundations of the Potential Function Method in Pattern
  Recognition Learning." *Automation and Remote Control*, 25, 821–837.
  First use of kernels (potential functions) to lift linear methods into a
  richer feature space. English translation indexed at
  <https://zbmath.org/0136.12202>
- **Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992).** "A Training
  Algorithm for Optimal Margin Classifiers." *COLT '92*, 144–152. The paper
  that brought the kernel trick to margin classifiers — polynomial kernels
  first, the seed of the modern SVM.
  DOI: <https://doi.org/10.1145/130385.130401>
- **Schölkopf, B., & Smola, A. J. (2002).** *Learning with Kernels: Support
  Vector Machines, Regularization, Optimization, and Beyond.* MIT Press.
  The standard reference: Mercer kernels, the representer theorem (why the
  dual solution α exists), kernel ridge regression, and why the sigmoid
  "kernel" is only conditionally PSD.
  <https://mitpress.mit.edu/9780262194754/learning-with-kernels/>
- **Mercer, J. (1909).** "Functions of Positive and Negative Type, and Their
  Connection with the Theory of Integral Equations." *Phil. Trans. R. Soc.
  A*, 209, 415–446. Origin of the PSD condition on kernels.
  DOI: <https://doi.org/10.1098/rsta.1909.0016>

## Design decisions in this repo

- **PSD check by jitter escalation** (`src/gram.ts`). Plain Cholesky on a
  150-point RBF Gram matrix is numerically fragile — eigenvalues reach
  ~1e-12 and pivots drown in rounding (we measured a raw pivot of
  −8.5e-6 on a matrix that is PSD by construction). Instead we find the
  smallest diagonal jitter making Cholesky succeed: valid kernels here
  need 1e-12, while sigmoid kernels fail even at jitter 2. The gap between
  "rounding" and "genuinely indefinite" is orders of magnitude wide.
- **Sigmoid kept as the counterexample.** tanh(γ x·z + c) is PSD only for
  restricted parameters (Schölkopf & Smola 2002, §2.3); on the XOR data
  both tested parameterizations are indefinite, which the PSD check
  correctly rejects.
- **Deterministic data.** Own mulberry32 PRNG + Box-Muller; every accuracy
  in the README reproduces exactly from seed 42.
- **No feature scaling.** Inputs are O(1) by construction; with real data,
  standardize before RBF — gamma is meaningless across mismatched units.

## Limitations

- Exact dual solve is O(n³) time / O(n²) memory: fine for hundreds of
  points, wrong tool for 100k+ (use Nyström approximation or random
  Fourier features there).
- Kernel ridge keeps every training point as a "support vector" (α dense),
  unlike SVMs; prediction cost grows linearly with n.
- λ and gamma interact; the sweep in the demo is a grid over both for a
  reason. Cross-validate on real problems.
