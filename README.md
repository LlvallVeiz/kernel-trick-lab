# kernel-trick-lab

The kernel trick from first principles in **TypeScript with zero runtime
dependencies**: linear, polynomial, RBF, and sigmoid kernels; kernel ridge
regression solved in the dual with a hand-written Gaussian-elimination
solver; Gram-matrix positive-semidefiniteness checks via Cholesky; and
XOR / concentric-circles / two-moons experiments showing exactly where a
linear model fails and a kernel succeeds — with the same solver, changing
only the kernel.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Theory in 60 seconds

```
kernel:        K(x, z) = <phi(x), phi(z)>     inner product in feature space,
                                               phi never constructed
dual ridge:    (K + lambda I) alpha = y       K = Gram matrix of train set
predict:       f(x) = sum_i alpha_i K(x_i, x),  label = sign(f(x))
Mercer:        K is a valid kernel iff every Gram matrix is PSD
```

A linear model in φ-space is a nonlinear model in input space. Polynomial
degree 2 implicitly adds the x₁x₂ feature that makes XOR separable; the
Gaussian RBF kernel's feature space is infinite-dimensional.

## Results (verified run, seed 42, λ = 0.1)

Test accuracy, deterministic train/test split:

| dataset | linear | poly deg 2 | poly deg 3 | RBF γ=0.5 | RBF γ=2.0 |
|---------|-------:|-----------:|-----------:|----------:|----------:|
| XOR (150/50) | 0.3600 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Circles (225/75) | 0.4533 | 0.9333 | 0.9333 | **0.9867** | 0.9733 |
| Two moons (225/75) | 0.8533 | 0.8133 | 0.9867 | **1.0000** | **1.0000** |

Linear is at/below chance on XOR and circles — provably, no line separates
them — while polynomial and RBF kernels solve all three problems.

**Gram-matrix PSD check** (XOR train set, jitter-escalation Cholesky):
linear, polynomial-2, and RBF are PSD (required jitter 1e-12, pure
rounding); both sigmoid parameterizations are **rejected** — tanh kernels
are not Mercer kernels in general, and the check catches it.

**RBF sweep on moons** (γ × λ, C = 1/λ): best test accuracy 1.0000 first
reached at γ=0.2, λ=0.01 (C=100); too-small γ with strong regularization
(γ=0.05, λ=1) drops to 0.8133 — the length-scale/regularization interaction
in one table. Full output: [`examples/demo-output.txt`](examples/demo-output.txt).

## Hand-checkable kernel values

For x=[1,2], z=[3,4] (x·z = 11, ‖x−z‖² = 8):

```
linear                   = 11
polynomial g=0.5 c=1 d=2 = 42.25          (0.5*11 + 1)^2
RBF gamma=0.5            = 0.018316       e^-4
sigmoid g=0.1 c=0        = 0.800499       tanh(1.1)
```

The test suite also verifies the degree-2 polynomial kernel against the
explicit 6-dimensional feature map φ(x) = [1, √2x₁, √2x₂, x₁², √2x₁x₂, x₂²]
— the trick, checked entry by entry.

## Quick start

```bash
npm install        # dev-only: typescript + @types/node; zero runtime deps
npm test           # build + 16 node:test tests
npm run demo       # kernel comparison, PSD checks, gamma/lambda sweep
npm run examples   # minimal XOR usage example
```

## Project layout

```
src/kernels.ts       linear / polynomial / RBF / sigmoid kernels
src/kernel-ridge.ts  dual solver (K + lambda I) alpha = y, sign classifier
src/gram.ts          Gram matrix + PSD check by jitter-escalation Cholesky
src/linalg.ts        Gaussian elimination (partial pivoting), Cholesky
src/data.ts          XOR, circles, moons (seeded, deterministic)
src/sweep.ts         gamma x lambda grid sweep
src/rng.ts           mulberry32 PRNG + Box-Muller Gaussians
src/cli.ts           demo CLI
test/                hand-computed kernels, explicit feature map, PSD
                     accept/reject, linear-fails vs RBF-succeeds, sweep
docs/RESEARCH.md     Aizerman 1964, Boser–Guyon–Vapnik 1992,
                     Schölkopf & Smola 2002, Mercer 1909, design notes
```

## Verification

- Kernel values match hand arithmetic (above) to 1e-12.
- Polynomial kernel = explicit feature-map inner product, exactly.
- PSD check accepts linear/poly/RBF Gram matrices, rejects sigmoid.
- Linear test accuracy < 0.8 on XOR while poly-2/RBF > 0.95 (asserted).
- Gaussian elimination and Cholesky checked on hand-solved systems.

## License

MIT
