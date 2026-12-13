import assert from "node:assert/strict";
import test from "node:test";
import {
  linearKernel,
  polynomialKernel,
  rbfKernel,
  sigmoidKernel,
  gramMatrix,
  checkPsd,
  xorData,
  split,
} from "../dist/index.js";

const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;

test("hand-computed kernel values for x=[1,2], z=[3,4]", () => {
  const x = [1, 2];
  const z = [3, 4]; // x.z = 11, ||x-z||^2 = 8
  assert.equal(linearKernel(x, z), 11);
  // (0.5*11 + 1)^2 = 6.5^2
  assert.equal(polynomialKernel({ gamma: 0.5, coef0: 1, degree: 2 })(x, z), 42.25);
  // exp(-0.5 * 8) = e^-4
  assert.ok(close(rbfKernel({ gamma: 0.5 })(x, z), Math.exp(-4), 1e-12));
  // tanh(0.1 * 11) = tanh(1.1)
  assert.ok(close(sigmoidKernel({ gamma: 0.1, coef0: 0 })(x, z), Math.tanh(1.1), 1e-12));
});

test("kernels are symmetric and RBF self-similarity is 1", () => {
  const x = [0.3, -1.2];
  const z = [2.0, 0.7];
  for (const k of [
    linearKernel,
    polynomialKernel({ degree: 3 }),
    rbfKernel({ gamma: 0.7 }),
    sigmoidKernel({ gamma: 0.5, coef0: 0.2 }),
  ]) {
    assert.ok(close(k(x, z), k(z, x), 1e-12));
  }
  assert.equal(rbfKernel({ gamma: 3 })(x, x), 1);
});

test("degree-2 polynomial kernel equals explicit feature-map inner product", () => {
  // phi(x) for (x.z + 1)^2 in 2-D: [1, sqrt2 x1, sqrt2 x2, x1^2, sqrt2 x1 x2, x2^2]
  const phi = ([a, b]) => [1, Math.SQRT2 * a, Math.SQRT2 * b, a * a, Math.SQRT2 * a * b, b * b];
  const x = [1.5, -0.5];
  const z = [0.25, 2];
  const explicit = phi(x).reduce((s, v, i) => s + v * phi(z)[i], 0);
  assert.ok(close(polynomialKernel({ gamma: 1, coef0: 1, degree: 2 })(x, z), explicit, 1e-12));
});

test("Gram matrices of valid kernels are PSD; sigmoid can fail", () => {
  const { train } = split(xorData());
  for (const k of [linearKernel, polynomialKernel({ degree: 2 }), rbfKernel({ gamma: 0.5 })]) {
    assert.equal(checkPsd(gramMatrix(train.x, k)).isPsd, true);
  }
  // tanh(2 x.z - 1) is not a Mercer kernel: its Gram matrix has a
  // clearly negative Cholesky pivot on this data.
  const bad = checkPsd(gramMatrix(train.x, sigmoidKernel({ gamma: 2, coef0: -1 })));
  assert.equal(bad.isPsd, false);
  assert.ok(bad.minPivot < -0.01, `minPivot=${bad.minPivot}`);
});

test("Gram matrix is symmetric with RBF diagonal exactly 1", () => {
  const { train } = split(xorData(1, 10));
  const g = gramMatrix(train.x, rbfKernel({ gamma: 1 }));
  for (let i = 0; i < g.length; i++) {
    assert.equal(g[i][i], 1);
    for (let j = 0; j < g.length; j++) assert.equal(g[i][j], g[j][i]);
  }
});
