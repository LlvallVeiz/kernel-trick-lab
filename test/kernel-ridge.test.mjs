import assert from "node:assert/strict";
import test from "node:test";
import {
  KernelRidgeClassifier,
  linearKernel,
  polynomialKernel,
  rbfKernel,
  solveLinearSystem,
  cholesky,
  xorData,
  circlesData,
  moonsData,
  split,
  sweepRbf,
  bestRow,
} from "../dist/index.js";

test("Gaussian elimination solves a hand-checked system", () => {
  // 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
  const sol = solveLinearSystem(
    [
      [2, 1],
      [1, 3],
    ],
    [5, 10],
  );
  assert.ok(Math.abs(sol[0] - 1) < 1e-12 && Math.abs(sol[1] - 3) < 1e-12);
  assert.throws(() =>
    solveLinearSystem(
      [
        [1, 2],
        [2, 4],
      ],
      [1, 2],
    ),
  );
});

test("Cholesky factors a PD matrix and rejects an indefinite one", () => {
  const l = cholesky([
    [4, 2],
    [2, 3],
  ]);
  // L = [[2, 0], [1, sqrt(2)]]
  assert.ok(Math.abs(l[0][0] - 2) < 1e-12);
  assert.ok(Math.abs(l[1][0] - 1) < 1e-12);
  assert.ok(Math.abs(l[1][1] - Math.SQRT2) < 1e-12);
  assert.equal(
    cholesky([
      [1, 2],
      [2, 1],
    ]),
    null,
  );
});

test("linear kernel fails XOR while polynomial-2 and RBF solve it", () => {
  const { train, test: held } = split(xorData());
  const linear = new KernelRidgeClassifier(linearKernel, 0.1).fit(train.x, train.y);
  const poly = new KernelRidgeClassifier(polynomialKernel({ degree: 2 }), 0.1).fit(
    train.x,
    train.y,
  );
  const rbf = new KernelRidgeClassifier(rbfKernel({ gamma: 0.5 }), 0.1).fit(train.x, train.y);
  // XOR is not linearly separable: best possible linear accuracy ~0.5-0.75.
  assert.ok(linear.accuracy(held.x, held.y) < 0.8, `linear=${linear.accuracy(held.x, held.y)}`);
  assert.ok(poly.accuracy(held.x, held.y) > 0.95, `poly=${poly.accuracy(held.x, held.y)}`);
  assert.ok(rbf.accuracy(held.x, held.y) > 0.95, `rbf=${rbf.accuracy(held.x, held.y)}`);
});

test("RBF solves concentric circles where linear cannot", () => {
  const { train, test: held } = split(circlesData());
  const linear = new KernelRidgeClassifier(linearKernel, 0.1).fit(train.x, train.y);
  const rbf = new KernelRidgeClassifier(rbfKernel({ gamma: 2 }), 0.1).fit(train.x, train.y);
  assert.ok(linear.accuracy(held.x, held.y) < 0.75);
  assert.ok(rbf.accuracy(held.x, held.y) > 0.95, `rbf=${rbf.accuracy(held.x, held.y)}`);
});

test("moons: RBF beats linear by a wide margin", () => {
  const { train, test: held } = split(moonsData());
  const linear = new KernelRidgeClassifier(linearKernel, 0.1).fit(train.x, train.y);
  const rbf = new KernelRidgeClassifier(rbfKernel({ gamma: 0.5 }), 0.1).fit(train.x, train.y);
  assert.ok(rbf.accuracy(held.x, held.y) > linear.accuracy(held.x, held.y) + 0.1);
  assert.ok(rbf.accuracy(held.x, held.y) > 0.9);
});

test("smaller lambda fits training data harder (regularization path)", () => {
  const { train } = split(moonsData());
  const loose = new KernelRidgeClassifier(rbfKernel({ gamma: 2 }), 1).fit(train.x, train.y);
  const tight = new KernelRidgeClassifier(rbfKernel({ gamma: 2 }), 0.001).fit(train.x, train.y);
  assert.ok(tight.accuracy(train.x, train.y) >= loose.accuracy(train.x, train.y));
});

test("sweep returns the full grid and a sane best row", () => {
  const { train, test: held } = split(moonsData());
  const rows = sweepRbf(train, held, [0.2, 1], [0.1, 0.01]);
  assert.equal(rows.length, 4);
  const best = bestRow(rows);
  assert.ok(best.testAccuracy > 0.9);
  assert.equal(best.c, 1 / best.lambda);
});

test("dual coefficients: one per training point, finite", () => {
  const { train } = split(xorData(3, 20));
  const model = new KernelRidgeClassifier(rbfKernel({ gamma: 0.5 }), 0.1).fit(train.x, train.y);
  const alpha = model.coefficients();
  assert.equal(alpha.length, train.x.length);
  assert.ok(alpha.every(Number.isFinite));
});
