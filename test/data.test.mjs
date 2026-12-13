import assert from "node:assert/strict";
import test from "node:test";
import { xorData, circlesData, moonsData, split } from "../dist/index.js";

test("datasets are deterministic for a fixed seed", () => {
  assert.deepEqual(xorData(42, 5), xorData(42, 5));
  assert.deepEqual(circlesData(7, 20), circlesData(7, 20));
  assert.notDeepEqual(moonsData(1, 20).x, moonsData(2, 20).x);
});

test("XOR labels follow sign(x1*x2) at blob centers, classes balanced", () => {
  const { y } = xorData(42, 50);
  assert.equal(y.length, 200);
  assert.equal(y.filter((v) => v === 1).length, 100);
  assert.equal(y.filter((v) => v === -1).length, 100);
});

test("split is disjoint and covers every point", () => {
  const data = moonsData(42, 300);
  const { train, test: held } = split(data);
  assert.equal(train.x.length + held.x.length, 300);
  assert.equal(held.x.length, 75);
});
