// Minimal usage example: RBF kernel ridge on XOR, the problem a linear
// model provably cannot solve. Run after `npm run build`.
import { KernelRidgeClassifier, rbfKernel, linearKernel, xorData, split } from "../dist/index.js";

const { train, test } = split(xorData());
for (const [name, kernel] of [
  ["linear", linearKernel],
  ["RBF gamma=0.5", rbfKernel({ gamma: 0.5 })],
]) {
  const model = new KernelRidgeClassifier(kernel, 0.1).fit(train.x, train.y);
  console.log(
    `${name.padEnd(14)} train acc ${model.accuracy(train.x, train.y).toFixed(4)}  ` +
      `test acc ${model.accuracy(test.x, test.y).toFixed(4)}`,
  );
}
console.log("Same solver, same dual system (K + lambda I) alpha = y — only K changes.");
