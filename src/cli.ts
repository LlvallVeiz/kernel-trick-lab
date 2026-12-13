#!/usr/bin/env node
/** CLI demo: `node dist/cli.js demo` (or `npm run demo`). */
import { circlesData, moonsData, split, xorData, type Dataset } from "./data";
import { checkPsd, gramMatrix } from "./gram";
import { KernelRidgeClassifier } from "./kernel-ridge";
import { linearKernel, polynomialKernel, rbfKernel, sigmoidKernel } from "./kernels";
import { bestRow, sweepRbf } from "./sweep";

const fmt = (v: number): string => v.toFixed(4);

function compareKernels(name: string, data: Dataset): void {
  const { train, test } = split(data);
  console.log(`\n${name}: ${train.x.length} train / ${test.x.length} test`);
  const configs: Array<[string, KernelRidgeClassifier]> = [
    ["linear            ", new KernelRidgeClassifier(linearKernel, 0.1)],
    ["polynomial deg 2  ", new KernelRidgeClassifier(polynomialKernel({ degree: 2 }), 0.1)],
    ["polynomial deg 3  ", new KernelRidgeClassifier(polynomialKernel({ degree: 3 }), 0.1)],
    ["RBF gamma=0.5     ", new KernelRidgeClassifier(rbfKernel({ gamma: 0.5 }), 0.1)],
    ["RBF gamma=2.0     ", new KernelRidgeClassifier(rbfKernel({ gamma: 2.0 }), 0.1)],
  ];
  for (const [label, model] of configs) {
    model.fit(train.x, train.y);
    console.log(
      `  ${label} train acc ${fmt(model.accuracy(train.x, train.y))}  ` +
        `test acc ${fmt(model.accuracy(test.x, test.y))}`,
    );
  }
}

function psdChecks(data: Dataset): void {
  console.log("\nGram-matrix PSD check (Mercer condition), XOR train set:");
  const { train } = split(data);
  const kernels: Array<[string, ReturnType<typeof rbfKernel>]> = [
    ["linear            ", linearKernel],
    ["polynomial deg 2  ", polynomialKernel({ degree: 2 })],
    ["RBF gamma=0.5     ", rbfKernel({ gamma: 0.5 })],
    ["sigmoid g=1 c=0   ", sigmoidKernel({ gamma: 1, coef0: 0 })],
    ["sigmoid g=2 c=-1  ", sigmoidKernel({ gamma: 2, coef0: -1 })],
  ];
  for (const [label, kernel] of kernels) {
    const report = checkPsd(gramMatrix(train.x, kernel));
    console.log(
      `  ${label} PSD=${report.isPsd}  required jitter=${report.requiredJitter.toExponential(1)}` +
        `  min raw pivot=${report.minPivot.toExponential(3)}`,
    );
  }
}

function sweep(data: Dataset): void {
  const { train, test } = split(data);
  const rows = sweepRbf(train, test, [0.05, 0.2, 0.5, 1, 2, 5], [1, 0.1, 0.01, 0.001]);
  console.log("\nRBF sweep on moons (gamma x lambda; C = 1/lambda):");
  console.log("  gamma   lambda      C   train acc   test acc");
  for (const r of rows) {
    console.log(
      `  ${r.gamma.toFixed(2).padStart(5)}  ${r.lambda.toFixed(3).padStart(6)}  ` +
        `${r.c.toFixed(0).padStart(5)}     ${fmt(r.trainAccuracy)}     ${fmt(r.testAccuracy)}`,
    );
  }
  const best = bestRow(rows);
  console.log(
    `  best test accuracy ${fmt(best.testAccuracy)} at gamma=${best.gamma}, ` +
      `lambda=${best.lambda} (C=${best.c})`,
  );
}

function handValues(): void {
  const x = [1, 2];
  const z = [3, 4];
  console.log("Hand-checkable kernel values for x=[1,2], z=[3,4] (x.z = 11, ||x-z||^2 = 8):");
  console.log(`  linear                     = ${linearKernel(x, z)}  (expect 11)`);
  console.log(
    `  polynomial g=0.5 c=1 d=2   = ${polynomialKernel({ gamma: 0.5, coef0: 1, degree: 2 })(x, z)}  (expect 42.25)`,
  );
  console.log(
    `  RBF gamma=0.5              = ${rbfKernel({ gamma: 0.5 })(x, z).toFixed(6)}  (expect e^-4 = 0.018316)`,
  );
  console.log(
    `  sigmoid g=0.1 c=0          = ${sigmoidKernel({ gamma: 0.1, coef0: 0 })(x, z).toFixed(6)}  (expect tanh(1.1) = 0.800499)`,
  );
}

function main(): void {
  const command = process.argv[2] ?? "demo";
  if (command !== "demo") {
    console.error(`unknown command '${command}'; use: demo`);
    process.exit(2);
  }
  handValues();
  compareKernels("XOR (label = sign(x1*x2))", xorData());
  compareKernels("Concentric circles", circlesData());
  compareKernels("Two moons", moonsData());
  psdChecks(xorData());
  sweep(moonsData());
}

main();
