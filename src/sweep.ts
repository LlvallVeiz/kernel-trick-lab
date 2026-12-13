import type { Dataset } from "./data";
import { KernelRidgeClassifier } from "./kernel-ridge";
import { rbfKernel } from "./kernels";

export interface SweepRow {
  gamma: number;
  lambda: number;
  /** C = 1/lambda, the SVM-style regularization knob. */
  c: number;
  trainAccuracy: number;
  testAccuracy: number;
}

/** Grid sweep over RBF gamma and regularization lambda (= 1/C). */
export function sweepRbf(
  train: Dataset,
  test: Dataset,
  gammas: number[],
  lambdas: number[],
): SweepRow[] {
  const rows: SweepRow[] = [];
  for (const gamma of gammas) {
    for (const lambda of lambdas) {
      const model = new KernelRidgeClassifier(rbfKernel({ gamma }), lambda).fit(
        train.x,
        train.y,
      );
      rows.push({
        gamma,
        lambda,
        c: 1 / lambda,
        trainAccuracy: model.accuracy(train.x, train.y),
        testAccuracy: model.accuracy(test.x, test.y),
      });
    }
  }
  return rows;
}

export function bestRow(rows: SweepRow[]): SweepRow {
  return rows.reduce((best, row) => (row.testAccuracy > best.testAccuracy ? row : best));
}
