import { gramMatrix } from "./gram";
import { solveLinearSystem } from "./linalg";
import type { KernelFn } from "./kernels";

/**
 * Kernel ridge regression, solved in the dual.
 *
 * Primal:  min_w  sum_i (y_i - <w, phi(x_i)>)^2 + lambda * ||w||^2
 * By the representer theorem w = sum_i alpha_i phi(x_i), and substituting
 * gives the dual system actually solved here:
 *
 *     (K + lambda * I) alpha = y,        f(x) = sum_i alpha_i K(x_i, x)
 *
 * phi is never constructed — only kernel evaluations appear. With labels
 * y in {-1, +1} and sign(f) as the prediction this is a least-squares
 * classifier (the LS-SVM family); lambda plays the role of 1/C.
 */
export class KernelRidgeClassifier {
  private trainX: number[][] = [];
  private alpha: number[] = [];

  constructor(
    private readonly kernel: KernelFn,
    private readonly lambda: number = 0.1,
  ) {}

  fit(x: number[][], y: number[]): this {
    const gram = gramMatrix(x, this.kernel);
    for (let i = 0; i < gram.length; i++) gram[i]![i]! += this.lambda;
    this.alpha = solveLinearSystem(gram, y);
    this.trainX = x;
    return this;
  }

  /** Raw decision values f(x) (before sign). */
  decision(x: number[][]): number[] {
    return x.map((row) => {
      let s = 0;
      for (let i = 0; i < this.trainX.length; i++) {
        s += this.alpha[i]! * this.kernel(this.trainX[i]!, row);
      }
      return s;
    });
  }

  predict(x: number[][]): number[] {
    return this.decision(x).map((v) => (v >= 0 ? 1 : -1));
  }

  accuracy(x: number[][], y: number[]): number {
    const pred = this.predict(x);
    let correct = 0;
    for (let i = 0; i < y.length; i++) if (pred[i] === y[i]) correct++;
    return correct / y.length;
  }

  /** Dual coefficients (one per training point; compare SVM support vectors). */
  coefficients(): number[] {
    return [...this.alpha];
  }
}
