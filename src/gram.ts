import { cholesky } from "./linalg";
import type { KernelFn } from "./kernels";

/** Gram matrix K[i][j] = K(x_i, x_j). Symmetric by construction. */
export function gramMatrix(x: number[][], kernel: KernelFn): number[][] {
  const n = x.length;
  const k: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const v = kernel(x[i]!, x[j]!);
      k[i]![j] = v;
      k[j]![i] = v;
    }
  }
  return k;
}

/** Cross-kernel matrix between two sets: K[i][j] = K(a_i, b_j). */
export function crossKernel(a: number[][], b: number[][], kernel: KernelFn): number[][] {
  return a.map((row) => b.map((other) => kernel(row, other)));
}

export interface PsdReport {
  /** True if K is PSD up to float noise (Cholesky succeeds with jitter <= 1e-6). */
  isPsd: boolean;
  /**
   * Smallest diagonal jitter that makes Cholesky succeed. For a valid
   * kernel this is ~0 (rounding only); for an indefinite Gram matrix it is
   * at least |lambda_min|, i.e. macroscopically large.
   */
  requiredJitter: number;
  /** Most negative pivot seen in a raw Cholesky attempt (diagnostic). */
  minPivot: number;
}

/**
 * Mercer's condition in practice: a valid kernel's Gram matrix must be
 * positive semidefinite for every dataset. Plain Cholesky is a fragile test
 * for near-singular Gram matrices (150 similar points => eigenvalues at
 * 1e-12, pivots drowned in rounding), so instead we escalate a diagonal
 * jitter: K + jitter*I is PD iff jitter > -lambda_min. A valid kernel
 * needs jitter ~1e-10; the sigmoid kernel below needs > 0.1, which is the
 * signature of a genuinely negative eigenvalue, not rounding.
 */
export function checkPsd(gram: number[][]): PsdReport {
  const n = gram.length;
  let requiredJitter = Infinity;
  for (const jitter of [0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1, 2]) {
    const shifted = gram.map((row, i) => row.map((v, j) => v + (i === j ? jitter : 0)));
    if (cholesky(shifted) !== null) {
      requiredJitter = jitter;
      break;
    }
  }

  // Diagnostic: most negative pivot of a raw (unjittered) attempt, stopping
  // at the first clearly-negative pivot (continuing past it only amplifies
  // rounding through the clamped square roots).
  let minPivot = Infinity;
  const l: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  outer: for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = gram[i]![j]!;
      for (let k = 0; k < j; k++) s -= l[i]![k]! * l[j]![k]!;
      if (i === j) {
        minPivot = Math.min(minPivot, s);
        if (s < -1e-7) break outer;
        l[i]![j] = Math.sqrt(Math.max(s, 0));
      } else {
        l[i]![j] = l[j]![j]! === 0 ? 0 : s / l[j]![j]!;
      }
    }
  }

  return { isPsd: requiredJitter <= 1e-6, requiredJitter, minPivot };
}
