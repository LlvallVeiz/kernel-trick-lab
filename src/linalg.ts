/** Small dense linear algebra, from scratch: Gaussian elimination with
 * partial pivoting (the dual solver) and Cholesky factorization (the PSD
 * test — a symmetric matrix is positive definite iff Cholesky completes). */

/** Solve A x = b for square A. Throws on a (numerically) singular matrix. */
export function solveLinearSystem(aIn: number[][], bIn: number[]): number[] {
  const n = aIn.length;
  const a = aIn.map((row) => [...row]);
  const b = [...bIn];
  for (let col = 0; col < n; col++) {
    // Partial pivoting: swap in the largest-magnitude entry in this column.
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(a[r]![col]!) > Math.abs(a[pivot]![col]!)) pivot = r;
    }
    if (Math.abs(a[pivot]![col]!) < 1e-12) {
      throw new Error(`singular matrix: pivot ~0 at column ${col}`);
    }
    if (pivot !== col) {
      [a[col], a[pivot]] = [a[pivot]!, a[col]!];
      [b[col], b[pivot]] = [b[pivot]!, b[col]!];
    }
    for (let r = col + 1; r < n; r++) {
      const factor = a[r]![col]! / a[col]![col]!;
      if (factor === 0) continue;
      for (let c = col; c < n; c++) a[r]![c]! -= factor * a[col]![c]!;
      b[r]! -= factor * b[col]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r]!;
    for (let c = r + 1; c < n; c++) s -= a[r]![c]! * x[c]!;
    x[r] = s / a[r]![r]!;
  }
  return x;
}

/**
 * Cholesky factor L with A = L Lᵀ, or null if A is not positive definite
 * (a non-positive pivot is encountered). `tolerance` lets near-semidefinite
 * matrices pass: pivots in [-tolerance, 0] are clamped to 0.
 */
export function cholesky(a: number[][], tolerance = 0): number[][] | null {
  const n = a.length;
  const l: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = a[i]![j]!;
      for (let k = 0; k < j; k++) s -= l[i]![k]! * l[j]![k]!;
      if (i === j) {
        if (s < -tolerance) return null;
        l[i]![j] = Math.sqrt(Math.max(s, 0));
      } else {
        l[i]![j] = l[j]![j]! === 0 ? 0 : s / l[j]![j]!;
      }
    }
  }
  return l;
}
