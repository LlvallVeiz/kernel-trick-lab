/**
 * Kernel functions K(x, z) = <phi(x), phi(z)> — inner products in a feature
 * space we never construct explicitly. That is the whole trick: algorithms
 * that only touch data through inner products (ridge regression, SVM,
 * perceptron) can run in a rich, even infinite-dimensional, feature space
 * at the cost of one kernel evaluation per pair.
 */

export type KernelName = "linear" | "polynomial" | "rbf" | "sigmoid";

export interface KernelParams {
  /** Scale on the inner product (polynomial / sigmoid / RBF width). */
  gamma?: number;
  /** Constant term (polynomial / sigmoid). */
  coef0?: number;
  /** Polynomial degree. */
  degree?: number;
}

export type KernelFn = (x: number[], z: number[]) => number;

export function dot(x: number[], z: number[]): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i]! * z[i]!;
  return s;
}

export function squaredDistance(x: number[], z: number[]): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) {
    const d = x[i]! - z[i]!;
    s += d * d;
  }
  return s;
}

/** K(x,z) = x·z — no feature map, the baseline that fails on XOR. */
export const linearKernel: KernelFn = (x, z) => dot(x, z);

/**
 * K(x,z) = (gamma * x·z + coef0)^degree.
 * Degree 2 on 2-D input implicitly uses all monomials up to x1*x2 — exactly
 * the feature that makes XOR linearly separable.
 */
export function polynomialKernel(params: KernelParams = {}): KernelFn {
  const gamma = params.gamma ?? 1;
  const coef0 = params.coef0 ?? 1;
  const degree = params.degree ?? 2;
  return (x, z) => Math.pow(gamma * dot(x, z) + coef0, degree);
}

/**
 * K(x,z) = exp(-gamma * ||x-z||^2), the Gaussian RBF kernel.
 * Feature space is infinite-dimensional; gamma sets the length scale
 * (large gamma = very local bumps, small gamma = very smooth).
 */
export function rbfKernel(params: KernelParams = {}): KernelFn {
  const gamma = params.gamma ?? 0.5;
  return (x, z) => Math.exp(-gamma * squaredDistance(x, z));
}

/**
 * K(x,z) = tanh(gamma * x·z + coef0). Included for completeness and as a
 * cautionary tale: it is NOT positive semidefinite for all parameters, so
 * the Gram-matrix check in gram.ts can (correctly) reject it.
 */
export function sigmoidKernel(params: KernelParams = {}): KernelFn {
  const gamma = params.gamma ?? 1;
  const coef0 = params.coef0 ?? 0;
  return (x, z) => Math.tanh(gamma * dot(x, z) + coef0);
}

export function makeKernel(name: KernelName, params: KernelParams = {}): KernelFn {
  switch (name) {
    case "linear":
      return linearKernel;
    case "polynomial":
      return polynomialKernel(params);
    case "rbf":
      return rbfKernel(params);
    case "sigmoid":
      return sigmoidKernel(params);
  }
}
