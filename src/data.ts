import { Rng } from "./rng";

/** Deterministic synthetic 2-D classification problems, labels in {-1, +1}.
 * Each is chosen because a linear boundary provably cannot solve it. */

export interface Dataset {
  x: number[][];
  y: number[];
}

/** XOR: four Gaussian blobs at (±1, ±1); label = sign(x1 * x2).
 * No line separates the classes — the classic Minsky & Papert example. */
export function xorData(seed = 42, perBlob = 50, noise = 0.35): Dataset {
  const rng = new Rng(seed);
  const centers: Array<[number, number]> = [
    [1, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
  ];
  const x: number[][] = [];
  const y: number[] = [];
  for (const [cx, cy] of centers) {
    for (let i = 0; i < perBlob; i++) {
      x.push([cx + noise * rng.gaussian(), cy + noise * rng.gaussian()]);
      y.push(cx * cy > 0 ? 1 : -1);
    }
  }
  return { x, y };
}

/** Concentric circles: inner disc (+1) inside a ring (-1).
 * Needs a radial feature — RBF's home turf. */
export function circlesData(seed = 42, n = 300, noise = 0.08): Dataset {
  const rng = new Rng(seed);
  const x: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const inner = i % 2 === 0;
    const angle = 2 * Math.PI * rng.next();
    const radius = inner ? 0.45 * Math.sqrt(rng.next()) : 1.0 + 0.12 * rng.gaussian();
    x.push([
      radius * Math.cos(angle) + noise * rng.gaussian(),
      radius * Math.sin(angle) + noise * rng.gaussian(),
    ]);
    y.push(inner ? 1 : -1);
  }
  return { x, y };
}

/** Two interleaving half-moons, the standard nonlinear toy. */
export function moonsData(seed = 42, n = 300, noise = 0.12): Dataset {
  const rng = new Rng(seed);
  const x: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const upper = i % 2 === 0;
    const angle = Math.PI * rng.next();
    const px = Math.cos(angle);
    const py = Math.sin(angle);
    if (upper) {
      x.push([px + noise * rng.gaussian(), py + noise * rng.gaussian()]);
      y.push(1);
    } else {
      x.push([1 - px + noise * rng.gaussian(), 0.5 - py + noise * rng.gaussian()]);
      y.push(-1);
    }
  }
  return { x, y };
}

/** Deterministic train/test split (every `stride`-th point goes to test). */
export function split(data: Dataset, stride = 4): { train: Dataset; test: Dataset } {
  const train: Dataset = { x: [], y: [] };
  const test: Dataset = { x: [], y: [] };
  data.x.forEach((row, i) => {
    const target = i % stride === stride - 1 ? test : train;
    target.x.push(row);
    target.y.push(data.y[i]!);
  });
  return { train, test };
}
