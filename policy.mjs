// From-scratch shared recurrent scorer. The same weights score every candidate,
// so candidate ordering and candidate count do not change individual scores.
import { readFileSync, writeFileSync } from 'node:fs';

export function rng(seed = 42) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 15), z | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

export function sample(probabilities, random = Math.random) {
  let x = random();
  for (let i = 0; i < probabilities.length; i++) { x -= probabilities[i]; if (x < 0) return i; }
  return probabilities.length - 1;
}

export class CapabilityPolicy {
  constructor({ inputSize = 25, hiddenSize = 24, loops = 2, seed = 42 } = {}) {
    if (![inputSize, hiddenSize, loops].every(v => Number.isSafeInteger(v) && v > 0)) throw new Error('Architecture dimensions must be positive integers');
    const count = inputSize * hiddenSize + hiddenSize ** 2 + hiddenSize * 2;
    if (!Number.isSafeInteger(count) || count >= 1e9) throw new Error('Model must have fewer than 1 billion parameters');
    if (count > 2e6 || loops > 16) throw new Error('CPU reference implementation limit exceeded');
    this.config = { inputSize, hiddenSize, loops, seed };
    this.parameterCount = count;
    this.params = {}; this.grads = {}; this.m = {}; this.v = {}; this.step = 0;
    const random = rng(seed);
    for (const [key, n, scale] of [
      ['input', inputSize * hiddenSize, Math.sqrt(3 / inputSize)],
      ['recurrent', hiddenSize ** 2, Math.sqrt(3 / hiddenSize) * 0.4],
      ['bias', hiddenSize, 0], ['readout', hiddenSize, 0.1],
    ]) {
      this.params[key] = Float64Array.from({ length: n }, () => (2 * random() - 1) * scale);
      this.grads[key] = new Float64Array(n); this.m[key] = new Float64Array(n); this.v[key] = new Float64Array(n);
    }
  }

  forward(candidates) {
    if (!Array.isArray(candidates) || !candidates.length || candidates.length > 128) throw new Error('Supply between 1 and 128 eligible models');
    const { inputSize: D, hiddenSize: H, loops: K } = this.config;
    const p = this.params;
    const traces = candidates.map(features => {
      if (features.length !== D || !Array.from(features).every(Number.isFinite)) throw new Error(`Expected ${D} finite features per candidate`);
      const states = [new Float64Array(H)];
      for (let t = 0; t < K; t++) {
        const prev = states.at(-1), h = new Float64Array(H);
        for (let j = 0; j < H; j++) {
          let z = p.bias[j];
          for (let i = 0; i < D; i++) z += p.input[j * D + i] * features[i];
          for (let i = 0; i < H; i++) z += p.recurrent[j * H + i] * prev[i];
          h[j] = Math.tanh(z);
        }
        states.push(h);
      }
      return { features, states, score: states.at(-1).reduce((sum, h, i) => sum + h * p.readout[i], 0) };
    });
    const max = Math.max(...traces.map(t => t.score));
    const exps = traces.map(t => Math.exp(t.score - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return { traces, probabilities: exps.map(v => v / sum) };
  }

  zeroGrad() { Object.values(this.grads).forEach(g => g.fill(0)); }

  backward(result, action, advantage, entropyWeight = 0.01) {
    if (!Number.isInteger(action) || action < 0 || action >= result.traces.length || !Number.isFinite(advantage)) throw new Error('Invalid policy-gradient sample');
    const { inputSize: D, hiddenSize: H, loops: K } = this.config;
    const p = this.params, g = this.grads, probs = result.probabilities;
    const log = v => Math.log(Math.max(v, 1e-15));
    const expectedLog = probs.reduce((s, v) => s + v * log(v), 0);
    result.traces.forEach(({ features, states }, a) => {
      const ds = advantage * (probs[a] - Number(a === action)) + entropyWeight * probs[a] * (log(probs[a]) - expectedLog);
      const dh = new Float64Array(H);
      for (let j = 0; j < H; j++) { g.readout[j] += ds * states[K][j]; dh[j] = ds * p.readout[j]; }
      let hiddenGrad = dh;
      for (let t = K; t >= 1; t--) {
        const previousGrad = new Float64Array(H);
        for (let j = 0; j < H; j++) {
          const dz = hiddenGrad[j] * (1 - states[t][j] ** 2);
          g.bias[j] += dz;
          for (let i = 0; i < D; i++) g.input[j * D + i] += dz * features[i];
          for (let i = 0; i < H; i++) {
            g.recurrent[j * H + i] += dz * states[t - 1][i];
            previousGrad[i] += dz * p.recurrent[j * H + i];
          }
        }
        hiddenGrad = previousGrad;
      }
    });
  }

  update(batchSize = 1, learningRate = 0.001) {
    let norm = 0;
    for (const g of Object.values(this.grads)) for (const v of g) norm += (v / batchSize) ** 2;
    if (!Number.isFinite(norm)) throw new Error('Non-finite gradient');
    const scale = Math.min(1, 1 / (Math.sqrt(norm) + 1e-12)) / batchSize;
    const step = ++this.step;
    for (const key of Object.keys(this.params)) {
      const p = this.params[key], g = this.grads[key], m = this.m[key], v = this.v[key];
      for (let i = 0; i < p.length; i++) {
        const grad = g[i] * scale;
        m[i] = 0.9 * m[i] + 0.1 * grad; v[i] = 0.999 * v[i] + 0.001 * grad ** 2;
        p[i] -= learningRate * (m[i] / (1 - 0.9 ** step)) / (Math.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8);
      }
    }
  }

  save(path, metadata = {}) {
    const arrays = group => Object.fromEntries(Object.entries(group).map(([k, v]) => [k, Array.from(v)]));
    writeFileSync(path, JSON.stringify({ format: 'capability-router-v1', config: this.config, parameterCount: this.parameterCount,
      params: arrays(this.params), optimizer: { step: this.step, m: arrays(this.m), v: arrays(this.v) }, metadata }));
  }

  static load(path) {
    const saved = JSON.parse(readFileSync(path, 'utf8'));
    if (saved.format !== 'capability-router-v1') throw new Error('Unsupported checkpoint');
    const model = new CapabilityPolicy(saved.config);
    if (saved.parameterCount !== model.parameterCount) throw new Error('Parameter count mismatch');
    for (const [target, source] of [[model.params, saved.params], [model.m, saved.optimizer?.m], [model.v, saved.optimizer?.v]]) {
      for (const [key, values] of Object.entries(target)) {
        if (!Array.isArray(source?.[key]) || source[key].length !== values.length || !source[key].every(Number.isFinite)) throw new Error('Invalid checkpoint arrays');
        values.set(source[key]);
      }
    }
    if (!Number.isSafeInteger(saved.optimizer.step) || saved.optimizer.step < 0) throw new Error('Invalid optimizer step');
    model.step = saved.optimizer.step;
    return { model, metadata: saved.metadata ?? {} };
  }
}
