import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, copyFileSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CapabilityPolicy, rng } from '../policy.mjs';
import { normalizeTask, candidateFeatures, validateModels, eligibleModels, SKILLS } from '../features.mjs';
import { syntheticCase } from '../train.mjs';
import { ModelRouter } from '../router.mjs';
import { dispatch } from '../providers.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
function fixture() {
  const path = mkdtempSync(join(tmpdir(), 'capability-router-test-'));
  mkdirSync(join(path, 'checkpoints'));
  copyFileSync(join(root, 'checkpoints/router.json'), join(path, 'checkpoints/router.json'));
  copyFileSync(join(root, 'models.json'), join(path, 'models.json'));
  return path;
}

test('policy gradients match finite differences for all parameters', () => {
  const model = new CapabilityPolicy({ inputSize: 3, hiddenSize: 3, loops: 2 });
  const features = [[0.2, -0.3, 1], [-0.8, 0.5, 0], [0.1, 0.7, -0.2]];
  const advantage = -0.7, entropyWeight = 0.03;
  const objective = () => {
    const result = model.forward(features), p = result.probabilities;
    return -advantage * Math.log(p[1]) + entropyWeight * p.reduce((s, v) => s + v * Math.log(v), 0);
  };
  model.zeroGrad(); model.backward(model.forward(features), 1, advantage, entropyWeight);
  for (const [key, values] of Object.entries(model.params)) for (let i = 0; i < values.length; i++) {
    const original = values[i], epsilon = 1e-5;
    values[i] = original + epsilon; const plus = objective();
    values[i] = original - epsilon; const minus = objective();
    values[i] = original;
    assert.ok(Math.abs((plus - minus) / (2 * epsilon) - model.grads[key][i]) < 1e-7, `${key}[${i}]`);
  }
});

test('scoring is invariant to model ordering and supports varying candidate counts', () => {
  const model = new CapabilityPolicy();
  assert.equal(model.parameterCount, 1224);
  const { features } = syntheticCase(rng(42));
  const first = model.forward(features), reversed = model.forward([...features].reverse());
  first.probabilities.forEach((v, i) => assert.ok(Math.abs(v - reversed.probabilities.at(-1 - i)) < 1e-12));
  assert.deepEqual(model.forward([features[0]]).probabilities, [1]);
  assert.throws(() => new CapabilityPolicy({ hiddenSize: 40000 }), /fewer than 1 billion/);
  assert.throws(() => model.forward([[NaN]]));
});

test('structured requirements and hard constraints override text defaults', () => {
  const models = validateModels(JSON.parse(readFileSync(join(root, 'models.json'), 'utf8')).models);
  const task = normalizeTask({ prompt: 'Write code', requirements: { translation: 1 }, mode: 'local', maxCostPer1k: 0 });
  assert.deepEqual(task.requirements, [0, 0, 0, 0, 0, 1]);
  assert.ok(eligibleModels(task, models).every(m => m.provider === 'ollama' && m.costPer1k === 0));
  assert.equal(candidateFeatures(task, models[0]).length, 25);
  assert.throws(() => normalizeTask({ prompt: 'x', requirements: [0, 0, 0, 0, 0, 0] }));
  assert.throws(() => normalizeTask({ prompt: 'x', preferences: { speed: NaN } }));
});

test('saved bootstrap improves on random on independent simulator cases', () => {
  const report = JSON.parse(readFileSync(join(root, 'checkpoints/training-report.json'), 'utf8'));
  assert.equal(report.parameters, 1224);
  assert.ok(report.after.simulatorBestChoiceRate > 0.75);
  assert.ok(report.after.learnedMeanReward > report.after.uniformRandomMeanReward + 0.15);
  assert.ok(report.after.meanRegret < report.before.meanRegret);
});

test('routing respects modes; feedback updates weights once and persists across restarts', () => {
  const path = fixture();
  try {
    const router = new ModelRouter(path);
    const event = router.route({ prompt: 'Fix my Python code', mode: 'local' }, { explore: true, random: () => 0 });
    assert.equal(event.selected.provider, 'ollama');
    const prior = Array.from(router.model.params.readout);
    const feedback = router.feedback(event.id, 0.1);
    assert.equal(feedback.trained, true);
    assert.equal(feedback.capabilitiesUpdated, false);
    assert.notDeepEqual(Array.from(router.model.params.readout), prior);
    assert.throws(() => router.feedback(event.id, 1), /already has feedback/);
    const reloaded = new ModelRouter(path);
    assert.deepEqual(reloaded.model.params, router.model.params);
    assert.deepEqual(reloaded.model.m, router.model.m);
    assert.throws(() => reloaded.feedback(event.id, 1), /already has feedback/);
    const greedy = router.route('Write a short story', { explore: false });
    assert.equal(router.feedback(greedy.id, 1).trained, false);
  } finally { rmSync(path, { recursive: true }); }
});

test('Ollama adapter sends the chosen task and does not load multiple models', async () => {
  let call;
  const result = await dispatch({ provider: 'ollama', model: 'test-small', baseUrl: 'http://127.0.0.1:11434' }, 'hello', {
    fetchImpl: async (url, options) => { call = { url, options }; return { ok: true, json: async () => ({ response: 'world', eval_count: 1 }) }; },
  });
  assert.equal(call.url, 'http://127.0.0.1:11434/api/generate');
  const body = JSON.parse(call.options.body);
  assert.equal(body.prompt, 'hello'); assert.equal(body.model, 'test-small'); assert.equal(body.keep_alive, 0);
  assert.equal(result.text, 'world');
  await assert.rejects(() => dispatch({ demo: true }, 'hello'), /Configure/);
});

test('API adapter handles OpenAI-compatible requests and provider failures', async () => {
  let body, headers;
  const model = { provider: 'openai-compatible', model: 'test-model', apiKeyEnv: null, baseUrl: 'http://127.0.0.1:1234/v1', requestOptions: { max_tokens: 128 } };
  const result = await dispatch(model, 'task', { fetchImpl: async (_, options) => { body = JSON.parse(options.body); headers = options.headers; return { ok: true, json: async () => ({ choices: [{ message: { content: 'answer' } }] }) }; } });
  assert.equal(body.max_tokens, 128); assert.equal(body.max_completion_tokens, undefined);
  assert.equal(body.messages[0].content, 'task'); assert.equal(result.text, 'answer');
  assert.equal(headers.Authorization, undefined);
  await assert.rejects(() => dispatch(model, 'task', { fetchImpl: async () => ({ ok: false, status: 401 }) }), /HTTP 401/);
});

test('dispatch runs once and real output feedback calibrates capability estimates', async () => {
  const path = fixture();
  try {
    const configPath = join(path, 'models.json');
    const config = JSON.parse(readFileSync(configPath, 'utf8'));
    config.models = [{ ...config.models[0], demo: false, model: 'test-model' }];
    writeFileSync(configPath, JSON.stringify(config));
    let calls = 0;
    const router = new ModelRouter(path, { fetchImpl: async () => { calls++; return { ok: true, json: async () => ({ response: 'answer' }) }; } });
    const event = router.route('Fix Python code', { explore: true });
    const before = router.models()[0].capabilities.coding;
    assert.equal((await router.run(event.id)).execution, 'completed');
    await router.run(event.id);
    assert.equal(calls, 1);
    assert.equal(router.feedback(event.id, 0).capabilitiesUpdated, true);
    assert.ok(router.models()[0].capabilities.coding < before);
    assert.equal(router.models()[0].capabilities.math, config.models[0].capabilities.math);
  } finally { rmSync(path, { recursive: true }); }
});
