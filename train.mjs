import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { CapabilityPolicy, rng, sample } from './policy.mjs';
import { SKILLS, FEATURE_VERSION, candidateFeatures, simulatedReward } from './features.mjs';

export function syntheticCase(random) {
  const requirements = SKILLS.map(() => random() < 0.35 ? random() + 0.1 : 0);
  if (!requirements.some(Boolean)) requirements[Math.floor(random() * 6)] = 1;
  const sum = requirements.reduce((a, b) => a + b, 0);
  const task = { requirements: requirements.map(v => v / sum), preferences: { quality: 0.5 + random(), cost: random(), speed: random() } };
  const models = Array.from({ length: 2 + Math.floor(random() * 7) }, () => ({
    capabilities: Object.fromEntries(SKILLS.map(s => [s, 0.1 + 0.9 * random()])),
    costPer1k: random() < 0.25 ? 0 : Math.exp(-8 + 6 * random()), latencyMs: 200 + 29800 * random(),
  }));
  return { task, models, features: models.map(m => candidateFeatures(task, m)) };
}

export function benchmark(model, count = 2000) {
  const random = rng(20261213);
  let learnedReward = 0, randomReward = 0, oracleReward = 0, topChoice = 0;
  for (let i = 0; i < count; i++) {
    const { task, models, features } = syntheticCase(random);
    const rewards = models.map(m => simulatedReward(task, m));
    const { probabilities } = model.forward(features);
    const chosen = probabilities.indexOf(Math.max(...probabilities));
    const best = Math.max(...rewards);
    learnedReward += rewards[chosen];
    randomReward += rewards.reduce((a, b) => a + b, 0) / rewards.length;
    oracleReward += best;
    topChoice += Number(rewards[chosen] === best);
  }
  return { cases: count, learnedMeanReward: learnedReward / count, uniformRandomMeanReward: randomReward / count, oracleMeanReward: oracleReward / count,
    simulatorBestChoiceRate: topChoice / count, meanRegret: (oracleReward - learnedReward) / count };
}

export function train({ batches = 1600, batchSize = 32, seed = 42 } = {}) {
  const model = new CapabilityPolicy({ seed });
  const random = rng(seed + 1);
  const before = benchmark(model);
  let baseline = 0;
  const history = [];
  for (let batch = 1; batch <= batches; batch++) {
    model.zeroGrad();
    let rewardSum = 0;
    for (let i = 0; i < batchSize; i++) {
      const { task, models, features } = syntheticCase(random);
      const result = model.forward(features);
      const action = sample(result.probabilities, random);
      const reward = simulatedReward(task, models[action]);
      model.backward(result, action, reward - baseline, 0.01);
      rewardSum += reward;
    }
    model.update(batchSize, 0.001);
    baseline = 0.95 * baseline + 0.05 * rewardSum / batchSize;
    if (batch === 1 || batch % 200 === 0 || batch === batches) {
      history.push({ batch, meanSampledReward: rewardSum / batchSize });
      console.log(JSON.stringify(history.at(-1)));
    }
  }
  return { model, baseline, report: { featureVersion: FEATURE_VERSION, parameters: model.parameterCount, algorithm: 'Contextual-bandit REINFORCE with EMA baseline and entropy exploration; Adam; global gradient clipping', seed, batches, batchSize, trainingDecisions: batches * batchSize, before, after: benchmark(model), history,
    limitation: 'Trained on synthetic task and capability profiles. Scores do not measure actual LLM accuracy; feedback on real outputs is needed. Text features use editable keyword rules.' } };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  mkdirSync('checkpoints', { recursive: true });
  const started = Date.now();
  const { model, baseline, report } = train();
  report.elapsedSeconds = (Date.now() - started) / 1000;
  model.save('checkpoints/router.json', { featureVersion: FEATURE_VERSION, baseline, feedbackCount: 0, bootstrap: 'synthetic' });
  writeFileSync('checkpoints/training-report.json', JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ parameters: model.parameterCount, after: report.after, seconds: report.elapsedSeconds }));
}
