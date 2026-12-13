export const SKILLS = ['coding', 'reasoning', 'math', 'writing', 'knowledge', 'translation'];
export const FEATURE_VERSION = 1;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const costFeature = dollars => clamp(Math.log1p(dollars * 1000) / 7, 0, 1);
export const latencyFeature = ms => clamp(Math.log1p(ms / 100) / 7, 0, 1);

// Transparent keyword extractor, not a pretrained language model. Structured
// skill requirements override it for ambiguous prompts and other languages.
export function inferSkills(text) {
  const patterns = [
    /\b(code|coding|python|javascript|typescript|function|debug|sql|program|algorithm|api|rust|compile|software)\b/gi,
    /\b(reason|reasoning|logic|prove|analy[sz]e|compare|plan|solve|strategy|deduce)\b/gi,
    /\b(math|calculate|equation|integral|algebra|geometry|probability|arithmetic|multiply|divide|sum)\b|\d\s*[+*/=]\s*\d/gi,
    /\b(write|writing|story|poem|email|essay|rewrite|draft|creative|summari[sz]e|article)\b/gi,
    /\b(explain|what|who|when|where|history|science|fact|define|describe|information)\b/gi,
    /\b(translate|translation|spanish|french|hindi|german|chinese|japanese|language)\b/gi,
  ];
  const counts = patterns.map(pattern => (text.match(pattern) ?? []).length);
  if (counts.every(v => v === 0)) return SKILLS.map(() => 1 / SKILLS.length);
  const sum = counts.reduce((a, b) => a + b, 0);
  return counts.map(v => v / sum);
}

export function normalizeTask(input) {
  const raw = typeof input === 'string' ? { prompt: input } : input;
  if (!raw || typeof raw.prompt !== 'string' || !raw.prompt.trim() || raw.prompt.length > 32000) throw new Error('Task needs a prompt of 1–32000 characters');
  let requirements = raw.requirements ?? inferSkills(raw.prompt);
  if (!Array.isArray(requirements)) requirements = SKILLS.map(s => requirements[s] ?? 0);
  if (requirements.length !== 6 || !requirements.every(v => Number.isFinite(v) && v >= 0 && v <= 1) || !requirements.some(v => v > 0)) throw new Error('Supply six skill weights in [0,1], with at least one positive');
  const sum = requirements.reduce((a, b) => a + b, 0);
  requirements = requirements.map(v => v / sum);
  const preferences = { quality: 1, cost: 0.15, speed: 0.15, ...raw.preferences };
  if (!['quality', 'cost', 'speed'].every(k => Number.isFinite(preferences[k]) && preferences[k] >= 0 && preferences[k] <= 2)) throw new Error('Preference weights must be in [0,2]');
  const mode = raw.mode ?? 'both';
  if (!['local', 'cloud', 'both'].includes(mode)) throw new Error('mode must be local, cloud, or both');
  for (const key of ['maxCostPer1k', 'maxLatencyMs']) if (raw[key] !== undefined && (!Number.isFinite(raw[key]) || raw[key] < 0)) throw new Error(`${key} must be nonnegative`);
  return { prompt: raw.prompt.trim(), requirements, preferences, mode, ...(raw.maxCostPer1k !== undefined && { maxCostPer1k: raw.maxCostPer1k }), ...(raw.maxLatencyMs !== undefined && { maxLatencyMs: raw.maxLatencyMs }) };
}

export function validateModels(models) {
  if (!Array.isArray(models) || !models.length || models.length > 128) throw new Error('Configure 1–128 models');
  const ids = new Set();
  for (const model of models) {
    if (typeof model.id !== 'string' || !model.id || ids.has(model.id)) throw new Error('Each model needs a unique id');
    ids.add(model.id);
    if (!['ollama', 'openai-compatible'].includes(model.provider)) throw new Error(`Unsupported provider for ${model.id}`);
    if (!model.capabilities || !SKILLS.every(s => Number.isFinite(model.capabilities[s]) && model.capabilities[s] >= 0 && model.capabilities[s] <= 1)) throw new Error(`Six capability ratings in [0,1] required for ${model.id}`);
    if (!Number.isFinite(model.costPer1k) || model.costPer1k < 0 || !Number.isFinite(model.latencyMs) || model.latencyMs < 0) throw new Error('Cost and latency must be nonnegative');
    if (typeof model.model !== 'string' || !model.model || typeof model.baseUrl !== 'string') throw new Error('Each model needs model and baseUrl');
    const url = new URL(model.baseUrl);
    if (url.protocol !== 'https:' && !(url.protocol === 'http:' && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname))) throw new Error('Use HTTPS for cloud endpoints or HTTP on localhost');
  }
  return models;
}

export function eligibleModels(task, models) {
  return models.filter(model => model.enabled !== false &&
    (task.mode === 'both' || (task.mode === 'local' ? model.provider === 'ollama' : model.provider !== 'ollama')) &&
    (task.maxCostPer1k === undefined || model.costPer1k <= task.maxCostPer1k) &&
    (task.maxLatencyMs === undefined || model.latencyMs <= task.maxLatencyMs));
}

export function candidateFeatures(task, model) {
  const req = task.requirements, caps = SKILLS.map(s => model.capabilities[s]);
  const products = req.map((v, i) => v * caps[i]);
  const fit = products.reduce((a, b) => a + b, 0);
  const deficit = req.reduce((s, v, i) => s + v * (1 - caps[i]) ** 2, 0);
  return [...req, ...caps, ...products, fit, deficit, costFeature(model.costPer1k), latencyFeature(model.latencyMs), task.preferences.quality, task.preferences.cost, task.preferences.speed];
}

// Bootstrap simulator utility. These ratings are assumptions, NOT measured
// evaluations of any provider. Only the chosen candidate's reward is trained on.
export function simulatedReward(task, model) {
  const x = candidateFeatures(task, model);
  return task.preferences.quality * (x[18] - 0.15 * x[19]) - task.preferences.cost * x[20] - task.preferences.speed * x[21];
}
