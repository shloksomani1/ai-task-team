// Text-only dispatch. API secrets stay in environment variables on the server.
export async function dispatch(model, prompt, { fetchImpl = fetch, maxTokens = 512, format } = {}) {
  if (model.demo || model.model === 'CHANGE_ME') throw new Error('Configure this profile in models.json and set demo:false before running it');
  if (typeof prompt !== 'string' || !prompt.trim()) throw new Error('A nonempty prompt is required');
  const base = model.baseUrl.replace(/\/+$/, '');
  const headers = { 'Content-Type': 'application/json' };
  let url, body;
  if (model.provider === 'ollama') {
    url = `${base}/api/generate`;
    body = { model: model.model, prompt, stream: false, keep_alive: 0, ...(format ? { format } : {}), options: { num_predict: maxTokens, num_ctx: 2048, temperature: model.temperature ?? 0.1, repeat_penalty: model.repeatPenalty ?? 1.15, repeat_last_n: 96, ...(model.providerOptions ?? {}) } };
  } else if (model.provider === 'openai-compatible') {
    const key = model.apiKeyEnv === null ? undefined : process.env[model.apiKeyEnv ?? 'OPENAI_API_KEY'];
    if (!key && model.apiKeyEnv !== null) throw new Error(`Set the ${model.apiKeyEnv ?? 'OPENAI_API_KEY'} environment variable`);
    if (key) headers.Authorization = `Bearer ${key}`;
    url = `${base}/chat/completions`;
    // requestOptions lets providers select their token-limit field without
    // changing this adapter. The prompt and selected model cannot be overridden.
    body = { max_completion_tokens: maxTokens, ...model.requestOptions, model: model.model, messages: [{ role: 'user', content: prompt }], stream: false };
    if (model.requestOptions?.max_tokens !== undefined) delete body.max_completion_tokens;
  } else throw new Error('Unsupported provider');
  const started = Date.now();
  const response = await fetchImpl(url, { method: 'POST', headers, body: JSON.stringify(body), signal: AbortSignal.timeout(model.timeoutMs ?? 1_200_000) });
  if (!response.ok) {
    const detail = typeof response.text === 'function' ? (await response.text()).slice(0, 500) : '';
    throw new Error(`Provider returned HTTP ${response.status}: ${detail}`);
  }
  const data = await response.json();
  const text = model.provider === 'ollama' ? data.response : data.choices?.[0]?.message?.content;
  if (typeof text !== 'string' || !text.trim()) throw new Error('Provider returned no text; check token limits and provider options');
  return { text, latencyMs: Date.now() - started, usage: data.usage ?? (data.eval_count !== undefined ? { outputTokens: data.eval_count, inputTokens: data.prompt_eval_count } : undefined) };
}
