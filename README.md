# Relay — AI work, shared

A working, from-scratch neural model that helps coordinate a task: it selects a coordinator, asks it to plan work items, dispatches those items to configured worker models, then asks the coordinator to combine their results. The coordinator/router policy has **1,224 parameters**, comfortably under 1 billion, and trains on this computer's CPU. Destination models are separate and can be larger.

## Start in one click

1. Install [Ollama](https://ollama.com/download) if it is not already on your computer.
2. Double-click **Start.bat**.
3. Relay opens in its own app window. Describe your task, review the coordinator choice, then click **Break down and start work**.

On first start, it checks the configured local models and downloads any that are missing. If the usual app port is busy, it automatically chooses another free port; the app window hides that local address. The coordinator is Qwen 2.5 0.5B (494 million parameters). The optional Llama 3.2 worker is larger and may take longer on a CPU-only computer. Node.js 20 or newer is needed; Codex's bundled Node is detected automatically when present. No `npm install` is required.

The included checkpoint is trained. You can start with the preconfigured Ollama models; add providers later by editing `models.json`. Planning happens in the coordinator; work items are sent to assigned workers and their outputs are combined. The page shows workflow progress while models work.

## Connect your models

Edit `models.json`. Each candidate has a model name, provider, endpoint, six capability ratings from 0 to 1, an estimated response latency in milliseconds, and your blended cost estimate in USD per 1,000 tokens. Set `demo` to `false` when configured. The server reloads model settings for each new task.

For Ollama, use `provider: "ollama"`, `baseUrl: "http://127.0.0.1:11434"`, and the exact installed model name. This computer is configured with `qwen2.5:0.5b` (494M parameters) as coordinator and `llama3.2:latest` (3.2B) as an optional worker. The coordinator is under 1B parameters; worker models are separate and may be larger. The adapter runs one model per call and requests unloading after each response. The coordinator plans two work items; workers process them in order; the coordinator combines their output. Initial capability ratings must come from your own evaluation; installed model names do not establish quality.

For a cloud or local OpenAI-compatible API, use `provider: "openai-compatible"`, its base URL ending before `/chat/completions`, the exact model identifier, and `apiKeyEnv` naming an environment variable. For example, set a key in the PowerShell session before starting the server:

```powershell
$env:OPENAI_API_KEY = "your-key"
node server.mjs
```

Keys stay in server environment variables. Do not put keys in model profiles. Set `apiKeyEnv: null` for a local compatible server without authentication. The generic adapter defaults to `max_completion_tokens: 512`; set `requestOptions: { "max_tokens": 512 }` for providers that require that field. Other JSON request options can go in that object. Native Anthropic Messages is not implemented; Claude needs an OpenAI-compatible gateway if used with this adapter. API calls use your configured provider account.

The six skills are `coding`, `reasoning`, `math`, `writing`, `knowledge`, and `translation`. Text detection uses simple English keyword rules. Select a skill in the interface or supply explicit weights for ambiguous tasks, non-English prompts, and mixed tasks. The neural model ranks candidates; it is not a pretrained language understanding model.

## Command line

```powershell
# Choose the highest-scoring candidate without calling it:
node cli.mjs route "Debug a Python function"

# Use structured task requirements and sample with exploration:
node cli.mjs route task.example.json --explore

# Route and explicitly execute the chosen model:
node cli.mjs route task.example.json --run

# Rate a saved choice: 0 = poor, 0.5 = okay, 1 = good:
node cli.mjs feedback EVENT_ID 1

# Check implementation and saved-model behavior:
node --test test/router.test.mjs
```

`mode` can restrict candidates to `local`, `cloud`, or `both`. Optional `maxCostPer1k` and `maxLatencyMs` filter on configured estimates; they are not billing or actual latency guarantees. A local OpenAI-compatible endpoint is currently grouped under API/cloud mode; only the Ollama adapter is grouped as local.

## How it learns

Each candidate receives 25 numeric features: six task requirements, six capability estimates, six requirement/capability products, aggregate fit and deficit, normalized cost and latency, and three user preference weights. The same recurrent scorer evaluates every candidate with a 24-unit tanh state, two processing passes, and a scalar readout. A softmax turns candidate scores into a policy. Candidate count is variable from 1 to 128, and changing order does not change individual scores. There is no attention, pretrained checkpoint, or language-model fine-tuning.

Bootstrap training uses a contextual-bandit form of **REINFORCE**: sample a model, receive only that model's simulated utility, subtract a baseline, and update the scorer with a policy gradient. It uses Adam, gradient clipping, and an entropy exploration term. Synthetic training does not send prompts to actual providers.

In learning mode, routing samples from 90% learned policy plus 10% uniform exploration. Feedback records the selection probability. Delayed feedback uses a current-policy/behavior-policy importance weight capped at 10, which reduces variance but introduces bias. Ratings from deterministic routing are recorded without a neural policy update because they lack exploratory support. Real completed responses also update per-model skill estimates using weighted ratings and the configured score as a prior of five observations. Attribution across multiple skills is a simple heuristic, not a causal capability measurement.

Weights, Adam state, calibration statistics, feedback IDs, and baseline persist in `checkpoints/router.json`. Task prompts and routing histories are saved locally in `data/events.jsonl`. Feedback is applied at most once per event. Successful HTTP calls are not automatically rewarded as high-quality answers. The interface can rate the appropriateness of a routing choice even before execution; that does not calibrate measured answer quality.

## Validation and limits

The saved training report contains 51,200 simulated training decisions and an independent 2,000-case benchmark. The trained policy chose the simulator's best candidate in **83.75%** of cases, with mean utility **0.3290**, compared with **0.0445** for uniform random selection and **0.3423** for the simulator oracle. These are simulated utility values, not LLM accuracy scores. This bootstrap is useful for exercising the system; reliable routing on your tasks needs actual evaluations and feedback.

The implementation tests check gradients numerically, candidate-order invariance, filtering, checkpoint persistence, duplicate-feedback protection, capability updates, and mocked provider request/response handling. Actual cloud model requests have not been tested with your credentials. Text-only, one task at a time; no decomposition, automatic tool use, image handling, fallback retries, or measured provider benchmark collection is included.

Retraining with `node train.mjs` overwrites the active checkpoint, including learned feedback and calibration. Back it up first if you want to preserve your online learning.

This is a custom implementation, not a claim of unprecedented architecture. Model routing and adaptive computation have prior research: [RouteLLM](https://arxiv.org/abs/2406.18665), [learning from bandit feedback](https://arxiv.org/abs/2510.07429), and [recurrent adaptive computation](https://arxiv.org/abs/1603.08983). Provider formats follow the [Ollama generation API](https://docs.ollama.com/api/generate), [OpenAI Chat API](https://developers.openai.com/api/reference/resources/chat), and [Gemini's OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai).
