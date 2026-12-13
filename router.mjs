import { readFileSync, mkdirSync, existsSync, appendFileSync, renameSync } from 'node:fs';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { CapabilityPolicy, sample } from './policy.mjs';
import { SKILLS, FEATURE_VERSION, normalizeTask, validateModels, eligibleModels, candidateFeatures, costFeature, latencyFeature } from './features.mjs';
import { dispatch } from './providers.mjs';

export class ModelRouter {
  constructor(directory, { fetchImpl = fetch } = {}) {
    this.directory = directory;
    this.checkpoint = join(directory, 'checkpoints', 'router.json');
    const { model, metadata } = CapabilityPolicy.load(this.checkpoint);
    if (metadata.featureVersion !== FEATURE_VERSION) throw new Error('Feature version mismatch; retrain checkpoint');
    this.model = model; this.metadata = metadata; this.fetchImpl = fetchImpl;
    mkdirSync(join(directory, 'data'), { recursive: true });
    this.events = new Map();
    this.log = join(directory, 'data', 'events.jsonl');
    if (existsSync(this.log)) {
      for (const line of readFileSync(this.log, 'utf8').split('\n').filter(Boolean)) {
        const event = JSON.parse(line); this.events.set(event.id, event);
      }
    }
    // If a crash followed the atomic weight save but preceded the log append,
    // the checkpoint's consumed IDs still prevent applying the same rating twice.
    this.consumed = new Set(metadata.consumedFeedbackIds ?? []);
  }

  models() {
    return validateModels(JSON.parse(readFileSync(join(this.directory, 'models.json'), 'utf8')).models).map(model => {
      const stats = this.metadata.capabilityStats?.[model.id];
      if (!stats) return model;
      const capabilities = { ...model.capabilities };
      for (const skill of SKILLS) if (stats[skill]) capabilities[skill] = (5 * model.capabilities[skill] + stats[skill].sum) / (5 + stats[skill].weight);
      return { ...model, capabilities };
    });
  }
  record(event) { this.events.set(event.id, event); appendFileSync(this.log, `${JSON.stringify(event)}\n`); }

  route(input, { explore = true, random = Math.random } = {}) {
    const task = normalizeTask(input), eligible = eligibleModels(task, this.models());
    if (!eligible.length) throw new Error('No model meets the selected local/cloud, estimated budget and latency constraints');
    const features = eligible.map(m => candidateFeatures(task, m));
    const result = this.model.forward(features);
    const behavior = result.probabilities.map(p => 0.9 * p + 0.1 / eligible.length);
    const action = explore ? sample(behavior, random) : result.probabilities.indexOf(Math.max(...result.probabilities));
    const event = { id: randomUUID(), createdAt: new Date().toISOString(), task, candidates: eligible, features, action, explore,
      behaviorProbability: explore ? behavior[action] : 1, probabilities: result.probabilities, execution: 'not-started', feedback: null };
    this.record(event);
    return this.publicEvent(event);
  }

  publicEvent(event) {
    const selected = event.candidates[event.action];
    const skills = SKILLS.map((skill, i) => ({ skill, weight: event.task.requirements[i] })).filter(s => s.weight > 0).sort((a, b) => b.weight - a.weight);
    return { id: event.id, selected: { id: selected.id, label: selected.label ?? selected.id, demo: Boolean(selected.demo), provider: selected.provider, model: selected.model },
      explore: event.explore, skills, preferences: event.task.preferences,
      candidates: event.candidates.map((m, i) => ({ id: m.id, label: m.label ?? m.id, provider: m.provider, probability: event.probabilities[i], capabilityFit: candidateFeatures(event.task, m)[18], costPer1k: m.costPer1k, latencyMs: m.latencyMs })),
      execution: event.execution, output: event.output, error: event.error, workflow: event.workflow, feedback: event.feedback };
  }

  async run(id) {
    const event = this.events.get(id);
    if (!event) throw new Error('Unknown routing event');
    if (event.execution !== 'not-started') return this.publicEvent(event);
    const selected = event.candidates[event.action];
    if (selected.demo || selected.model === 'CHANGE_ME') throw new Error('Edit models.json with real model settings and demo:false, then route again');
    event.execution = 'running'; this.record(event);
    try {
      event.output = await dispatch(selected, event.task.prompt, { fetchImpl: this.fetchImpl });
      event.execution = 'completed';
    } catch (error) { event.execution = 'failed'; event.error = error.name === 'TimeoutError' ? 'Provider timed out' : error.message; }
    this.record(event);
    return this.publicEvent(event);
  }

  async executeWorkflow(id) {
    const event = this.events.get(id);
    if (!event) throw new Error('Unknown workflow');
    if (event.workflow?.status === 'completed') return this.publicEvent(event);
    const models = event.candidates.filter(m => !m.demo && m.model !== 'CHANGE_ME');
    if (!models.length) throw new Error('Connect at least one real model in models.json and set demo:false');
    const lead = event.candidates[event.action];
    const coordinator = models.find(m => m.role === 'coordinator') ?? (!lead.demo && lead.model !== 'CHANGE_ME' ? lead : models[0]);
    event.workflow = { status: 'planning', plan: [], results: [] }; this.record(event);
    try {
      const workerList = JSON.stringify(models.map(m => ({ id:m.id,capabilities:m.capabilities })));
      const request = `You are coordinating work, not writing a plan about planning. Break the user's actual request into exactly two DIFFERENT work items. T1 must produce the main requested deliverable. T2 must independently check/improve that deliverable by adding missing details or checking requirements. Give each a clearly different title and detailed instructions. Assign a suitable worker from the list. Return only JSON: {"goal":"the requested outcome","tasks":[{"id":"T1","title":"Main deliverable","prompt":"Detailed instructions to produce the actual deliverable","worker":"worker-id","dependsOn":[]},{"id":"T2","title":"Review and improve","prompt":"Detailed instructions to independently check requirements and add useful improvements","worker":"worker-id","dependsOn":[]}]}. Workers: ${workerList}. User request: ${event.task.prompt}`;
      let response = await dispatch(coordinator, request, { fetchImpl:this.fetchImpl, maxTokens:700, format:'json' });
      let plan;
      try { plan = JSON.parse(response.text.match(/\{[\s\S]*\}/)?.[0] ?? response.text); }
      catch {
        event.workflow.planError = `Planner returned invalid JSON: ${response.text.slice(0,400)}`; this.record(event);
        response = await dispatch(coordinator, `Return ONLY valid JSON for this plan schema: {"goal":"...","tasks":[{"id":"T1","title":"...","prompt":"...","worker":"...","dependsOn":[]},{"id":"T2","title":"...","prompt":"...","worker":"...","dependsOn":[]}]}. Task: ${event.task.prompt}. Available workers: ${workerList}`, { fetchImpl:this.fetchImpl, maxTokens:700, format:'json' });
        try { plan = JSON.parse(response.text.match(/\{[\s\S]*\}/)?.[0] ?? response.text); }
        catch { throw new Error(`Planner could not return valid JSON after retry: ${response.text.slice(0,300)}`); }
      }
      if (!Array.isArray(plan.tasks) || plan.tasks.length < 1) throw new Error('Coordinator returned no work items');
      // Small models can emit imperfect field names or invent worker IDs.
      // Keep the AI's breakdown where usable, then normalize to safe, distinct,
      // actionable tasks so a formatting slip cannot stop all execution.
      const sourceTasks = plan.tasks.slice(0, 2);
      while (sourceTasks.length < 2) sourceTasks.push({});
      const taskIds = new Set();
      plan.tasks = sourceTasks.map((source, index) => {
        const task = source && typeof source === 'object' ? source : {};
        let id = typeof task.id === 'string' && task.id.trim() && !taskIds.has(task.id) ? task.id : `T${index + 1}`;
        while (taskIds.has(id)) id = `T${index + 1}-${taskIds.size}`;
        taskIds.add(id);
        let title = typeof task.title === 'string' && task.title.trim() ? task.title.trim() : (index === 0 ? 'Create the requested result' : 'Review and improve the result');
        if (index === 1 && title.toLowerCase() === String(sourceTasks[0]?.title ?? '').trim().toLowerCase()) title = 'Review and improve the result';
        const prompt = typeof task.prompt === 'string' && task.prompt.trim().length >= 20 ? task.prompt.trim() : (index === 0
          ? `Complete the user's request and produce the requested deliverable: ${event.task.prompt}`
          : `Independently review the requested deliverable for missing requirements and improve it: ${event.task.prompt}`);
        const worker = models.some(model => model.id === task.worker) ? task.worker : null;
        return { id, title, prompt, worker, suggestedWorker: task.worker ?? null, dependsOn: [] };
      });
      const known = new Set();
      for (const task of plan.tasks) {
        if (typeof task.id !== 'string' || known.has(task.id) || typeof task.prompt !== 'string' || !task.prompt.trim() || !Array.isArray(task.dependsOn) || task.dependsOn.some(dep=>!known.has(dep))) throw new Error('Plan contains an invalid task or dependency');
        if (!models.some(model => model.id === task.worker)) {
          const taskContext = normalizeTask({ prompt:`${task.title} ${task.prompt}`, mode:event.task.mode, preferences:event.task.preferences });
          const routing = this.model.forward(event.candidates.map(model => candidateFeatures(taskContext, model)));
          task.worker = event.candidates[routing.probabilities.indexOf(Math.max(...routing.probabilities))].id;
        }
        known.add(task.id);
      }
      event.workflow.goal=plan.goal; event.workflow.plan=plan.tasks; event.workflow.status='working'; this.record(event);
      for (const task of plan.tasks) {
        const worker=models.find(m=>m.id===task.worker);
        const dependencies=task.dependsOn.map(dep=>{const result=event.workflow.results.find(r=>r.taskId===dep);return `${dep}: ${result.text}`;}).join('\n\n');
        const answer=await dispatch(worker,`Work item: ${task.title}\n\n${task.prompt}${dependencies?`\n\nEarlier work:\n${dependencies}`:''}`,{fetchImpl:this.fetchImpl});
        event.workflow.results.push({taskId:task.id,title:task.title,worker:worker.label??worker.id,text:answer.text,latencyMs:answer.latencyMs}); this.record(event);
      }
      event.workflow.status='combining'; this.record(event);
      const work=event.workflow.results.map(r=>`## ${r.title}\n${r.text.slice(0,1200)}`).join('\n\n');
      const final=await dispatch(coordinator,`Write one concise answer to the request using these completed work items. Remove repetition. Request: ${event.task.prompt}\n\n${work}`,{fetchImpl:this.fetchImpl,maxTokens:350});
      event.workflow.final=final.text; event.workflow.status='completed'; event.execution='completed'; this.record(event);
    } catch(error) { event.workflow.status='failed'; event.workflow.error=error.message; event.execution='failed'; this.record(event); }
    return this.publicEvent(event);
  }

  startWorkflow(id) {
    const event = this.events.get(id);
    if (!event) throw new Error('Unknown workflow');
    if (event.execution === 'running') return this.publicEvent(event);
    event.execution = 'running'; this.record(event);
    // Run model calls outside the HTTP request so slow local generation does
    // not hit a browser or front-door request timeout.
    this.executeWorkflow(id).catch(error => {
      event.workflow = { ...(event.workflow ?? {}), status: 'failed', error: error.message };
      event.execution = 'failed'; this.record(event);
    });
    return this.publicEvent(event);
  }

  feedback(id, rating) {
    const event = this.events.get(id);
    if (!event) throw new Error('Unknown routing event');
    if (!Number.isFinite(rating) || rating < 0 || rating > 1) throw new Error('Rating must be between 0 (bad) and 1 (good)');
    if (event.feedback !== null || this.consumed.has(id)) throw new Error('This event already has feedback');
    if (event.execution === 'running') throw new Error('Wait for the model response before rating');
    const selected = event.candidates[event.action], prefs = event.task.preferences;
    const reward = prefs.quality * rating - prefs.cost * costFeature(selected.costPer1k) - prefs.speed * latencyFeature(event.output?.latencyMs ?? selected.latencyMs);
    let importanceWeight = 0;
    if (event.explore) {
      const result = this.model.forward(event.features);
      // Logged behavior propensities allow delayed, off-policy bandit feedback.
      // Capping reduces variance and introduces bias; recorded in feedback.
      importanceWeight = Math.min(10, result.probabilities[event.action] / Math.max(event.behaviorProbability, 1e-15));
      this.model.zeroGrad();
      this.model.backward(result, event.action, importanceWeight * (reward - (this.metadata.baseline ?? 0)), 0);
      this.model.update(1, 0.0005);
      this.metadata.baseline = 0.95 * (this.metadata.baseline ?? 0) + 0.05 * reward;
      this.metadata.feedbackCount = (this.metadata.feedbackCount ?? 0) + 1;
    }
    const capabilitiesUpdated = event.execution === 'completed' && !selected.demo;
    if (capabilitiesUpdated) {
      this.metadata.capabilityStats ??= {};
      const stats = this.metadata.capabilityStats[selected.id] ??= {};
      SKILLS.forEach((skill, i) => {
        const weight = event.task.requirements[i];
        if (!weight) return;
        const skillStats = stats[skill] ??= { sum: 0, weight: 0 };
        skillStats.sum += weight * rating; skillStats.weight += weight;
      });
    }
    event.feedback = { rating, reward, trained: event.explore, capabilitiesUpdated, importanceWeight, at: new Date().toISOString() };
    this.consumed.add(id);
    this.metadata.consumedFeedbackIds = [...this.consumed];
    const temporary = `${this.checkpoint}.tmp`;
    this.model.save(temporary, this.metadata); renameSync(temporary, this.checkpoint);
    this.record(event);
    return { ...event.feedback, feedbackCount: this.metadata.feedbackCount ?? 0 };
  }
}
