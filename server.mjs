import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { ModelRouter } from './router.mjs';

const directory = fileURLToPath(new URL('.', import.meta.url));
const router = new ModelRouter(directory);
const port = Number(process.env.ROUTER_PORT ?? 8787);
if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('Invalid ROUTER_PORT');
const origin = `http://127.0.0.1:${port}`;
const json = (response, status, data) => {
  response.writeHead(status, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' });
  response.end(JSON.stringify(data));
};
const server = createServer(async (request, response) => {
  try {
    if (request.headers.host !== `127.0.0.1:${port}` && request.headers.host !== `localhost:${port}`) return json(response, 403, { error: 'Invalid host' });
    if (request.method === 'GET' && request.url === '/') {
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'X-Content-Type-Options': 'nosniff' });
      return response.end(readFileSync(join(directory, 'index.html')));
    }
    if (request.method === 'GET' && request.url === '/api/status') {
      const reportFile = join(directory, 'checkpoints', 'training-report.json');
      return json(response, 200, { parameters: router.model.parameterCount, feedbackCount: router.metadata.feedbackCount ?? 0,
        models: router.models().filter(m => m.enabled !== false).map(m => ({ id: m.id, label: m.label ?? m.id, provider: m.provider, model: m.model, demo: Boolean(m.demo), capabilities: m.capabilities })),
        benchmark: existsSync(reportFile) ? JSON.parse(readFileSync(reportFile, 'utf8')).after : null });
    }
    if (request.method === 'GET' && request.url.startsWith('/api/events/')) {
      const id = decodeURIComponent(request.url.slice('/api/events/'.length));
      const event = router.events.get(id);
      return event ? json(response, 200, router.publicEvent(event)) : json(response, 404, { error: 'Unknown workflow' });
    }
    if (request.method !== 'POST' || !['/api/route', '/api/run', '/api/workflow', '/api/feedback'].includes(request.url)) return json(response, 404, { error: 'Not found' });
    if (request.headers.origin && ![origin, `http://localhost:${port}`].includes(request.headers.origin)) return json(response, 403, { error: 'Cross-origin requests are not allowed' });
    if (!request.headers['content-type']?.startsWith('application/json')) return json(response, 415, { error: 'Use application/json' });
    let body = '', size = 0;
    for await (const chunk of request) { size += chunk.length; if (size > 128_000) throw new Error('Request too large'); body += chunk; }
    const data = JSON.parse(body);
    if (request.url === '/api/route') return json(response, 200, router.route(data.task ?? data, { explore: data.explore === true }));
    if (request.url === '/api/run' || request.url === '/api/workflow') return json(response, 202, router.startWorkflow(data.id));
    return json(response, 200, router.feedback(data.id, data.rating));
  } catch (error) { json(response, 400, { error: error.message }); }
});
server.listen(port, '127.0.0.1', () => console.log(`Relay is ready in your browser. Close this window to stop.\n${router.model.parameterCount} router parameters.`));
