import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';
import { ModelRouter } from './router.mjs';

const router = new ModelRouter(fileURLToPath(new URL('.', import.meta.url)));
const [command, ...args] = process.argv.slice(2);
if (command === 'route') {
  const task = args[0]?.endsWith('.json') ? JSON.parse(readFileSync(args[0], 'utf8')) : args[0];
  const event = router.route(task, { explore: args.includes('--explore') });
  console.log(JSON.stringify(event, null, 2));
  if (args.includes('--run')) console.log(JSON.stringify(await router.run(event.id), null, 2));
} else if (command === 'feedback') {
  console.log(JSON.stringify(router.feedback(args[0], Number(args[1])), null, 2));
} else {
  console.log('node cli.mjs route "Fix a Python bug" [--explore] [--run]\nnode cli.mjs route task.json [--explore] [--run]\nnode cli.mjs feedback EVENT_ID RATING_0_TO_1');
}
