import { fileURLToPath } from 'node:url';
import { assessGoal } from './support/goal-contract.mjs';

try {
  const result = assessGoal(fileURLToPath(new URL('..', import.meta.url)));
  console.log(JSON.stringify(result, null, 2));
  process.exitCode = result.ready ? 0 : 1;
} catch (error) {
  console.error(`Goal not ready: ${error.message}`);
  process.exitCode = 1;
}
