// Runs the bundled unit tests (out/test/unit/*.test.js). Passes the files explicitly: Node 21+
// treats `node --test <dir>` arguments as globs (a directory matches nothing), and Node 18 does
// not expand globs.
import { readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'out', 'test', 'unit');
const files = readdirSync(dir).filter(f => f.endsWith('.test.js')).map(f => join(dir, f));
if (!files.length) { console.error(`no unit tests in ${dir}`); process.exit(1); }
const r = spawnSync(process.execPath, ['--test', ...files], { stdio: 'inherit' });
process.exit(r.status ?? 1);
