// Bundles the extension (node/cjs), the webview (browser/iife) and the tests.
import * as esbuild from 'esbuild';
import { readdirSync, existsSync } from 'node:fs';

const args = new Set(process.argv.slice(2));
const production = args.has('--production');
const watch = args.has('--watch');

const common = { bundle: true, sourcemap: !production, minify: production, logLevel: 'warning', target: 'es2022' };

const configs = [];
if (args.has('--tests')) {
  const unit = readdirSync('test/unit').filter(f => f.endsWith('.test.ts')).map(f => `test/unit/${f}`);
  configs.push({ ...common, entryPoints: unit, outdir: 'out/test/unit', platform: 'node', format: 'cjs' });
  const e2e = readdirSync('test/e2e').filter(f => f.endsWith('.ts')).map(f => `test/e2e/${f}`);
  if (e2e.length) {
    configs.push({ ...common, entryPoints: e2e, outdir: 'out/test/e2e', platform: 'node', format: 'cjs', external: ['vscode', '@vscode/test-electron'] });
  }
} else {
  configs.push({ ...common, entryPoints: ['src/extension.ts'], outfile: 'dist/extension.js', platform: 'node', format: 'cjs', external: ['vscode'] });
  configs.push({ ...common, entryPoints: ['webview/main.ts'], outfile: 'dist/webview.js', platform: 'browser', format: 'iife' });
}

for (const c of configs) {
  if (watch) await (await esbuild.context(c)).watch();
  else await esbuild.build(c);
}
