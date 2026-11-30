import * as vscode from 'vscode';
import { ChildVar, DebugBackend, EvalResult } from '../core/resolve';

/** IW_TRACE=1: log every DAP request with its duration (diagnostics, e2e). */
const TRACE = !!process.env.IW_TRACE;
async function traced<T>(what: string, p: Thenable<T>): Promise<T> {
  if (!TRACE) return p;
  const t0 = Date.now();
  try { return await p; } finally { console.log(`[dap ${Date.now() - t0} ms] ${what}`); }
}

/** Debug adapters whose default expression syntax is not native C/C++. */
function nativePrefix(session: vscode.DebugSession): string {
  // CodeLLDB evaluates "simple" (python-like) expressions by default; '/nat ' forces native.
  return session.type === 'lldb' ? '/nat ' : '';
}

export interface DapVariable {
  name: string;
  value: string;
  type?: string;
  evaluateName?: string;
  variablesReference: number;
  memoryReference?: string;
}

/** DebugBackend over the Debug Adapter Protocol, bound to one stack frame. */
export class DapBackend implements DebugBackend {
  private readonly prefix: string;
  private readonly evalCache = new Map<string, Promise<EvalResult>>();
  readonly memoryReferenceIsAddress: boolean;

  constructor(readonly session: vscode.DebugSession, readonly frameId: number | undefined, readonly sessionCache?: Map<string, unknown>) {
    this.prefix = nativePrefix(session);
    this.memoryReferenceIsAddress = session.type === 'lldb';
  }

  /**
   * Seeds the evaluate cache with a variable from a `variables` response (same frame), so that
   * resolving it does not evaluate it again (CodeLLDB: evaluating an at::Tensor costs up to seconds).
   */
  seed(expr: string, v: DapVariable): void {
    if (!this.evalCache.has(expr)) {
      this.evalCache.set(expr, Promise.resolve({ value: v.value, type: v.type, variablesReference: v.variablesReference, memoryReference: v.memoryReference }));
    }
  }

  evaluate(expr: string): Promise<EvalResult> {
    // The same sub-expressions are evaluated for many items within one refresh; cache them.
    let p = this.evalCache.get(expr);
    if (!p) {
      p = this.doEvaluate(expr);
      this.evalCache.set(expr, p);
    }
    return p;
  }

  private async doEvaluate(expr: string): Promise<EvalResult> {
    const resp = await traced(`evaluate ${expr}`, this.session.customRequest('evaluate', {
      expression: this.prefix + expr,
      frameId: this.frameId,
      context: 'watch',
      format: { hex: false },
    }));
    const value: string = resp?.result ?? '';
    // Some adapters report failures as a successful response with an error text.
    if (resp?.variablesReference === 0 && /^(<error|error:|identifier .* is undefined|-var-create:|No symbol|use of undeclared)/i.test(value)) {
      throw new Error(value);
    }
    return { value, type: resp?.type, variablesReference: resp?.variablesReference ?? 0, memoryReference: resp?.memoryReference };
  }

  async children(variablesReference: number): Promise<ChildVar[]> {
    return this.variables(variablesReference);
  }

  async variables(variablesReference: number): Promise<DapVariable[]> {
    const resp = await traced(`variables ${variablesReference}`, this.session.customRequest('variables', { variablesReference, format: { hex: false } }));
    return (resp?.variables ?? []) as DapVariable[];
  }

  async readMemory(address: bigint, length: number): Promise<Uint8Array> {
    const r = await readMemory(this.session, address, length, 1 << 20);
    if (r.unreadable) throw new MemoryReadError(`cannot read ${length} bytes at 0x${address.toString(16)}`);
    return r.bytes;
  }

  async scopes(): Promise<{ name: string; variablesReference: number; expensive?: boolean; presentationHint?: string }[]> {
    if (this.frameId === undefined) return [];
    const resp = await traced('scopes', this.session.customRequest('scopes', { frameId: this.frameId }));
    return resp?.scopes ?? [];
  }
}

/** Python debug sessions (debugpy, and the older "python" type). */
export function isPythonSession(session: vscode.DebugSession): boolean {
  return session.type === 'debugpy' || session.type === 'python';
}

/** One uncached evaluate in a given context ("clipboard" is not truncated by debugpy); returns `result`. */
export async function evaluateIn(session: vscode.DebugSession, frameId: number | undefined, expr: string, context: 'watch' | 'clipboard' | 'repl'): Promise<string> {
  const resp = await traced(`evaluate[${context}] ${expr.slice(0, 120)}`, session.customRequest('evaluate', { expression: expr, frameId, context }));
  return String(resp?.result ?? '');
}

export class MemoryReadError extends Error {}

/**
 * Reads `length` bytes at `address` with DAP readMemory, in chunks with limited concurrency.
 * Unreadable ranges are zero-filled; throws if nothing at all could be read.
 */
export async function readMemory(
  session: vscode.DebugSession,
  address: bigint,
  length: number,
  chunkSize: number,
  token?: { cancelled: boolean },
): Promise<{ bytes: Uint8Array; unreadable: number }> {
  const bytes = new Uint8Array(length);
  let unreadable = 0;
  let readAny = false;
  const chunks: { off: number; len: number }[] = [];
  for (let off = 0; off < length; off += chunkSize) chunks.push({ off, len: Math.min(chunkSize, length - off) });

  let next = 0;
  let firstError: unknown;
  const worker = async () => {
    while (next < chunks.length) {
      if (token?.cancelled) return;
      const { off, len } = chunks[next++];
      try {
        const resp = await traced(`readMemory ${len}`, session.customRequest('readMemory', {
          memoryReference: '0x' + (address + BigInt(off)).toString(16),
          offset: 0,
          count: len,
        }));
        const data = resp?.data ? Buffer.from(resp.data as string, 'base64') : Buffer.alloc(0);
        // Response address may differ from the request when leading bytes are unreadable.
        let at = off;
        if (resp?.address) {
          try { at = Number(BigInt(resp.address) - address); } catch { at = off; }
          if (at < off || at > off + len) at = off;
        }
        const n = Math.min(data.length, off + len - at);
        if (n > 0) { bytes.set(data.subarray(0, n), at); readAny = true; }
        unreadable += len - Math.max(n, 0);
      } catch (e) {
        firstError ??= e;
        unreadable += len;
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(4, chunks.length) }, worker));
  if (token?.cancelled) throw new MemoryReadError('cancelled');
  if (!readAny && length > 0) {
    const msg = firstError instanceof Error ? firstError.message : String(firstError ?? 'no data returned');
    throw new MemoryReadError(`cannot read memory at 0x${address.toString(16)}: ${msg}`);
  }
  return { bytes, unreadable };
}
