import * as vscode from 'vscode';
import { ChildVar, DebugBackend, EvalResult } from '../core/resolve';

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

  constructor(readonly session: vscode.DebugSession, readonly frameId: number | undefined) {
    this.prefix = nativePrefix(session);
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
    const resp = await this.session.customRequest('evaluate', {
      expression: this.prefix + expr,
      frameId: this.frameId,
      context: 'watch',
      format: { hex: false },
    });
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
    const resp = await this.session.customRequest('variables', { variablesReference, format: { hex: false } });
    return (resp?.variables ?? []) as DapVariable[];
  }

  async scopes(): Promise<{ name: string; variablesReference: number; expensive?: boolean; presentationHint?: string }[]> {
    if (this.frameId === undefined) return [];
    const resp = await this.session.customRequest('scopes', { frameId: this.frameId });
    return resp?.scopes ?? [];
  }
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
        const resp = await session.customRequest('readMemory', {
          memoryReference: '0x' + (address + BigInt(off)).toString(16),
          offset: 0,
          count: len,
        });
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
