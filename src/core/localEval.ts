// Local evaluation of simple C expressions from member values, to avoid a debugger round trip
// (and, for CodeLLDB/lldb, a clang compile) per natvis item / condition.
//
// Supported: integer/float literals, member paths rooted at a debugger expression
// ("(img).width", "(*(p)).step.buf"), unary - + ! ~, binary * / % + - << >> < <= > >= == != & ^ | && ||,
// ?:, casts to builtin arithmetic / pointer types, sizeof(builtin), comparisons of enum members
// with qualified enumerators ("(img).type == PixType::U8").
// Anything else throws Unsupported and the caller falls back to the debugger.

import { ChildVar, DebugBackend, EvalResult } from './resolve';
import { tokenize } from './natvisExpr';

export class Unsupported extends Error {}

type Val =
  | { k: 'int'; v: bigint }
  | { k: 'float'; v: number }
  | { k: 'ptr'; v: bigint }
  | { k: 'enum'; name: string; v?: bigint };

/** A resolved member: debugger value plus how to look further into it. */
interface Node { value: string; type?: string; variablesReference: number; memoryReference?: string }

const INT_TYPES = new Set([
  'char', 'signed char', 'unsigned char', 'short', 'unsigned short', 'short int', 'unsigned short int', 'int', 'unsigned', 'unsigned int',
  'long long', 'unsigned long long', 'long long int', 'unsigned long long int', 'bool', 'int8_t', 'uint8_t', 'int16_t', 'uint16_t',
  'int32_t', 'uint32_t', 'int64_t', 'uint64_t', '__int64', 'unsigned __int64', 'size_t', 'ptrdiff_t', 'intptr_t', 'uintptr_t',
  'long', 'unsigned long', 'BYTE', 'WORD', 'DWORD', 'UINT', 'INT', 'uchar', 'ushort', 'uint',
]);
const FLOAT_TYPES = new Set(['float', 'double', 'long double']);
const SIZEOF: Record<string, number> = {
  'char': 1, 'signed char': 1, 'unsigned char': 1, 'bool': 1, 'int8_t': 1, 'uint8_t': 1, 'uchar': 1,
  'short': 2, 'unsigned short': 2, 'int16_t': 2, 'uint16_t': 2, 'ushort': 2, 'wchar_t': 2,
  'int': 4, 'unsigned': 4, 'unsigned int': 4, 'int32_t': 4, 'uint32_t': 4, 'float': 4, 'uint': 4,
  'long long': 8, 'unsigned long long': 8, 'int64_t': 8, 'uint64_t': 8, 'double': 8, '__int64': 8,
};

function isPointerType(t: string | undefined): boolean {
  return !!t && (/\*\s*(const\s*)?$/.test(t) || /\(\*\)/.test(t));
}

/** Converts a debugger value string to a Val, strictly (anything ambiguous is Unsupported). */
export function toVal(n: Node): Val {
  const v = n.value.trim();
  const t = (n.type ?? '').replace(/\b(const|volatile)\b/g, '').trim();
  if (isPointerType(t)) {
    if (n.memoryReference && /^0x[0-9a-f]+$/i.test(n.memoryReference)) return { k: 'ptr', v: BigInt(n.memoryReference) };
    const h = v.match(/^0x[0-9a-f]+/i);
    if (h && !/^0x[0-9a-f]+\s*$/i.test(v) && !/^0x[0-9a-f]+\s+["{<]/i.test(v)) throw new Unsupported(v);
    if (h) return { k: 'ptr', v: BigInt(h[0]) };
    if (/^(nullptr|NULL)$/.test(v)) return { k: 'ptr', v: 0n };
    throw new Unsupported(v);
  }
  if (v === 'true') return { k: 'int', v: 1n };
  if (v === 'false') return { k: 'int', v: 0n };
  if (/^-?0x[0-9a-f]+$/i.test(v)) return { k: 'int', v: v.startsWith('-') ? -BigInt(v.slice(1)) : BigInt(v) };
  // Integers, optionally followed by a char display ("65 'A'").
  const i = v.match(/^(-?\d+)(\s+'.*')?$/);
  if (i && !FLOAT_TYPES.has(t)) return { k: 'int', v: BigInt(i[1]) };
  if (/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(v)) return { k: 'float', v: Number(v) };
  // Enums: "U8", "U8 (0)", "PixType::U8".
  const e = v.match(/^(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)(?:\s*\((-?\d+)\))?$/);
  if (e && !INT_TYPES.has(t) && !FLOAT_TYPES.has(t)) return { k: 'enum', name: e[1], v: e[2] !== undefined ? BigInt(e[2]) : undefined };
  throw new Unsupported(v);
}

export function valToString(v: Val): string {
  switch (v.k) {
    case 'int': return v.v.toString();
    case 'float': return String(v.v);
    case 'ptr': return '0x' + v.v.toString(16);
    case 'enum': return v.v !== undefined ? v.v.toString() : v.name;
  }
}

function truthy(v: Val): boolean {
  switch (v.k) {
    case 'int': case 'ptr': return v.v !== 0n;
    case 'float': return v.v !== 0;
    case 'enum': if (v.v !== undefined) return v.v !== 0n; throw new Unsupported('enum truthiness');
  }
}

function num(v: Val): { int?: bigint; float?: number } {
  if (v.k === 'int') return { int: v.v };
  if (v.k === 'float') return { float: v.v };
  if (v.k === 'enum' && v.v !== undefined) return { int: v.v };
  throw new Unsupported(`not a number: ${v.k}`);
}

const bool = (b: boolean): Val => ({ k: 'int', v: b ? 1n : 0n });

function binary(op: string, a: Val, b: Val): Val {
  if (op === '==' || op === '!=') {
    let eq: boolean;
    if (a.k === 'enum' || b.k === 'enum') {
      if (a.k === 'enum' && b.k === 'enum') eq = a.name === b.name;
      else {
        const e = (a.k === 'enum' ? a : b) as Extract<Val, { k: 'enum' }>;
        const o = a.k === 'enum' ? b : a;
        if (e.v === undefined || o.k !== 'int') throw new Unsupported('enum vs number');
        eq = e.v === o.v;
      }
    } else if (a.k === 'ptr' || b.k === 'ptr') {
      eq = (a.k === 'ptr' || a.k === 'int' ? a.v : NaN) === (b.k === 'ptr' || b.k === 'int' ? b.v : NaN);
    } else {
      const x = num(a), y = num(b);
      eq = x.int !== undefined && y.int !== undefined ? x.int === y.int : Number(x.int ?? x.float) === Number(y.int ?? y.float);
    }
    return bool(op === '==' ? eq : !eq);
  }
  if (a.k === 'ptr' || b.k === 'ptr') throw new Unsupported('pointer arithmetic');
  const x = num(a), y = num(b);
  if (x.int !== undefined && y.int !== undefined) {
    const p = x.int, q = y.int;
    switch (op) {
      case '+': return { k: 'int', v: p + q };
      case '-': return { k: 'int', v: p - q };
      case '*': return { k: 'int', v: p * q };
      case '/': if (q === 0n) throw new Unsupported('division by zero'); return { k: 'int', v: p / q };
      case '%': if (q === 0n) throw new Unsupported('division by zero'); return { k: 'int', v: p % q };
      case '<<': return { k: 'int', v: p << q };
      case '>>': return { k: 'int', v: p >> q };
      case '&': return { k: 'int', v: p & q };
      case '|': return { k: 'int', v: p | q };
      case '^': return { k: 'int', v: p ^ q };
      case '<': return bool(p < q);
      case '<=': return bool(p <= q);
      case '>': return bool(p > q);
      case '>=': return bool(p >= q);
    }
  } else {
    const p = Number(x.int ?? x.float), q = Number(y.int ?? y.float);
    switch (op) {
      case '+': return { k: 'float', v: p + q };
      case '-': return { k: 'float', v: p - q };
      case '*': return { k: 'float', v: p * q };
      case '/': return { k: 'float', v: p / q };
      case '<': return bool(p < q);
      case '<=': return bool(p <= q);
      case '>': return bool(p > q);
      case '>=': return bool(p >= q);
    }
  }
  throw new Unsupported(`operator ${op}`);
}

function cast(typeText: string, v: Val): Val {
  const t = typeText.replace(/\b(const|volatile)\b/g, '').replace(/\s+/g, ' ').trim();
  if (/\*$/.test(t)) {
    if (v.k === 'ptr' || v.k === 'int') return { k: 'ptr', v: v.v };
    throw new Unsupported('pointer cast');
  }
  if (INT_TYPES.has(t)) {
    if (v.k === 'int' || v.k === 'ptr') return { k: 'int', v: v.v };
    if (v.k === 'float') return { k: 'int', v: BigInt(Math.trunc(v.v)) };
    if (v.k === 'enum' && v.v !== undefined) return { k: 'int', v: v.v };
  }
  if (FLOAT_TYPES.has(t)) {
    const n = num(v);
    return { k: 'float', v: Number(n.int ?? n.float) };
  }
  throw new Unsupported(`cast to ${t}`);
}

const PREC: Record<string, number> = {
  '||': 4, '&&': 5, '|': 6, '^': 7, '&': 8, '==': 9, '!=': 9, '<': 10, '<=': 10, '>': 10, '>=': 10,
  '<<': 11, '>>': 11, '+': 12, '-': 12, '*': 13, '/': 13, '%': 13,
};

type Tok = ReturnType<typeof tokenize>[number];

/** Expression AST evaluated lazily (so && / || / ?: short-circuit and skip debugger lookups). */
type Ast =
  | { t: 'val'; v: Val }
  | { t: 'root'; text: string }
  | { t: 'member'; base: Ast; name: string }
  | { t: 'enumConst'; name: string }
  | { t: 'unary'; op: string; x: Ast }
  | { t: 'binary'; op: string; a: Ast; b: Ast }
  | { t: 'cond'; c: Ast; a: Ast; b: Ast }
  | { t: 'cast'; type: string; x: Ast };

export function parseLocal(expr: string): Ast {
  const toks = tokenize(expr).filter(t => t.kind !== 'ws');
  let i = 0;
  const peek = (o = 0): Tok | undefined => toks[i + o];
  const isOp = (t: Tok | undefined, s: string) => !!t && t.kind === 'op' && t.text === s;

  function matching(open: number): number {
    let d = 0;
    for (let k = open; k < toks.length; k++) {
      if (isOp(toks[k], '(')) d++;
      else if (isOp(toks[k], ')')) { d--; if (d === 0) return k; }
    }
    throw new Unsupported('unbalanced');
  }
  function text(from: number, to: number): string {
    // Re-join tokens with single spaces only where needed.
    let s = '';
    for (let k = from; k < to; k++) {
      const a = toks[k].text;
      if (s && /[\w$]$/.test(s) && /^[\w$]/.test(a)) s += ' ';
      s += a;
    }
    return s;
  }
  /** "(type)" at i? Returns the type text and index after ')'. */
  function castAt(): { type: string; end: number } | undefined {
    if (!isOp(peek(), '(')) return undefined;
    const end = matching(i);
    const inner = toks.slice(i + 1, end);
    if (!inner.length) return undefined;
    const words = inner.filter(t => t.kind === 'id').map(t => t.text);
    const allTypeish = inner.every(t => t.kind === 'id' || (t.kind === 'op' && (t.text === '*' || t.text === '::')));
    if (!allTypeish || !words.length) return undefined;
    const ty = text(i + 1, end);
    const base = ty.replace(/\*+$/, '').replace(/\b(const|volatile)\b/g, '').replace(/\s+/g, ' ').trim();
    if (INT_TYPES.has(base) || FLOAT_TYPES.has(base) || base === 'void' || ty.endsWith('*')) return { type: ty, end: end + 1 };
    return undefined;
  }

  function primary(): Ast {
    const t = peek();
    if (!t) throw new Unsupported('eof');
    if (t.kind === 'num') {
      i++;
      const s = t.text.replace(/'/g, '');
      if (/^0x/i.test(s)) return { t: 'val', v: { k: 'int', v: BigInt(s.replace(/[uUlL]+$/, '')) } };
      if (/[.eE]/.test(s) && !/^0x/i.test(s) || /[fF]$/.test(s)) return { t: 'val', v: { k: 'float', v: Number(s.replace(/[fFlL]+$/, '')) } };
      return { t: 'val', v: { k: 'int', v: BigInt(s.replace(/[uUlL]+$/, '')) } };
    }
    if (t.kind === 'id') {
      if (t.text === 'true' || t.text === 'false') { i++; return { t: 'val', v: bool(t.text === 'true') }; }
      if (t.text === 'sizeof') {
        i++;
        if (!isOp(peek(), '(')) throw new Unsupported('sizeof expr');
        const end = matching(i);
        const ty = text(i + 1, end).replace(/\s+/g, ' ');
        i = end + 1;
        if (!(ty in SIZEOF)) throw new Unsupported(`sizeof(${ty})`);
        return { t: 'val', v: { k: 'int', v: BigInt(SIZEOF[ty]) } };
      }
      // Qualified name: enumerator (Ns::Enum::Value) -- cannot be a root since roots are parenthesized.
      if (isOp(peek(1), '::')) {
        let last = t.text;
        i++;
        while (isOp(peek(), '::') && peek(1)?.kind === 'id') { last = peek(1)!.text; i += 2; }
        if (isOp(peek(), '(') || isOp(peek(), '<')) throw new Unsupported('qualified call');
        return { t: 'enumConst', name: last };
      }
      if (isOp(peek(1), '(') || isOp(peek(1), '[')) throw new Unsupported('call/index');
      i++;
      return { t: 'root', text: t.text };
    }
    if (isOp(t, '(')) {
      const end = matching(i);
      const after = toks[end + 1];
      // An opaque root such as "(*(p))" or "(arr[3])" followed by member access.
      if (isOp(after, '.')) {
        const inner = text(i + 1, end);
        try {
          const save = i;
          i = i + 1;
          const ast = expression(0);
          if (i !== end) { i = save; throw new Unsupported('not a simple group'); }
          i = end + 1;
          return ast;
        } catch {
          i = end + 1;
          return { t: 'root', text: inner };
        }
      }
      i++;
      const e = expression(0);
      if (!isOp(peek(), ')')) throw new Unsupported('expected )');
      i++;
      return e;
    }
    throw new Unsupported(`token ${t.text}`);
  }

  function postfix(): Ast {
    let e = primary();
    for (;;) {
      if (isOp(peek(), '.') && peek(1)?.kind === 'id') {
        e = { t: 'member', base: e, name: peek(1)!.text };
        i += 2;
      } else if (isOp(peek(), '->') || isOp(peek(), '[') || isOp(peek(), '(')) {
        throw new Unsupported('-> / index / call');
      } else return e;
    }
  }

  function unary(): Ast {
    const t = peek();
    if (t?.kind === 'op' && ['-', '+', '!', '~'].includes(t.text)) { i++; return { t: 'unary', op: t.text, x: unary() }; }
    if (t?.kind === 'op' && (t.text === '*' || t.text === '&')) throw new Unsupported('deref/address-of');
    const c = castAt();
    if (c) { i = c.end; return { t: 'cast', type: c.type, x: unary() }; }
    return postfix();
  }

  function expression(minPrec: number): Ast {
    let left = unary();
    for (;;) {
      const t = peek();
      if (t?.kind === 'op' && t.text === '?' && minPrec <= 3) {
        i++;
        const a = expression(0);
        if (!isOp(peek(), ':')) throw new Unsupported('expected :');
        i++;
        const b = expression(3);
        left = { t: 'cond', c: left, a, b };
        continue;
      }
      if (!t || t.kind !== 'op' || !(t.text in PREC)) return left;
      const p = PREC[t.text];
      if (p < minPrec) return left;
      i++;
      const right = expression(p + 1);
      left = { t: 'binary', op: t.text, a: left, b: right };
    }
  }

  const ast = expression(0);
  if (i !== toks.length) throw new Unsupported('trailing tokens');
  return ast;
}

/**
 * Wraps a DebugBackend: evaluates simple expressions locally from member values (one
 * `variables` request per object) and forwards everything else to the debugger.
 */
export class LocalEvalBackend implements DebugBackend {
  private readonly childCache = new Map<number, Promise<ChildVar[]>>();
  stats = { local: 0, remote: 0 };

  constructor(private readonly inner: DebugBackend) {}

  children(ref: number): Promise<ChildVar[]> {
    let p = this.childCache.get(ref);
    if (!p) { p = this.inner.children(ref); this.childCache.set(ref, p); }
    return p;
  }

  async evaluate(expr: string): Promise<EvalResult> {
    let ast: Ast | undefined;
    try { ast = parseLocal(expr); } catch { ast = undefined; }
    // A bare root is just a debugger evaluation.
    if (ast && ast.t !== 'root') {
      try {
        const v = await this.evalAst(ast);
        this.stats.local++;
        return { value: valToString(v), type: v.k === 'ptr' ? 'void *' : undefined, variablesReference: 0, memoryReference: v.k === 'ptr' ? '0x' + v.v.toString(16) : undefined };
      } catch (e) {
        if (!(e instanceof Unsupported)) throw e;
      }
    }
    this.stats.remote++;
    return this.inner.evaluate(expr);
  }

  private async node(ast: Ast): Promise<Node> {
    if (ast.t === 'root') {
      const r = await this.inner.evaluate(ast.text);
      return r;
    }
    if (ast.t === 'member') {
      const base = await this.node(ast.base);
      if (!base.variablesReference) throw new Unsupported('no children');
      let kids = await this.children(base.variablesReference);
      let hit = kids.find(k => k.name === ast.name);
      if (!hit) {
        // Debugger-applied natvis hides members behind [Raw View].
        const raw = kids.find(k => k.name === '[Raw View]');
        if (raw?.variablesReference) {
          kids = await this.children(raw.variablesReference);
          hit = kids.find(k => k.name === ast.name);
        }
      }
      if (!hit) throw new Unsupported(`member ${ast.name} not found`);
      return hit;
    }
    throw new Unsupported('not a path');
  }

  private async evalAst(ast: Ast): Promise<Val> {
    switch (ast.t) {
      case 'val': return ast.v;
      case 'enumConst': return { k: 'enum', name: ast.name };
      case 'root': case 'member': return toVal(await this.node(ast));
      case 'cast': return cast(ast.type, await this.evalAst(ast.x));
      case 'unary': {
        const x = await this.evalAst(ast.x);
        if (ast.op === '!') return bool(!truthy(x));
        const n = num(x);
        if (ast.op === '-') return n.int !== undefined ? { k: 'int', v: -n.int } : { k: 'float', v: -n.float! };
        if (ast.op === '+') return x;
        if (ast.op === '~' && n.int !== undefined) return { k: 'int', v: ~n.int };
        throw new Unsupported(ast.op);
      }
      case 'cond': return truthy(await this.evalAst(ast.c)) ? this.evalAst(ast.a) : this.evalAst(ast.b);
      case 'binary': {
        if (ast.op === '&&') return bool(truthy(await this.evalAst(ast.a)) && truthy(await this.evalAst(ast.b)));
        if (ast.op === '||') return bool(truthy(await this.evalAst(ast.a)) || truthy(await this.evalAst(ast.b)));
        const [a, b] = await Promise.all([this.evalAst(ast.a), this.evalAst(ast.b)]);
        return binary(ast.op, a, b);
      }
    }
  }
}
