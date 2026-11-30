// Local evaluation of simple C expressions from member values, to avoid a debugger round trip
// (and, for CodeLLDB/lldb, a clang compile) per natvis item / condition.
//
// Supported: integer/float literals, member paths rooted at a debugger expression
// ("(img).width", "(*(p)).step.buf"), unary - + ! ~, binary * / % + - << >> < <= > >= == != & ^ | && ||,
// ?:, casts to fixed-width builtin types / pointers, sizeof(fixed-width builtin), comparisons of
// enum members with qualified enumerators ("(img).type == PixType::U8").
//
// The rule is: never return a value that could differ from what the debugger would compute.
// Anything ambiguous (unsigned wrap-around, platform-dependent widths, typedefs of unknown
// kind, ...) throws Unsupported and the caller asks the debugger instead.

import { ChildVar, DebugBackend, EvalResult } from './resolve';
import { tokenize } from './natvisExpr';

export class Unsupported extends Error {}

type IntVal = {
  k: 'int'; v: bigint;
  /** Unsigned C type: arithmetic may wrap differently. */
  u?: boolean;
  /** Type unknown (typedef): could be a float displayed without decimals. */
  maybeFloat?: boolean;
};
type Val =
  | IntVal
  | { k: 'float'; v: number }
  | { k: 'ptr'; v: bigint }
  | { k: 'enum'; name: string; v?: bigint }
  | { k: 'enumConst'; name: string };

/** A resolved member: debugger value plus how to look further into it. */
interface Node { value: string; type?: string; variablesReference: number; memoryReference?: string }

/** Fixed-width integer types: bits and signedness. `long`, `wchar_t` are platform dependent. */
const INT_WIDTH: Record<string, [number, boolean]> = {
  'bool': [1, true],
  'char': [8, false], 'signed char': [8, false], 'int8_t': [8, false], '__int8': [8, false],
  'unsigned char': [8, true], 'uint8_t': [8, true], 'BYTE': [8, true], 'uchar': [8, true],
  'short': [16, false], 'short int': [16, false], 'signed short': [16, false], 'int16_t': [16, false], '__int16': [16, false],
  'unsigned short': [16, true], 'short unsigned int': [16, true], 'unsigned short int': [16, true], 'uint16_t': [16, true], 'WORD': [16, true], 'ushort': [16, true],
  'int': [32, false], 'signed': [32, false], 'signed int': [32, false], 'int32_t': [32, false], 'INT': [32, false], '__int32': [32, false],
  'unsigned': [32, true], 'unsigned int': [32, true], 'uint32_t': [32, true], 'DWORD': [32, true], 'UINT': [32, true], 'uint': [32, true],
  'long long': [64, false], 'long long int': [64, false], 'int64_t': [64, false], '__int64': [64, false], 'ptrdiff_t': [64, false], 'intptr_t': [64, false],
  'unsigned long long': [64, true], 'long long unsigned int': [64, true], 'unsigned long long int': [64, true], 'uint64_t': [64, true],
  'unsigned __int64': [64, true], 'size_t': [64, true], 'uintptr_t': [64, true],
};
/** Integer types whose width we do not assume, but whose values are certainly integers. */
const OTHER_INT = new Set(['long', 'long int', 'unsigned long', 'long unsigned int', 'wchar_t', 'char16_t', 'char32_t']);
const FLOAT_TYPES = new Set(['float', 'double', 'long double']);
const SIZEOF: Record<string, number> = {
  'char': 1, 'signed char': 1, 'unsigned char': 1, 'bool': 1, 'int8_t': 1, 'uint8_t': 1,
  'short': 2, 'unsigned short': 2, 'int16_t': 2, 'uint16_t': 2,
  'int': 4, 'unsigned': 4, 'unsigned int': 4, 'int32_t': 4, 'uint32_t': 4, 'float': 4,
  'long long': 8, 'unsigned long long': 8, 'int64_t': 8, 'uint64_t': 8, 'double': 8, '__int64': 8,
};

function normType(t: string | undefined): string {
  return (t ?? '').replace(/\b(const|volatile)\b/g, '').replace(/\s+/g, ' ').trim();
}

function isPointerType(t: string): boolean {
  return /\*$/.test(t) || /\(\*\)/.test(t);
}

/** Converts a debugger value string to a Val, strictly (anything ambiguous is Unsupported). */
export function toVal(n: Node): Val {
  const v = n.value.trim();
  const t = normType(n.type);
  if (isPointerType(t)) {
    if (n.memoryReference && /^0x[0-9a-f]+$/i.test(n.memoryReference)) return { k: 'ptr', v: BigInt(n.memoryReference) };
    const h = v.match(/^0x[0-9a-f]+/i);
    if (h && (/^0x[0-9a-f]+\s*$/i.test(v) || /^0x[0-9a-f]+\s+["{<]/i.test(v))) return { k: 'ptr', v: BigInt(h[0]) };
    if (/^(nullptr|NULL)$/.test(v)) return { k: 'ptr', v: 0n };
    throw new Unsupported(v);
  }
  if (t === 'bool' || v === 'true' || v === 'false') {
    if (v === 'true') return { k: 'int', v: 1n };
    if (v === 'false') return { k: 'int', v: 0n };
  }
  const known = INT_WIDTH[t];
  const isInt = !!known || OTHER_INT.has(t);
  const i = v.match(/^(-?\d+)(\s+'.*')?$/) ?? v.match(/^(-?0x[0-9a-f]+)$/i);
  if (i && isInt) {
    const raw = i[1].startsWith('-0x') ? -BigInt(i[1].slice(1)) : BigInt(i[1]);
    return { k: 'int', v: raw, u: known ? known[1] : /unsigned/.test(t) };
  }
  if (FLOAT_TYPES.has(t)) {
    if (/^-?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(v)) return { k: 'float', v: Number(v) };
    throw new Unsupported(v);
  }
  // Unknown (typedef / enum) type.
  const e = v.match(/^(?:[A-Za-z_]\w*::)*([A-Za-z_]\w*)(?:\s*\((-?\d+)\))?$/);
  if (e && !isInt) return { k: 'enum', name: e[1], v: e[2] !== undefined ? BigInt(e[2]) : undefined };
  if (/^-?\d+$/.test(v)) return { k: 'int', v: BigInt(v), maybeFloat: true };
  if (/^-?(\d+\.\d*|\.\d+)(e[-+]?\d+)?$/i.test(v)) return { k: 'float', v: Number(v) };
  throw new Unsupported(v);
}

export function valToString(v: Val): string {
  switch (v.k) {
    case 'int': return v.v.toString();
    case 'float': return String(v.v);
    case 'ptr': return '0x' + v.v.toString(16);
    case 'enum': return v.v !== undefined ? v.v.toString() : v.name;
    case 'enumConst': throw new Unsupported('enumerator');
  }
}

function truthy(v: Val): boolean {
  switch (v.k) {
    case 'int': case 'ptr': return v.v !== 0n;
    case 'float': return v.v !== 0;
    case 'enum': if (v.v !== undefined) return v.v !== 0n; throw new Unsupported('enum truthiness');
    case 'enumConst': throw new Unsupported('enumerator');
  }
}

function asNum(v: Val): IntVal | { k: 'float'; v: number } {
  if (v.k === 'int' || v.k === 'float') return v;
  if (v.k === 'enum' && v.v !== undefined) return { k: 'int', v: v.v };
  throw new Unsupported(`not a number: ${v.k}`);
}

const bool = (b: boolean): Val => ({ k: 'int', v: b ? 1n : 0n });

function equality(a: Val, b: Val): boolean {
  if (a.k === 'enumConst' || b.k === 'enumConst') {
    const c = (a.k === 'enumConst' ? a : b) as Extract<Val, { k: 'enumConst' }>;
    const o = a.k === 'enumConst' ? b : a;
    if (o.k === 'enumConst') return o.name === c.name;
    // Compared by enumerator name: the debugger displays the member's enumerator name.
    // (Aliased enumerators with different names but equal values would compare unequal.)
    if (o.k === 'enum') return o.name === c.name;
    throw new Unsupported('enumerator vs non-enum');
  }
  if (a.k === 'enum' && b.k === 'enum') return a.name === b.name;
  if (a.k === 'ptr' || b.k === 'ptr') {
    const x = a.k === 'ptr' || a.k === 'int' ? a.v : undefined;
    const y = b.k === 'ptr' || b.k === 'int' ? b.v : undefined;
    if (x === undefined || y === undefined) throw new Unsupported('pointer comparison');
    return x === y;
  }
  const x = asNum(a), y = asNum(b);
  if (x.k === 'int' && y.k === 'int') {
    if ((x.u || y.u) && (x.v < 0n || y.v < 0n)) throw new Unsupported('signed/unsigned comparison');
    return x.v === y.v;
  }
  return Number(x.v) === Number(y.v);
}

function binary(op: string, a: Val, b: Val): Val {
  if (op === '==' || op === '!=') return bool(equality(a, b) === (op === '=='));
  if (a.k === 'ptr' || b.k === 'ptr') throw new Unsupported('pointer arithmetic');
  const x = asNum(a), y = asNum(b);
  if (x.k === 'int' && y.k === 'int') {
    const p = x.v, q = y.v;
    const unsigned = !!(x.u || y.u);
    // Signed/unsigned mixing with negative operands follows C conversion rules we do not model.
    if (unsigned && (p < 0n || q < 0n)) throw new Unsupported('unsigned with negative operand');
    if ((op === '/' || op === '%') && (x.maybeFloat || y.maybeFloat)) throw new Unsupported('maybe-float division');
    let r: bigint;
    switch (op) {
      case '+': r = p + q; break;
      case '-': r = p - q; break;
      case '*': r = p * q; break;
      case '/': if (q === 0n) throw new Unsupported('division by zero'); r = p / q; break;
      case '%': if (q === 0n) throw new Unsupported('division by zero'); r = p % q; break;
      case '<<': if (q < 0n || q > 62n) throw new Unsupported('shift'); r = p << q; break;
      case '>>': if (q < 0n || q > 62n) throw new Unsupported('shift'); r = p >> q; break;
      case '&': r = p & q; break;
      case '|': r = p | q; break;
      case '^': r = p ^ q; break;
      case '<': return bool(p < q);
      case '<=': return bool(p <= q);
      case '>': return bool(p > q);
      case '>=': return bool(p >= q);
      default: throw new Unsupported(`operator ${op}`);
    }
    if (unsigned && r < 0n) throw new Unsupported('unsigned wrap-around');
    // Results beyond 32 bits could overflow an int expression in C; let the debugger decide.
    if (!unsigned && (r > 2147483647n || r < -2147483648n) && !(p > 2147483647n || q > 2147483647n || p < -2147483648n || q < -2147483648n)) {
      throw new Unsupported('possible int overflow');
    }
    return { k: 'int', v: r, u: unsigned, maybeFloat: x.maybeFloat || y.maybeFloat };
  }
  const p = Number(x.v), q = Number(y.v);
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
  throw new Unsupported(`operator ${op}`);
}

function cast(typeText: string, v: Val): Val {
  const t = normType(typeText);
  if (/\*$/.test(t)) {
    if (v.k === 'ptr' || (v.k === 'int' && !v.maybeFloat)) return { k: 'ptr', v: v.v };
    throw new Unsupported('pointer cast');
  }
  const w = INT_WIDTH[t];
  if (w) {
    const [bits, unsigned] = w;
    let n: bigint;
    if (v.k === 'ptr') n = v.v;
    else if (v.k === 'int' && !v.maybeFloat) n = v.v;
    else if (v.k === 'enum' && v.v !== undefined) n = v.v;
    else if (v.k === 'float' && Number.isFinite(v.v)) n = BigInt(Math.trunc(v.v));
    else throw new Unsupported(`cast to ${t}`);
    if (bits === 1) return { k: 'int', v: n !== 0n ? 1n : 0n };
    return { k: 'int', v: unsigned ? BigInt.asUintN(bits, n) : BigInt.asIntN(bits, n), u: unsigned };
  }
  if (FLOAT_TYPES.has(t)) {
    const n = asNum(v);
    if (n.k === 'float') return n;
    return { k: 'float', v: Number(n.v) };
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
  | { t: 'unary'; op: string; x: Ast }
  | { t: 'binary'; op: string; a: Ast; b: Ast }
  | { t: 'cond'; c: Ast; a: Ast; b: Ast }
  | { t: 'cast'; type: string; x: Ast };

function parseIntLiteral(s0: string): bigint {
  const s = s0.replace(/'/g, '').replace(/[uUlL]+$/, '');
  if (/^0[xX][0-9a-fA-F]+$/.test(s)) return BigInt(s);
  if (/^0[bB][01]+$/.test(s)) return BigInt(s);
  if (/^0[0-7]+$/.test(s)) return BigInt('0o' + s.slice(1));
  if (/^\d+$/.test(s)) return BigInt(s);
  throw new Unsupported(`literal ${s0}`);
}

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
    const allTypeish = inner.every(t => t.kind === 'id' || (t.kind === 'op' && (t.text === '*' || t.text === '::')));
    if (!allTypeish) return undefined;
    const ty = text(i + 1, end);
    const base = normType(ty.replace(/\*+$/, ''));
    if (base in INT_WIDTH || FLOAT_TYPES.has(base) || base === 'void' || ty.endsWith('*')) return { type: ty, end: end + 1 };
    if (OTHER_INT.has(base)) throw new Unsupported(`cast to ${base}`);
    return undefined;
  }

  function primary(): Ast {
    const t = peek();
    if (!t) throw new Unsupported('eof');
    if (t.kind === 'num') {
      i++;
      const s = t.text;
      if (/^0[xXbB]/.test(s) || !/[.eEfF]/.test(s.replace(/[uUlL]+$/, ''))) return { t: 'val', v: { k: 'int', v: parseIntLiteral(s), u: /[uU]/.test(s) } };
      return { t: 'val', v: { k: 'float', v: Number(s.replace(/[fFlL]+$/, '')) } };
    }
    if (t.kind === 'id') {
      if (t.text === 'true' || t.text === 'false') { i++; return { t: 'val', v: bool(t.text === 'true') }; }
      if (t.text === 'sizeof') {
        i++;
        if (!isOp(peek(), '(')) throw new Unsupported('sizeof expr');
        const end = matching(i);
        const ty = normType(text(i + 1, end));
        i = end + 1;
        if (!(ty in SIZEOF)) throw new Unsupported(`sizeof(${ty})`);
        return { t: 'val', v: { k: 'int', v: BigInt(SIZEOF[ty]), u: true } };
      }
      // Qualified name: only usable as an enumerator in == / != (checked at evaluation).
      if (isOp(peek(1), '::')) {
        let last = t.text;
        i++;
        while (isOp(peek(), '::') && peek(1)?.kind === 'id') { last = peek(1)!.text; i += 2; }
        if (isOp(peek(), '(') || isOp(peek(), '<') || isOp(peek(), '.') || isOp(peek(), '->') || isOp(peek(), '[')) throw new Unsupported('qualified expression');
        return { t: 'val', v: { k: 'enumConst', name: last } };
      }
      if (isOp(peek(1), '(') || isOp(peek(1), '[') || isOp(peek(1), '<')) throw new Unsupported('call/index/template');
      i++;
      return { t: 'root', text: t.text };
    }
    if (isOp(t, '(')) {
      const end = matching(i);
      const after = toks[end + 1];
      // An opaque root such as "(*(p))" or "(arr[3])" followed by member access.
      if (isOp(after, '.')) {
        const inner = text(i + 1, end);
        const save = i;
        try {
          i = i + 1;
          const ast = expression(0);
          if (i !== end) throw new Unsupported('not a simple group');
          i = end + 1;
          return ast;
        } catch {
          i = save;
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

  get sessionCache(): Map<string, unknown> | undefined { return this.inner.sessionCache; }
  get memoryReferenceIsAddress(): boolean | undefined { return this.inner.memoryReferenceIsAddress; }

  readMemory(address: bigint, length: number): Promise<Uint8Array> {
    if (!this.inner.readMemory) return Promise.reject(new Error('readMemory is not supported'));
    return this.inner.readMemory(address, length);
  }

  async evaluate(expr: string): Promise<EvalResult> {
    let ast: Ast | undefined;
    try { ast = parseLocal(expr); } catch { ast = undefined; }
    if (ast && ast.t !== 'root') {
      try {
        if (ast.t === 'member') {
          // A member path: the debugger's own variable (keeps type, children, memoryReference).
          const n = await this.node(ast);
          this.stats.local++;
          return { value: n.value, type: n.type, variablesReference: n.variablesReference, memoryReference: n.memoryReference };
        }
        const v = await this.evalAst(ast);
        const value = valToString(v);
        this.stats.local++;
        return { value, type: v.k === 'ptr' ? 'void *' : undefined, variablesReference: 0, memoryReference: v.k === 'ptr' ? '0x' + v.v.toString(16) : undefined };
      } catch {
        // Unsupported or anything unexpected: ask the debugger.
      }
    }
    this.stats.remote++;
    return this.inner.evaluate(expr);
  }

  private async node(ast: Ast): Promise<Node> {
    if (ast.t === 'root') return this.inner.evaluate(ast.text);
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
      case 'root': case 'member': return toVal(await this.node(ast));
      case 'cast': return cast(ast.type, await this.evalAst(ast.x));
      case 'unary': {
        const x = await this.evalAst(ast.x);
        if (ast.op === '!') return bool(!truthy(x));
        const n = asNum(x);
        if (ast.op === '+') return n;
        if (n.k === 'float') { if (ast.op === '-') return { k: 'float', v: -n.v }; throw new Unsupported(ast.op); }
        if (n.u) throw new Unsupported(`unary ${ast.op} on unsigned`);
        if (ast.op === '-') return { ...n, v: -n.v };
        if (ast.op === '~') return { ...n, v: ~n.v };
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
