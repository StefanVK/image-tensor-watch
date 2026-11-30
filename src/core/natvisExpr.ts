// Rewrites natvis-style expressions (implicit member access, `this`, $T1.. template parameters,
// trailing format specifiers) into standalone C/C++ expressions any debugger can evaluate:
//
//   rewriteExpression("step.p[0] * rows", "img")  ->  "(img).step.p[0] * (img).rows"
//   rewriteExpression("((int*)(this))[1]", "img") ->  "((int*)((&(img))))[1]"
//
// This is a heuristic tokenizer, not a C++ parser. It understands casts, sizeof(type),
// *_cast<type>(...), qualified names and member access chains, which covers natvis in practice.

const KEYWORDS = new Set([
  'sizeof', 'alignof', 'decltype', 'typeid', 'static_cast', 'reinterpret_cast', 'const_cast', 'dynamic_cast',
  'true', 'false', 'nullptr', 'NULL', 'this', 'new', 'delete', 'operator', 'template', 'typename',
  'const', 'volatile', 'unsigned', 'signed', 'char', 'short', 'int', 'long', 'float', 'double', 'void', 'bool',
  'wchar_t', 'char8_t', 'char16_t', 'char32_t', 'struct', 'class', 'union', 'enum', 'auto',
  '__int8', '__int16', '__int32', '__int64', '__ptr64', '__ptr32',
]);

/** Identifiers that are (almost always) type names in natvis expressions. */
const COMMON_TYPES = new Set([
  'int8_t', 'uint8_t', 'int16_t', 'uint16_t', 'int32_t', 'uint32_t', 'int64_t', 'uint64_t',
  'size_t', 'ptrdiff_t', 'intptr_t', 'uintptr_t', 'BYTE', 'WORD', 'DWORD', 'UINT', 'INT', 'UINT8', 'UINT16',
  'UINT32', 'UINT64', 'INT8', 'INT16', 'INT32', 'INT64', 'uchar', 'ushort', 'uint', 'schar', 'half',
]);

const BUILTIN_TYPE_WORDS = new Set([
  'const', 'volatile', 'unsigned', 'signed', 'char', 'short', 'int', 'long', 'float', 'double', 'void', 'bool',
  'wchar_t', 'char8_t', 'char16_t', 'char32_t', 'struct', 'class', 'union', 'enum',
  '__int8', '__int16', '__int32', '__int64', '__ptr64', '__ptr32',
]);

type TokKind = 'id' | 'num' | 'str' | 'op' | 'ws' | 'tparam';
interface Tok { kind: TokKind; text: string }

const OPS = ['->*', '<<=', '>>=', '...', '->', '::', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||', '++', '--',
  '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '.*'];

export function tokenize(s: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    let m: RegExpMatchArray | null;
    const rest = s.slice(i);
    if ((m = rest.match(/^\s+/))) out.push({ kind: 'ws', text: m[0] });
    else if ((m = rest.match(/^\$T\d+/))) out.push({ kind: 'tparam', text: m[0] });
    else if ((m = rest.match(/^[A-Za-z_$][\w$]*/))) out.push({ kind: 'id', text: m[0] });
    else if ((m = rest.match(/^(0[xX][0-9a-fA-F']+|0[bB][01']+|(\d[\d']*\.?[\d']*|\.\d+)([eE][-+]?\d+)?)[uUlLfF]*/))) out.push({ kind: 'num', text: m[0] });
    else if (c === '"' || c === "'") {
      let j = i + 1;
      while (j < s.length && s[j] !== c) { if (s[j] === '\\') j++; j++; }
      out.push({ kind: 'str', text: s.slice(i, j + 1) });
      i = j + 1;
      continue;
    } else {
      const op = OPS.find(o => rest.startsWith(o));
      out.push({ kind: 'op', text: op ?? c });
      i += (op ?? c).length;
      continue;
    }
    i += m[0].length;
  }
  return out;
}

/** Strips a trailing natvis format specifier ("data,x", "ptr,[n]na", "s,s8b") at paren depth 0. */
export function stripFormatSpecifier(expr: string): string {
  let depth = 0;
  let lastComma = -1;
  let quote = '';
  for (let i = 0; i < expr.length; i++) {
    const c = expr[i];
    if (quote) { if (c === '\\') i++; else if (c === quote) quote = ''; continue; }
    if (c === '"' || c === "'") quote = c;
    else if ('([{<'.includes(c)) depth++;
    else if (')]}>'.includes(c)) depth--;
    else if (c === ',' && depth <= 0) lastComma = i;
  }
  if (lastComma < 0) return expr;
  const spec = expr.slice(lastComma + 1).trim();
  if (/^(\[[^\]]*\])?[a-zA-Z0-9!]*$/.test(spec) && spec.length > 0) return expr.slice(0, lastComma).trim();
  return expr;
}

function significant(toks: Tok[], i: number, dir: 1 | -1): number {
  let k = i + dir;
  while (k >= 0 && k < toks.length && toks[k].kind === 'ws') k += dir;
  return k;
}

function isTypeWord(t: Tok | undefined): boolean {
  return !!t && t.kind === 'id' && (BUILTIN_TYPE_WORDS.has(t.text) || COMMON_TYPES.has(t.text));
}

/**
 * Returns the index of the matching ')' if the '(' at `open` starts a type-id, e.g. "(int*)",
 * "(unsigned char)", "(cv::Vec3b*)", "(MyType<float>*)"; otherwise -1.
 */
function typeIdParenEnd(toks: Tok[], open: number): number {
  let depth = 0;
  let k = open;
  let sawTypeWord = false;
  let sawId = false;
  let lastSig: Tok | undefined;
  for (k = open + 1; k < toks.length; k++) {
    const t = toks[k];
    if (t.kind === 'ws') continue;
    if (t.kind === 'op' && t.text === ')' && depth === 0) break;
    if (t.kind === 'op' && t.text === '<') depth++;
    else if (t.kind === 'op' && t.text === '>') depth--;
    else if (t.kind === 'op' && t.text === '>>') depth -= 2;
    else if (t.kind === 'id') { sawId = true; if (isTypeWord(t)) sawTypeWord = true; }
    else if (t.kind === 'tparam') { sawId = true; sawTypeWord = true; }
    else if (t.kind === 'num' && depth > 0) { /* template value arg */ }
    else if (t.kind === 'op' && (t.text === '::' || t.text === '*' || t.text === '&' || t.text === ',' && depth > 0)) { /* ok */ }
    else return -1;
    lastSig = t;
  }
  if (k >= toks.length || !sawId) return -1;
  const endsWithPtr = lastSig?.kind === 'op' && (lastSig.text === '*' || lastSig.text === '&');
  if (sawTypeWord || endsWithPtr) return k;
  // "(Name)" followed by an operand start is a cast: (Foo)x, (Foo)(x). "(name) * 3" is not.
  const next = toks[significant(toks, k, 1)];
  if (next && (next.kind === 'id' || next.kind === 'num' || (next.kind === 'op' && next.text === '('))) {
    // Only qualified names or template-ids are confidently types; a bare identifier like (rows)(x)
    // never appears in real natvis, so treat it as a cast too.
    return k;
  }
  return -1;
}

export interface RewriteOptions {
  /** Template arguments for $T1, $T2, ... */
  templateArgs?: readonly string[];
  /**
   * Member names of the object, when known. Then only these identifiers are rewritten to members;
   * others (enumerators, globals, type names, free functions) are left as they are.
   */
  members?: ReadonlySet<string>;
}

/**
 * Rewrites a natvis expression evaluated in the context of object `obj` (an expression of the
 * object type, not a pointer) into a standalone expression.
 */
export function rewriteExpression(expr: string, obj: string, opts: RewriteOptions = {}): string {
  const toks = tokenize(stripFormatSpecifier(expr));
  const objRef = `(${obj})`;
  const thisPtr = `(&${objRef})`;
  const skip = new Set<number>(); // token indices that are part of a type-id and must not be rewritten

  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t.kind === 'op' && t.text === '(') {
      const end = typeIdParenEnd(toks, i);
      const prev = toks[significant(toks, i, -1)];
      const isSizeof = prev?.kind === 'id' && (prev.text === 'sizeof' || prev.text === 'alignof');
      if (end >= 0 && (isSizeof || !(prev && (prev.kind === 'id' && !KEYWORDS.has(prev.text))))) {
        for (let k = i + 1; k < end; k++) skip.add(k);
      }
    }
    if (t.kind === 'id' && /_cast$/.test(t.text)) {
      // static_cast<T>(...): skip the template argument list.
      const lt = significant(toks, i, 1);
      if (toks[lt]?.text === '<') {
        let depth = 0;
        for (let k = lt; k < toks.length; k++) {
          if (toks[k].text === '<') depth++;
          else if (toks[k].text === '>') depth--;
          else if (toks[k].text === '>>') depth -= 2;
          skip.add(k);
          if (depth <= 0) break;
        }
      }
    }
  }

  let out = '';
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t.kind === 'tparam') {
      const idx = Number(t.text.slice(2)) - 1;
      out += opts.templateArgs?.[idx] ?? t.text;
      continue;
    }
    if (t.kind !== 'id' || skip.has(i)) { out += t.text; continue; }
    if (t.text === 'this') { out += thisPtr; continue; }
    if (KEYWORDS.has(t.text)) { out += t.text; continue; }
    const prev = toks[significant(toks, i, -1)];
    const next = toks[significant(toks, i, 1)];
    if (prev && prev.kind === 'op' && (prev.text === '.' || prev.text === '->' || prev.text === '::' || prev.text === '.*' || prev.text === '->*')) {
      out += t.text; continue;
    }
    if (next && next.kind === 'op' && next.text === '::') { out += t.text; continue; }
    if (opts.members && !opts.members.has(t.text)) { out += t.text; continue; }
    // A type name used in a template argument position, e.g. Foo<int>: handled by skip for casts;
    // anything else is treated as a member of the object.
    out += `${objRef}.${t.text}`;
  }
  return out;
}

/**
 * Expands a natvis DisplayString ("{{UINT8, {cols} x {rows}}}") by evaluating each {expr}.
 * `evalFn` receives already-rewritten expressions.
 */
export async function expandDisplayString(
  text: string,
  obj: string,
  evalFn: (expr: string) => Promise<string>,
  opts: RewriteOptions = {},
): Promise<string> {
  let out = '';
  let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (c === '{' && text[i + 1] === '{') { out += '{'; i += 2; continue; }
    if (c === '}' && text[i + 1] === '}') { out += '}'; i += 2; continue; }
    if (c === '{') {
      let depth = 1;
      let j = i + 1;
      while (j < text.length && depth > 0) {
        if (text[j] === '{') depth++;
        else if (text[j] === '}') depth--;
        j++;
      }
      const inner = text.slice(i + 1, j - 1);
      out += await evalFn(rewriteExpression(inner, obj, opts));
      i = j;
      continue;
    }
    out += c;
    i++;
  }
  return out;
}

/** Interprets a debugger result as a boolean (for natvis Condition attributes). */
export function isTruthy(value: string): boolean {
  const v = value.trim().toLowerCase();
  if (v === 'true') return true;
  if (v === 'false' || v === '') return false;
  const hex = v.match(/^0x([0-9a-f]+)/);
  if (hex) return /[1-9a-f]/.test(hex[1]);
  const num = v.match(/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?/);
  if (num) return Number(num[0]) !== 0;
  return false;
}
