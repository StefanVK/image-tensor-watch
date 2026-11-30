import { parseXml, walk, XmlElement } from './xml';

/** Image Watch's UIVisualizer service id; natvis types referencing it are image types. */
export const IMAGE_WATCH_SERVICE_ID = '{A452AFEA-3DF6-46BB-9177-C0B08F318025}';

/** The child items Image Watch (and this extension) reads from a type's <Expand>. */
export const IMAGE_ITEM_NAMES = ['[type]', '[channels]', '[width]', '[height]', '[planes]', '[data]', '[stride]', '[range]'] as const;
export type ImageItemName = typeof IMAGE_ITEM_NAMES[number];

export interface DisplayStringDef { condition?: string; text: string }

export interface NatvisItemDef {
  name: ImageItemName;
  kind: 'item' | 'synthetic';
  condition?: string;
  /** Expression for <Item>. */
  expr?: string;
  /** DisplayStrings for <Synthetic> (first whose condition holds wins). */
  displayStrings?: DisplayStringDef[];
}

export interface NatvisTypeDef {
  names: string[];           // Name + AlternativeType names (patterns)
  priority: number;
  items: NatvisItemDef[];    // image items only, in document order
  isImageWatchType: boolean; // declares the Image Watch UIVisualizer
  file: string;
  order: number;             // global order for stable sorting
}

const PRIORITIES: Record<string, number> = { Low: 0, MediumLow: 1, Medium: 2, MediumHigh: 3, High: 4 };
let orderCounter = 0;

export function parseNatvis(src: string, file = ''): NatvisTypeDef[] {
  const doc = parseXml(src);
  const out: NatvisTypeDef[] = [];
  for (const el of walk(doc)) {
    if (el.name !== 'Type' || !el.attrs.Name) continue;
    const names = [el.attrs.Name];
    let isImageWatchType = false;
    const items: NatvisItemDef[] = [];
    for (const c of el.children) {
      if (c.name === 'AlternativeType' && c.attrs.Name) names.push(c.attrs.Name);
      if (c.name === 'UIVisualizer' && sameGuid(c.attrs.ServiceId, IMAGE_WATCH_SERVICE_ID)) isImageWatchType = true;
      if (c.name === 'Expand') collectItems(c, items);
    }
    if (!isImageWatchType && items.length === 0) continue;
    out.push({
      names,
      priority: PRIORITIES[el.attrs.Priority ?? 'Medium'] ?? 2,
      items,
      isImageWatchType,
      file,
      order: orderCounter++,
    });
  }
  return out;
}

function collectItems(expand: XmlElement, items: NatvisItemDef[]): void {
  for (const c of expand.children) {
    const name = c.attrs.Name as ImageItemName | undefined;
    if (!name || !(IMAGE_ITEM_NAMES as readonly string[]).includes(name)) continue;
    if (c.name === 'Item') {
      items.push({ name, kind: 'item', condition: c.attrs.Condition, expr: c.text.trim() });
    } else if (c.name === 'Synthetic') {
      const displayStrings = c.children
        .filter(d => d.name === 'DisplayString')
        .map(d => ({ condition: d.attrs.Condition, text: d.text.trim() }));
      items.push({ name, kind: 'synthetic', condition: c.attrs.Condition, displayStrings });
    }
  }
}

function sameGuid(a: string | undefined, b: string): boolean {
  if (!a) return false;
  const norm = (s: string) => s.replace(/[{}\s]/g, '').toUpperCase();
  return norm(a) === norm(b);
}

// ---------------------------------------------------------------------------------------------
// Type names

/**
 * Normalizes a debugger type string: strips cv-qualifiers, references, class/struct keywords
 * and insignificant whitespace, so "const cv::Mat_<unsigned char > &" -> "cv::Mat_<unsigned char>".
 */
export function normalizeTypeName(t: string): string {
  let s = t.replace(/\b(const|volatile|class|struct|union|enum|__ptr64|__ptr32|__unaligned)\b/g, ' ');
  s = s.replace(/&&?\s*$/, '');
  s = s.replace(/\s+/g, ' ').trim();
  s = s.replace(/\s*([<>,*&:])\s*/g, '$1');
  s = s.replace(/::\s+/g, '::');
  return s.trim();
}

/** If `t` (normalized) is a pointer type, returns the pointee; else undefined. */
export function pointeeType(t: string): string | undefined {
  return t.endsWith('*') ? t.slice(0, -1).trim() : undefined;
}

type Seg = string | Seg[][];

/** Parses "A::B<x,C<y>>::D" into ['A::B', [['x'], ['C', [['y']]]], '::D'] (args are Seg sequences). */
function parseSegs(s: string): Seg[] {
  const segs: Seg[] = [];
  let i = 0;
  function parseSeq(stopChars: string): Seg[] {
    const out: Seg[] = [];
    let text = '';
    while (i < s.length) {
      const c = s[i];
      if (stopChars.includes(c)) break;
      if (c === '<') {
        if (text) { out.push(text); text = ''; }
        i++;
        const args: Seg[][] = [];
        while (i < s.length && s[i] !== '>') {
          args.push(parseSeq(',>'));
          if (s[i] === ',') i++;
        }
        i++; // '>'
        out.push(args);
      } else {
        text += c;
        i++;
      }
    }
    if (text) out.push(text);
    return out;
  }
  segs.push(...parseSeq(''));
  return segs;
}

function segsToString(segs: Seg[]): string {
  return segs.map(s => (typeof s === 'string' ? s : '<' + s.map(segsToString).join(',') + '>')).join('');
}

function matchSegs(p: Seg[], t: Seg[], binds: string[]): boolean {
  // A lone '*' pattern matches anything.
  if (p.length === 1 && p[0] === '*') { binds.push(segsToString(t)); return true; }
  if (p.length !== t.length) return false;
  for (let k = 0; k < p.length; k++) {
    const a = p[k], b = t[k];
    if (typeof a === 'string' || typeof b === 'string') {
      if (a !== b) return false;
      continue;
    }
    // Template argument lists.
    if (a.length === 1 && a[0].length === 1 && a[0][0] === '*' && b.length > 1) {
      for (const arg of b) binds.push(segsToString(arg));
      continue;
    }
    if (a.length !== b.length) return false;
    for (let q = 0; q < a.length; q++) if (!matchSegs(a[q], b[q], binds)) return false;
  }
  return true;
}

/**
 * Matches a natvis type pattern (with '*' wildcards for template arguments) against a normalized
 * type name. Returns the template arguments bound to the wildcards ($T1, $T2, ...) or undefined.
 */
export function matchTypePattern(pattern: string, typeName: string): string[] | undefined {
  const p = normalizeTypeName(pattern);
  const t = normalizeTypeName(typeName);
  if (p === t) return templateArgs(t);
  if (!p.includes('*') || !p.includes('<')) return undefined;
  const binds: string[] = [];
  return matchSegs(parseSegs(p), parseSegs(t), binds) ? binds : undefined;
}

/** Top-level template arguments of the last templated segment (used for $T1.. on exact matches). */
function templateArgs(t: string): string[] {
  const segs = parseSegs(t);
  for (let k = segs.length - 1; k >= 0; k--) {
    const s = segs[k];
    if (typeof s !== 'string') return s.map(segsToString);
  }
  return [];
}

export interface NatvisMatch { def: NatvisTypeDef; templateArgs: string[] }

export function findNatvisTypes(defs: readonly NatvisTypeDef[], typeName: string): NatvisMatch[] {
  const out: NatvisMatch[] = [];
  for (const def of defs) {
    for (const n of def.names) {
      const binds = matchTypePattern(n, typeName);
      if (binds) { out.push({ def, templateArgs: binds }); break; }
    }
  }
  // Higher priority first; exact (non-wildcard) names before wildcard ones; then document order.
  return out.sort((a, b) =>
    b.def.priority - a.def.priority ||
    Number(a.def.names[0].includes('*')) - Number(b.def.names[0].includes('*')) ||
    a.def.order - b.def.order);
}
