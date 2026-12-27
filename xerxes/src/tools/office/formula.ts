// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Works out spreadsheet formulas, so a workbook made here opens with its results already in place and a broken formula is
 * reported before anyone sees it. It covers what office work uses; a function it does not know is left for Excel.
 */

export type CellValue = number | string | boolean | null
export class FormulaError { constructor(readonly code: string) {} }
/** Raised for a formula that Excel may handle but this reader cannot. */
export class UnknownFormulaError extends Error { constructor(message: string) { super(message); this.name = 'UnknownFormulaError' } }

type Scalar = CellValue | FormulaError
type Grid = readonly (readonly Scalar[])[]
type Value = Scalar | Grid
interface Reference { readonly sheet: string | undefined; readonly r1: number; readonly c1: number; readonly r2: number; readonly c2: number; readonly range: boolean }
type Node =
  | { readonly k: 'value'; readonly value: Scalar } | { readonly k: 'ref'; readonly ref: Reference }
  | { readonly k: 'unary'; readonly op: '-' | '+' | '%'; readonly a: Node } | { readonly k: 'binary'; readonly op: string; readonly a: Node; readonly b: Node }
  | { readonly k: 'call'; readonly name: string; readonly args: readonly (Node | undefined)[] }

/** A sheet as this reader needs it: what was typed in a cell, a formula starting with "=" included. */
export interface FormulaSheet { readonly name: string; readonly rows: number; readonly columns: number; cell(row: number, column: number): CellValue }
export interface FormulaResult { readonly value?: CellValue; readonly error?: string; readonly unknown?: string }

const ERR = { div: new FormulaError('#DIV/0!'), value: new FormulaError('#VALUE!'), ref: new FormulaError('#REF!'), name: new FormulaError('#NAME?'), na: new FormulaError('#N/A'), num: new FormulaError('#NUM!') }
const MAX_ROW = 1_048_576, MAX_COLUMN = 16_384, MAX_DEPTH = 400
const CELL = /^\$?([A-Z]{1,3})\$?([1-9]\d*)/iu, TOKEN = /\s*(?:("(?:[^"]|"")*")|(#(?:DIV\/0!|VALUE!|REF!|NAME\?|N\/A|NUM!|NULL!))|(\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)|((?:'(?:[^']|'')+'|[\p{L}_][\p{L}\p{N}_.]*)!)?(\$?[A-Z]{1,3}\$?[1-9]\d*(?::\$?[A-Z]{1,3}\$?[1-9]\d*)?(?![\p{L}\p{N}_(.])|\$?[A-Z]{1,3}:\$?[A-Z]{1,3}(?![\p{L}\p{N}_(])|\$?[1-9]\d*:\$?[1-9]\d*)|([\p{L}_][\p{L}\p{N}_.]*)|(<>|<=|>=|[-+*/^&=<>%(),;{}]))/iuy

export const columnNumber = (letters: string): number => [...letters.toUpperCase()].reduce((n, ch) => n * 26 + ch.charCodeAt(0) - 64, 0)
export function columnName(index: number): string {
  let letters = ''
  for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) letters = String.fromCharCode(65 + ((n - 1) % 26)) + letters
  return letters
}
export const isGrid = (v: Value): v is Grid => Array.isArray(v)

interface Token { readonly kind: 'text' | 'error' | 'number' | 'ref' | 'name' | 'op'; readonly text: string; readonly sheet?: string }

function tokenize(source: string): Token[] {
  const out: Token[] = []
  TOKEN.lastIndex = 0
  while (TOKEN.lastIndex < source.length) {
    const at = TOKEN.lastIndex
    if (!source.slice(at).trim()) break
    const m = TOKEN.exec(source)
    if (!m) throw new UnknownFormulaError(`cannot be read near "${source.slice(at, at + 12).trim()}"`)
    const [, text, error, number, sheet, ref, name, op] = m
    if (text !== undefined) out.push({ kind: 'text', text: text.slice(1, -1).replaceAll('""', '"') })
    else if (error !== undefined) out.push({ kind: 'error', text: error.toUpperCase() })
    else if (number !== undefined) out.push({ kind: 'number', text: number })
    else if (ref !== undefined) out.push({ kind: 'ref', text: ref.replaceAll('$', ''), ...(sheet === undefined ? {} : { sheet: sheet.slice(0, -1).replace(/^'|'$/gu, '').replaceAll("''", "'") }) })
    else if (name !== undefined) out.push({ kind: 'name', text: name })
    else out.push({ kind: 'op', text: op! })
  }
  return out
}

function parseReference(text: string, sheet: string | undefined): Reference {
  const [a, b] = text.toUpperCase().split(':') as [string, string | undefined]
  const cell = (t: string): [number, number] | undefined => { const m = CELL.exec(t); return m && m[0].length === t.length ? [Number(m[2]) - 1, columnNumber(m[1]!) - 1] : undefined }
  const from = cell(a), to = b === undefined ? from : cell(b)
  if (from && to) return { sheet, r1: Math.min(from[0], to[0]), c1: Math.min(from[1], to[1]), r2: Math.max(from[0], to[0]), c2: Math.max(from[1], to[1]), range: b !== undefined }
  if (/^\d+$/u.test(a)) return { sheet, r1: Math.min(Number(a), Number(b)) - 1, c1: 0, r2: Math.max(Number(a), Number(b)) - 1, c2: MAX_COLUMN - 1, range: true }
  return { sheet, r1: 0, c1: Math.min(columnNumber(a), columnNumber(b!)) - 1, r2: MAX_ROW - 1, c2: Math.max(columnNumber(a), columnNumber(b!)) - 1, range: true }
}

/** Parse a formula, with or without its "=". */
export function parseFormula(source: string): Node {
  const tokens = tokenize(source.replace(/^\s*=/u, ''))
  let at = 0
  const peek = (): Token | undefined => tokens[at], isOp = (...ops: string[]): boolean => peek()?.kind === 'op' && ops.includes(peek()!.text)
  const expect = (op: string): void => { if (!isOp(op)) throw new UnknownFormulaError(`is missing "${op}"`); at += 1 }
  const level = (ops: readonly string[], next: () => Node): (() => Node) => () => {
    let a = next()
    while (isOp(...ops)) { const op = tokens[at++]!.text; a = { k: 'binary', op, a, b: next() } }
    return a
  }
  const primary = (): Node => {
    const t = tokens[at++]
    if (!t) throw new UnknownFormulaError('ends too early')
    if (t.kind === 'text') return { k: 'value', value: t.text }
    if (t.kind === 'number') return { k: 'value', value: Number(t.text) }
    if (t.kind === 'error') return { k: 'value', value: new FormulaError(t.text) }
    if (t.kind === 'ref') return { k: 'ref', ref: parseReference(t.text, t.sheet) }
    if (t.kind === 'name') {
      const name = t.text.toUpperCase().replace(/^_XLFN\.(?:_XLWS\.)?/u, '')
      if (isOp('(')) {
        at += 1
        const args: (Node | undefined)[] = []
        while (!isOp(')')) {
          if (isOp(',', ';')) { args.push(undefined); at += 1; continue }
          args.push(compare())
          if (isOp(',', ';')) { at += 1; if (isOp(')')) args.push(undefined) } else if (!isOp(')')) throw new UnknownFormulaError(`has something unexpected inside ${name}()`)
        }
        at += 1
        return { k: 'call', name, args }
      }
      if (name === 'TRUE' || name === 'FALSE') return { k: 'value', value: name === 'TRUE' }
      throw new UnknownFormulaError(`uses the name ${t.text}, which is not defined here`)
    }
    if (t.text === '(') { const inner = compare(); expect(')'); return inner }
    throw new UnknownFormulaError(`has an unexpected "${t.text}"`)
  }
  const percent = (): Node => { let a = primary(); while (isOp('%')) { at += 1; a = { k: 'unary', op: '%', a } } return a }
  const unary = (): Node => { if (isOp('-', '+')) { const op = tokens[at++]!.text as '-' | '+'; return { k: 'unary', op, a: unary() } } return percent() }
  const compare: () => Node = level(['=', '<>', '<', '>', '<=', '>='], level(['&'], level(['+', '-'], level(['*', '/'], level(['^'], unary)))))
  const node = compare()
  if (at < tokens.length) throw new UnknownFormulaError(`has something left over: "${tokens[at]!.text}"`)
  return node
}

export function toNumber(v: Scalar): number | FormulaError {
  if (v instanceof FormulaError) return v
  if (v === null) return 0
  if (typeof v === 'number') return v
  if (typeof v === 'boolean') return v ? 1 : 0
  const text = v.trim(), plain = Number(text.replace(/^[$€£]/u, '').replaceAll(',', '').replace(/%$/u, ''))
  if (!text || Number.isNaN(plain)) return dateSerial(text) ?? ERR.value
  return text.endsWith('%') ? plain / 100 : plain
}
const toText = (v: Scalar): string => v === null || v instanceof FormulaError ? '' : typeof v === 'boolean' ? (v ? 'TRUE' : 'FALSE') : typeof v === 'number' ? String(Number(v.toPrecision(15))) : v
const EPOCH = Date.UTC(1899, 11, 30), DAY = 86_400_000
export const serialOf = (date: Date): number => Math.round((Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()) - EPOCH) / DAY)
export const dateOf = (serial: number): Date => new Date(EPOCH + Math.floor(serial) * DAY)
/** The day number of a date written as 2026-12-31. */
export function dateSerial(text: string): number | undefined {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/u.exec(text)
  if (!m) return undefined
  const date = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])))
  return date.getUTCMonth() === Number(m[2]) - 1 && date.getUTCDate() === Number(m[3]) ? serialOf(date) : undefined
}
const lastDay = (y: number, m: number): number => new Date(Date.UTC(y, m + 1, 0)).getUTCDate()
function shiftMonths(serial: number, months: number, end: boolean): number {
  const d = dateOf(serial), first = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + Math.trunc(months), 1)), last = lastDay(first.getUTCFullYear(), first.getUTCMonth())
  return serialOf(new Date(Date.UTC(first.getUTCFullYear(), first.getUTCMonth(), end ? last : Math.min(d.getUTCDate(), last))))
}

function compareScalars(a: Scalar, b: Scalar): number {
  const rank = (v: Scalar): number => typeof v === 'number' ? 0 : typeof v === 'string' ? 1 : 2
  const x = a ?? (typeof b === 'string' ? '' : typeof b === 'boolean' ? false : 0), y = b ?? (typeof a === 'string' ? '' : typeof a === 'boolean' ? false : 0)
  if (rank(x) !== rank(y)) return rank(x) - rank(y)
  if (typeof x === 'string') { const s = x.toLowerCase(), t = (y as string).toLowerCase(); return s < t ? -1 : s > t ? 1 : 0 }
  return Number(x) - Number(y)
}

function binary(op: string, a: Scalar, b: Scalar): Scalar {
  if (a instanceof FormulaError) return a
  if (b instanceof FormulaError) return b
  if (op === '&') return toText(a) + toText(b)
  if ('=<><=>='.includes(op) && op !== '') {
    const c = compareScalars(a, b)
    return op === '=' ? c === 0 : op === '<>' ? c !== 0 : op === '<' ? c < 0 : op === '>' ? c > 0 : op === '<=' ? c <= 0 : c >= 0
  }
  const x = toNumber(a), y = toNumber(b)
  if (x instanceof FormulaError) return x
  if (y instanceof FormulaError) return y
  if (op === '/') return y === 0 ? ERR.div : x / y
  const out = op === '+' ? x + y : op === '-' ? x - y : op === '*' ? x * y : x ** y
  return Number.isFinite(out) ? out : ERR.num
}

const gridOf = (v: Value): Grid => isGrid(v) ? v : [[v]]
const flat = (v: Value): Scalar[] => isGrid(v) ? v.flat() : [v]
const first = (v: Value): Scalar => isGrid(v) ? v[0]?.[0] ?? null : v
function broadcast(a: Value, b: Value, f: (x: Scalar, y: Scalar) => Scalar): Value {
  if (!isGrid(a) && !isGrid(b)) return f(a, b)
  const x = gridOf(a), y = gridOf(b), rows = Math.max(x.length, y.length), cols = Math.max(x[0]?.length ?? 0, y[0]?.length ?? 0)
  const pick = (g: Grid, r: number, c: number): Scalar => { const row = g[g.length === 1 ? 0 : r], v = row?.[row.length === 1 ? 0 : c]; return v === undefined ? ERR.na : v }
  return Array.from({ length: rows }, (_, r) => Array.from({ length: cols }, (_, c) => f(pick(x, r, c), pick(y, r, c))))
}

/** Whether a cell meets a condition such as ">=10", "Paid" or "North*". */
function criterion(rule: Scalar): (v: Scalar) => boolean {
  if (typeof rule !== 'string') return v => v !== null && compareScalars(v, rule) === 0
  const m = /^(<>|<=|>=|=|<|>)?([\s\S]*)$/u.exec(rule)!, op = m[1] ?? '=', raw = m[2]!, number = raw.trim() === '' ? NaN : toNumber(raw)
  if (typeof number === 'number' && !Number.isNaN(number)) return v => { const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() ? toNumber(v) : NaN; return typeof n === 'number' && !Number.isNaN(n) ? binary(op, n, number) === true : op === '<>' }
  if (raw === '') return v => (v === null || v === '') === (op === '=')
  const pattern = new RegExp(`^${raw.replace(/~([*?~])|([*?])|([.+^${}()|[\]\\/])/gu, (_, escaped: string, wild: string, other: string) => escaped ? `\\${escaped}` : wild ? (wild === '*' ? '[\\s\\S]*' : '[\\s\\S]') : `\\${other}`)}$`, 'iu')
  return op === '=' ? v => typeof v === 'string' && pattern.test(v) : op === '<>' ? v => !(typeof v === 'string' && pattern.test(v)) : v => typeof v === 'string' && binary(op, v, raw) === true
}

/** Numbers in arguments as SUM reads them: text and blanks inside ranges are skipped, an error stops the sum. */
function numbers(args: readonly Value[]): number[] | FormulaError {
  const out: number[] = []
  for (const a of args) {
    if (!isGrid(a)) { if (a === null) continue; const n = toNumber(a); if (n instanceof FormulaError) return n; out.push(n); continue }
    for (const row of a) for (const v of row) { if (v instanceof FormulaError) return v; if (typeof v === 'number') out.push(v) }
  }
  return out
}

const roundTo = (x: number, digits: number, mode: 'near' | 'up' | 'down'): number => {
  const k = 10 ** digits, scaled = Number((Math.abs(x) * k).toPrecision(15)), whole = mode === 'near' ? Math.floor(scaled + 0.5) : mode === 'up' ? Math.ceil(scaled) : Math.floor(scaled)
  return Math.sign(x) * whole / k
}
const npv = (rate: number, flows: readonly number[]): number => flows.reduce((sum, v, i) => sum + v / (1 + rate) ** (i + 1), 0)
/** Newton's method, with bisection as the safety net. */
function solve(f: (rate: number) => number, guess: number): number | FormulaError {
  let x = guess
  for (let i = 0; i < 60; i += 1) {
    const y = f(x), slope = (f(x + 1e-6) - y) / 1e-6
    if (Math.abs(y) < 1e-9) return x
    const next = x - y / slope
    if (!Number.isFinite(next) || next <= -1) break
    if (Math.abs(next - x) < 1e-12) return next
    x = next
  }
  let low = -0.9999, high = 10
  if (Math.sign(f(low)) === Math.sign(f(high))) return ERR.num
  for (let i = 0; i < 200; i += 1) { const mid = (low + high) / 2; if (Math.sign(f(mid)) === Math.sign(f(low))) low = mid; else high = mid }
  return (low + high) / 2
}

type Numeric = (...n: number[]) => number | FormulaError
const payment = (r: number, n: number, pv: number, fv = 0, type = 0): number | FormulaError => n === 0 ? ERR.num : r === 0 ? -(pv + fv) / n : -(pv * (1 + r) ** n + fv) * r / (((1 + r) ** n - 1) * (1 + r * type))
/** The interest inside payment number `at` of a loan: the rate on what is still owed before it. */
function interest(r: number, at: number, n: number, pv: number, fv: number, type: number): number | undefined {
  const pmt = payment(r, n, pv, fv, type)
  if (typeof pmt !== 'number' || at < 1 || at > n) return undefined
  if (r === 0 || (type === 1 && at === 1)) return 0
  const paid = Math.floor(at) - 1, owed = -(pv * (1 + r) ** paid + pmt * (1 + r * type) * ((1 + r) ** paid - 1) / r)
  return owed * r / (type === 1 ? 1 + r : 1)
}

const MATHS: Readonly<Record<string, readonly [number, number, Numeric]>> = {
  ABS: [1, 1, Math.abs], INT: [1, 1, Math.floor], SIGN: [1, 1, Math.sign], EXP: [1, 1, Math.exp], PI: [0, 0, () => Math.PI],
  SQRT: [1, 1, x => x < 0 ? ERR.num : Math.sqrt(x!)], LN: [1, 1, x => x <= 0 ? ERR.num : Math.log(x)], LOG10: [1, 1, x => x <= 0 ? ERR.num : Math.log10(x)],
  LOG: [1, 2, (x, b = 10) => x <= 0 || b <= 0 || b === 1 ? ERR.num : Math.log(x) / Math.log(b)], POWER: [2, 2, (x, y) => x ** y],
  MOD: [2, 2, (x, y) => y === 0 ? ERR.div : x - y * Math.floor(x / y)], ROUND: [2, 2, (x, d) => roundTo(x, Math.trunc(d), 'near')],
  ROUNDUP: [2, 2, (x, d) => roundTo(x, Math.trunc(d), 'up')], ROUNDDOWN: [2, 2, (x, d) => roundTo(x, Math.trunc(d), 'down')], TRUNC: [1, 2, (x, d = 0) => roundTo(x, Math.trunc(d), 'down')],
  MROUND: [2, 2, (x, m) => m === 0 ? 0 : Math.round(x / m) * m], CEILING: [1, 2, (x, m = 1) => m === 0 ? 0 : Math.ceil(Number((x / m).toPrecision(15))) * m], FLOOR: [1, 2, (x, m = 1) => m === 0 ? ERR.div : Math.floor(Number((x / m).toPrecision(15))) * m],
  PMT: [3, 5, payment],
  IPMT: [4, 6, (r, at, n, pv, fv = 0, type = 0) => interest(r, at, n, pv, fv, type) ?? ERR.num],
  PPMT: [4, 6, (r, at, n, pv, fv = 0, type = 0) => { const part = interest(r, at, n, pv, fv, type); return part === undefined ? ERR.num : payment(r, n, pv, fv, type) as number - part }],
  FV: [3, 5, (r, n, pmt, pv = 0, type = 0) => r === 0 ? -(pv + pmt * n) : -(pv * (1 + r) ** n + pmt * (1 + r * type) * ((1 + r) ** n - 1) / r)],
  PV: [3, 5, (r, n, pmt, fv = 0, type = 0) => r === 0 ? -(fv + pmt * n) : -(fv + pmt * (1 + r * type) * ((1 + r) ** n - 1) / r) / (1 + r) ** n],
  NPER: [3, 5, (r, pmt, pv, fv = 0, type = 0) => { if (r === 0) return pmt === 0 ? ERR.num : -(pv + fv) / pmt; const p = pmt * (1 + r * type); return Math.log((p - fv * r) / (pv * r + p)) / Math.log(1 + r) }],
  RATE: [3, 6, (n, pmt, pv, fv = 0, type = 0, guess = 0.1) => solve(r => Math.abs(r) < 1e-12 ? pv + pmt * n + fv : pv * (1 + r) ** n + pmt * (1 + r * type) * ((1 + r) ** n - 1) / r + fv, guess)],
  SLN: [3, 3, (cost, salvage, life) => life === 0 ? ERR.div : (cost - salvage) / life],
  DATE: [3, 3, (y, m, d) => serialOf(new Date(Date.UTC(y, m - 1, d)))], YEAR: [1, 1, d => dateOf(d).getUTCFullYear()], MONTH: [1, 1, d => dateOf(d).getUTCMonth() + 1], DAY: [1, 1, d => dateOf(d).getUTCDate()],
  WEEKDAY: [1, 2, (d, type = 1) => { const day = dateOf(d).getUTCDay(); return type === 2 ? (day + 6) % 7 + 1 : type === 3 ? (day + 6) % 7 : day + 1 }],
  EDATE: [2, 2, (d, m) => shiftMonths(d, m, false)], EOMONTH: [2, 2, (d, m) => shiftMonths(d, m, true)], DAYS: [2, 2, (end, start) => Math.floor(end) - Math.floor(start)],
}
const mean = (n: readonly number[]): number => n.reduce((a, b) => a + b, 0) / n.length
const spread = (n: readonly number[], sample: boolean): number => { const m = mean(n); return n.reduce((a, b) => a + (b - m) ** 2, 0) / (n.length - (sample ? 1 : 0)) }
const quantile = (n: readonly number[], q: number): number => { const s = [...n].sort((a, b) => a - b), at = (s.length - 1) * q, low = Math.floor(at); return s[low]! + (s[Math.min(low + 1, s.length - 1)]! - s[low]!) * (at - low) }
const LISTS: Readonly<Record<string, (n: number[]) => number | FormulaError>> = {
  SUM: n => n.reduce((a, b) => a + b, 0), PRODUCT: n => n.length ? n.reduce((a, b) => a * b, 1) : 0, COUNT: n => n.length, AVERAGE: n => n.length ? mean(n) : ERR.div,
  MIN: n => n.length ? n.reduce((a, b) => Math.min(a, b)) : 0, MAX: n => n.length ? n.reduce((a, b) => Math.max(a, b)) : 0, MEDIAN: n => n.length ? quantile(n, 0.5) : ERR.num,
  STDEV: n => n.length > 1 ? Math.sqrt(spread(n, true)) : ERR.div, STDEVP: n => n.length ? Math.sqrt(spread(n, false)) : ERR.div, VAR: n => n.length > 1 ? spread(n, true) : ERR.div, VARP: n => n.length ? spread(n, false) : ERR.div,
  SUMSQ: n => n.reduce((a, b) => a + b * b, 0),
}
const LIST_NAMES: Readonly<Record<string, string>> = { 'STDEV.S': 'STDEV', 'STDEV.P': 'STDEVP', 'VAR.S': 'VAR', 'VAR.P': 'VARP' }

/** Work out every formula in a workbook. Results are keyed by sheet name and then by "row,column", both counted from 0. */
export function calculate(sheets: readonly FormulaSheet[], today: Date): (sheet: string, row: number, column: number) => FormulaResult {
  const books = new Map(sheets.map(s => [s.name.toLowerCase(), s])), done = new Map<string, FormulaResult>(), busy = new Set<string>(), CIRCULAR = 'refers to itself'
  let depth = 0

  const cell = (sheet: FormulaSheet, r: number, c: number): Scalar => {
    if (r >= sheet.rows || c >= sheet.columns) return null
    const raw = sheet.cell(r, c)
    if (typeof raw !== 'string' || !raw.startsWith('=') || raw.length < 2) return raw
    const result = calc(sheet, r, c)
    if (result.unknown !== undefined) throw new UnknownFormulaError(`depends on ${sheet.name}!${columnName(c)}${r + 1}, which ${result.unknown}`)
    return result.error === undefined ? result.value ?? null : new FormulaError(result.error)
  }
  const calc = (sheet: FormulaSheet, r: number, c: number): FormulaResult => {
    const key = `${sheet.name.toLowerCase()}!${r},${c}`, known = done.get(key)
    if (known) return known
    if (busy.has(key)) return { unknown: CIRCULAR }
    if (depth >= MAX_DEPTH) return { unknown: 'is nested too deeply' }
    busy.add(key); depth += 1
    let result: FormulaResult
    try {
      const value = first(evaluate(parseFormula(sheet.cell(r, c) as string), sheet, r, c))
      result = value instanceof FormulaError ? { error: value.code } : { value: value ?? 0 }
    } catch (error) {
      if (!(error instanceof UnknownFormulaError)) throw error
      result = { unknown: error.message }
    } finally { busy.delete(key); depth -= 1 }
    done.set(key, result)
    return result
  }

  const sheetFor = (ref: Reference, own: FormulaSheet): FormulaSheet | undefined => ref.sheet === undefined ? own : books.get(ref.sheet.toLowerCase())
  const readRef = (ref: Reference, own: FormulaSheet): Value => {
    const sheet = sheetFor(ref, own)
    if (!sheet) return ERR.ref
    if (!ref.range) return cell(sheet, ref.r1, ref.c1)
    const r2 = Math.min(ref.r2, Math.max(ref.r1, sheet.rows - 1)), c2 = Math.min(ref.c2, Math.max(ref.c1, sheet.columns - 1))
    return Array.from({ length: r2 - ref.r1 + 1 }, (_, i) => Array.from({ length: c2 - ref.c1 + 1 }, (_, j) => cell(sheet, ref.r1 + i, ref.c1 + j)))
  }

  function evaluate(node: Node, sheet: FormulaSheet, r: number, c: number): Value {
    if (node.k === 'value') return node.value
    if (node.k === 'ref') return readRef(node.ref, sheet)
    if (node.k === 'unary') {
      const a = evaluate(node.a, sheet, r, c)
      return node.op === '+' ? a : broadcast(a, node.op === '-' ? -1 : 0.01, (x, y) => binary('*', x, y))
    }
    if (node.k === 'binary') return broadcast(evaluate(node.a, sheet, r, c), evaluate(node.b, sheet, r, c), (x, y) => binary(node.op, x, y))
    return call(node.name, node.args, sheet, r, c)
  }

  function call(name: string, nodes: readonly (Node | undefined)[], sheet: FormulaSheet, r: number, c: number): Value {
    const value = (i: number): Value => { const n = nodes[i]; return n === undefined ? null : evaluate(n, sheet, r, c) }, one = (i: number): Scalar => first(value(i)), given = (i: number): boolean => nodes[i] !== undefined
    const need = (min: number, max = min): void => { if (nodes.length < min || nodes.length > max) throw new UnknownFormulaError(`gives ${name}() ${nodes.length} values, and it takes ${min === max ? min : `${min} to ${max}`}`) }
    const truth = (v: Scalar): boolean | FormulaError => { if (typeof v === 'boolean') return v; if (typeof v === 'string' && /^(?:true|false)$/iu.test(v)) return v.toLowerCase() === 'true'; const n = toNumber(v); return n instanceof FormulaError ? n : n !== 0 }
    const number = (i: number, fallback = 0): number => { const n = given(i) ? toNumber(one(i)) : fallback; if (n instanceof FormulaError) throw n; return n }
    const text = (i: number): string => { const v = one(i); if (v instanceof FormulaError) throw v; return toText(v) }
    /** Rows of the ranges in which every condition holds, for SUMIFS and its family. */
    const matching = (from: number, to = nodes.length): boolean[] => {
      let keep: boolean[] | undefined
      for (let i = from; i < to; i += 2) { const test = criterion(one(i + 1)), hits = flat(value(i)).map(test); keep = keep ? keep.map((k, j) => k && (hits[j] ?? false)) : hits }
      return keep ?? []
    }
    try {
      const maths = MATHS[name]
      if (maths) {
        need(maths[0], maths[1])
        const args = nodes.map((_, i) => value(i))
        if (args.some(a => isGrid(a) && a.length * (a[0]?.length ?? 0) > 1) && args.length <= 2) return broadcast(args[0] ?? 0, args[1] ?? 0, (x, y) => { const p = toNumber(x), q = toNumber(y); return p instanceof FormulaError ? p : q instanceof FormulaError ? q : args.length === 1 ? maths[2](p) : maths[2](p, q) })
        const out = maths[2](...nodes.map((n, i) => n === undefined ? 0 : number(i)))
        return typeof out === 'number' && !Number.isFinite(out) ? ERR.num : out
      }
      const list = LISTS[LIST_NAMES[name] ?? name]
      if (list) { const n = numbers(nodes.map((_, i) => value(i))); return n instanceof FormulaError ? n : list(n) }
      switch (name) {
        case 'IF': { need(2, 3); const t = truth(one(0)); return t instanceof FormulaError ? t : t ? value(1) : nodes.length > 2 ? value(2) : false }
        case 'IFS': { for (let i = 0; i + 1 < nodes.length; i += 2) { const t = truth(one(i)); if (t instanceof FormulaError) return t; if (t) return value(i + 1) } return ERR.na }
        case 'IFERROR': case 'IFNA': { need(2); const v = value(0), s = first(v); return s instanceof FormulaError && (name === 'IFERROR' || s.code === '#N/A') ? value(1) : v }
        case 'SWITCH': { const v = one(0); let i = 1; for (; i + 1 < nodes.length; i += 2) if (binary('=', v, one(i)) === true) return value(i + 1); return i < nodes.length ? value(i) : ERR.na }
        case 'CHOOSE': { const i = Math.trunc(number(0)); return i >= 1 && i < nodes.length ? value(i) : ERR.value }
        case 'AND': case 'OR': case 'XOR': {
          let hits = 0, seen = 0
          for (let i = 0; i < nodes.length; i += 1) for (const v of flat(value(i))) { if (v === null || (typeof v === 'string' && isGrid(value(i)))) continue; const t = truth(v); if (t instanceof FormulaError) return t; seen += 1; if (t) hits += 1 }
          return name === 'AND' ? hits === seen : name === 'OR' ? hits > 0 : hits % 2 === 1
        }
        case 'NOT': { need(1); const t = truth(one(0)); return t instanceof FormulaError ? t : !t }
        case 'COUNTA': return nodes.flatMap((_, i) => flat(value(i))).filter(v => v !== null).length
        case 'COUNTBLANK': return flat(value(0)).filter(v => v === null || v === '').length
        case 'COUNTIF': case 'COUNTIFS': return matching(0).filter(Boolean).length
        case 'SUMIF': case 'AVERAGEIF': {
          need(2, 3)
          const keep = matching(0, 2), n = flat(value(given(2) ? 2 : 0)).filter((v, i): v is number => keep[i] === true && typeof v === 'number')
          return name === 'SUMIF' ? n.reduce((a, b) => a + b, 0) : n.length ? mean(n) : ERR.div
        }
        case 'SUMIFS': case 'AVERAGEIFS': case 'MINIFS': case 'MAXIFS': {
          const keep = matching(1), n = flat(value(0)).filter((v, i): v is number => keep[i] === true && typeof v === 'number')
          return name === 'SUMIFS' ? n.reduce((a, b) => a + b, 0) : name === 'AVERAGEIFS' ? (n.length ? mean(n) : ERR.div) : n.length ? (name === 'MINIFS' ? Math.min(...n) : Math.max(...n)) : 0
        }
        case 'SUMPRODUCT': {
          const grids = nodes.map((_, i) => flat(value(i)))
          let sum = 0
          for (let i = 0; i < (grids[0]?.length ?? 0); i += 1) { let p = 1; for (const g of grids) { const v = g[i]; if (v instanceof FormulaError) return v; p *= typeof v === 'number' ? v : 0 } sum += p }
          return grids.some(g => g.length !== grids[0]!.length) ? ERR.value : sum
        }
        case 'SUBTOTAL': case 'AGGREGATE': {
          const kind = ['AVERAGE', 'COUNT', 'COUNTA', 'MAX', 'MIN', 'PRODUCT', 'STDEV', 'STDEVP', 'SUM', 'VAR', 'VARP'][number(0) % 100 - 1], from = name === 'SUBTOTAL' ? 1 : 2
          return kind === undefined ? ERR.value : call(kind, nodes.slice(from), sheet, r, c)
        }
        case 'LARGE': case 'SMALL': { const n = numbers([value(0)]); if (n instanceof FormulaError) return n; const s = n.sort((a, b) => name === 'LARGE' ? b - a : a - b); return s[Math.trunc(number(1)) - 1] ?? ERR.num }
        case 'PERCENTILE': case 'PERCENTILE.INC': case 'QUARTILE': case 'QUARTILE.INC': { const n = numbers([value(0)]), q = number(1) / (name.startsWith('Q') ? 4 : 1); return n instanceof FormulaError ? n : n.length && q >= 0 && q <= 1 ? quantile(n, q) : ERR.num }
        case 'RANK': case 'RANK.EQ': { const n = numbers([value(1)]), x = number(0), up = number(2) !== 0; return n instanceof FormulaError ? n : n.includes(x) ? 1 + n.filter(v => up ? v < x : v > x).length : ERR.na }
        case 'NPV': { const n = numbers(nodes.slice(1).map((_, i) => value(i + 1))); return n instanceof FormulaError ? n : npv(number(0), n) }
        case 'IRR': { const n = numbers([value(0)]); return n instanceof FormulaError ? n : n.some(v => v > 0) && n.some(v => v < 0) ? solve(rate => npv(rate, n) * (1 + rate), number(1, 0.1)) : ERR.num }
        case 'XNPV': case 'XIRR': {
          const at = name === 'XNPV' ? 1 : 0, flows = numbers([value(at)]), days = numbers([value(at + 1)])
          if (flows instanceof FormulaError) return flows
          if (days instanceof FormulaError) return days
          if (flows.length !== days.length || !flows.length) return ERR.num
          const worth = (rate: number): number => flows.reduce((sum, v, i) => sum + v / (1 + rate) ** ((days[i]! - days[0]!) / 365), 0)
          return name === 'XNPV' ? worth(number(0)) : solve(worth, number(2, 0.1))
        }
        case 'VLOOKUP': case 'HLOOKUP': {
          need(3, 4)
          const key = one(0), table = gridOf(value(1)), across = name === 'HLOOKUP', near = given(3) ? truth(one(3)) === true : true, at = Math.trunc(number(2)) - 1
          const keys = across ? table[0] ?? [] : table.map(row => row[0] ?? null), i = position(key, keys, near ? 1 : 0)
          if (i < 0) return ERR.na
          return (across ? table[at]?.[i] : table[i]?.[at]) ?? (at < 0 || at >= (across ? table.length : table[0]?.length ?? 0) ? ERR.ref : null)
        }
        case 'XLOOKUP': { need(3, 6); const i = position(one(0), flat(value(1)), 0), out = gridOf(value(2)); if (i < 0) return given(3) ? value(3) : ERR.na; return out.length === 1 ? out[0]![i] ?? null : [out[i] ?? [null]] }
        case 'MATCH': { need(2, 3); const i = position(one(0), flat(value(1)), given(2) ? number(2) : 1); return i < 0 ? ERR.na : i + 1 }
        case 'INDEX': {
          need(2, 3)
          const g = gridOf(value(0)); let row = Math.trunc(number(1)), col = Math.trunc(number(2, 0))
          if (g.length === 1 && !given(2)) { col = row; row = 1 }
          if (row > g.length || col > (g[0]?.length ?? 0) || row < 0 || col < 0) return ERR.ref
          if (row === 0) return g.map(x => [x[Math.max(col, 1) - 1] ?? null])
          return col === 0 && g[0]!.length > 1 ? [g[row - 1]!] : g[row - 1]![Math.max(col, 1) - 1] ?? null
        }
        case 'ROW': case 'COLUMN': case 'ROWS': case 'COLUMNS': {
          const n = nodes[0]
          if (n !== undefined && n.k !== 'ref') throw new UnknownFormulaError(`uses ${name}() in a way that is not read here`)
          if (name === 'ROW') return (n?.ref.r1 ?? r) + 1
          if (name === 'COLUMN') return (n?.ref.c1 ?? c) + 1
          return n === undefined ? ERR.value : name === 'ROWS' ? n.ref.r2 - n.ref.r1 + 1 : n.ref.c2 - n.ref.c1 + 1
        }
        case 'CONCAT': case 'CONCATENATE': { const all = nodes.flatMap((_, i) => flat(value(i))); return all.find((v): v is FormulaError => v instanceof FormulaError) ?? all.map(toText).join('') }
        case 'TEXTJOIN': { const skip = truth(one(1)) === true; return nodes.slice(2).flatMap((_, i) => flat(value(i + 2))).map(toText).filter(t => t || !skip).join(text(0)) }
        case 'LEFT': return text(0).slice(0, number(1, 1))
        case 'RIGHT': { const n = number(1, 1); return n <= 0 ? '' : text(0).slice(-n) }
        case 'MID': return text(0).slice(Math.max(0, number(1) - 1), Math.max(0, number(1) - 1) + number(2))
        case 'LEN': return text(0).length
        case 'UPPER': return text(0).toUpperCase()
        case 'LOWER': return text(0).toLowerCase()
        case 'PROPER': return text(0).toLowerCase().replace(/(^|[^\p{L}])(\p{L})/gu, (_, a: string, b: string) => a + b.toUpperCase())
        case 'TRIM': return text(0).trim().replace(/ +/gu, ' ')
        case 'SUBSTITUTE': return given(3) ? text(0).split(text(1)).reduce((s, part, i) => i === 0 ? part : s + (i === number(3) ? text(2) : text(1)) + part, '') : text(1) ? text(0).replaceAll(text(1), text(2)) : text(0)
        case 'FIND': case 'SEARCH': { const lower = name === 'SEARCH', hay = lower ? text(1).toLowerCase() : text(1), i = hay.indexOf(lower ? text(0).toLowerCase() : text(0), number(2, 1) - 1); return i < 0 ? ERR.value : i + 1 }
        case 'REPT': return text(0).repeat(Math.max(0, Math.min(1000, number(1))))
        case 'VALUE': return toNumber(text(0))
        case 'TEXT': { const out = formatSimply(number(0), text(1)); if (out === undefined) throw new UnknownFormulaError(`uses the format "${text(1)}", which is not read here`); return out }
        case 'DATEVALUE': return dateSerial(text(0)) ?? ERR.value
        case 'TODAY': return serialOf(new Date(Date.UTC(today.getFullYear(), today.getMonth(), today.getDate())))
        case 'NETWORKDAYS': case 'WORKDAY': {
          const holidays = new Set(given(2) ? flat(value(2)).map(toNumber).filter((n): n is number => typeof n === 'number') : []), works = (d: number): boolean => { const day = dateOf(d).getUTCDay(); return day !== 0 && day !== 6 && !holidays.has(d) }
          let day = Math.floor(number(0)); const other = Math.trunc(number(1))
          if (Math.abs(name === 'WORKDAY' ? other : other - day) > 40_000) return ERR.num
          if (name === 'WORKDAY') { for (let left = Math.abs(other), step = Math.sign(other); left > 0;) { day += step; if (works(day)) left -= 1 } return day }
          let count = 0
          for (let d = Math.min(day, other); d <= Math.max(day, other); d += 1) if (works(d)) count += 1
          return other < day ? -count : count
        }
        case 'YEARFRAC': { const a = number(0), b = number(1), basis = number(2, 0); if (basis !== 0) return Math.abs(b - a) / (basis === 2 ? 360 : 365); const x = dateOf(Math.min(a, b)), y = dateOf(Math.max(a, b)), d1 = Math.min(30, x.getUTCDate()), d2 = d1 === 30 ? Math.min(30, y.getUTCDate()) : y.getUTCDate(); return ((y.getUTCFullYear() - x.getUTCFullYear()) * 360 + (y.getUTCMonth() - x.getUTCMonth()) * 30 + d2 - d1) / 360 }
        case 'ISBLANK': return one(0) === null
        case 'ISNUMBER': return typeof one(0) === 'number'
        case 'ISTEXT': return typeof one(0) === 'string'
        case 'ISERROR': return one(0) instanceof FormulaError
        case 'ISNA': { const v = one(0); return v instanceof FormulaError && v.code === '#N/A' }
        case 'NA': return ERR.na
        default: throw new UnknownFormulaError(`uses ${name}(), which is not worked out here`)
      }
    } catch (error) { if (error instanceof FormulaError) return error; throw error }
  }

  /** Where a key sits in a list: 0 is an exact match (with * and ?), 1 the last value not above it, -1 the last not below. */
  function position(key: Scalar, list: readonly Scalar[], mode: number): number {
    if (key instanceof FormulaError) throw key
    if (mode === 0) return typeof key === 'string' && /[*?]/u.test(key) ? list.findIndex(criterion(key)) : list.findIndex(v => v !== null && !(v instanceof FormulaError) && compareScalars(v, key) === 0)
    let at = -1
    for (let i = 0; i < list.length; i += 1) {
      const v = list[i]
      if (v === null || v === undefined || v instanceof FormulaError || typeof v !== typeof key) continue
      const order = compareScalars(v, key)
      if (mode > 0 ? order <= 0 : order >= 0) at = i
      else break
    }
    return at
  }

  return (name, row, column) => { const sheet = books.get(name.toLowerCase()); return sheet ? calc(sheet, row, column) : { error: '#REF!' } }
}

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'], WEEKDAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
/** The common formats of TEXT(): amounts, percentages and dates. */
function formatSimply(value: number, code: string): string | undefined {
  const amount = /^([^0#,.%]*)([#,]*0?)(?:\.(0+))?(%?)([^0#,.%]*)$/u.exec(code)
  if (amount && /[0#]/u.test(code)) {
    const digits = amount[3]?.length ?? 0, x = roundTo(amount[4] ? value * 100 : value, digits, 'near'), text = Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: amount[2]!.includes(',') })
    return `${x < 0 ? '-' : ''}${amount[1]!.replaceAll('"', '')}${text}${amount[4]}${amount[5]!.replaceAll('"', '')}`
  }
  if (!/^[dmy\s,./-]+$/iu.test(code)) return undefined
  const d = dateOf(value), day = d.getUTCDate(), month = d.getUTCMonth()
  return code.replace(/d+|m+|y+/giu, part => {
    const n = part.length
    if (/^d/iu.test(part)) return n === 1 ? `${day}` : n === 2 ? `${day}`.padStart(2, '0') : WEEKDAYS[d.getUTCDay()]!.slice(0, n === 3 ? 3 : undefined)
    if (/^m/iu.test(part)) return n === 1 ? `${month + 1}` : n === 2 ? `${month + 1}`.padStart(2, '0') : MONTHS[month]!.slice(0, n === 3 ? 3 : undefined)
    return n <= 2 ? `${d.getUTCFullYear() % 100}`.padStart(2, '0') : `${d.getUTCFullYear()}`
  })
}
