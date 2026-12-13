// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const BUILT_IN: Readonly<Record<number, string>> = {
  1: '0', 2: '0.00', 3: '#,##0', 4: '#,##0.00', 9: '0%', 10: '0.00%',
  14: 'yyyy-mm-dd', 15: 'd-mmm-yy', 16: 'd-mmm', 17: 'mmm-yy',
  18: 'h:mm AM/PM', 19: 'h:mm:ss AM/PM', 20: 'h:mm', 21: 'h:mm:ss', 22: 'yyyy-mm-dd h:mm',
  37: '#,##0 ;(#,##0)', 38: '#,##0 ;(#,##0)', 39: '#,##0.00;(#,##0.00)', 40: '#,##0.00;(#,##0.00)',
  45: 'mm:ss', 46: '[h]:mm:ss', 47: 'mm:ss.0',
}
const BUILT_IN_DATES = new Set([27, 28, 29, 30, 31, 34, 35, 36, 50, 51, 52, 53, 54, 57, 58])
const BUILT_IN_TIMES = new Set([32, 33, 55, 56])
const two = (v: number): string => String(v).padStart(2, '0')
const bare = (c: string): string => c.replace(/"[^"]*"/g, '').replace(/\\./g, '').replace(/[_*]./g, '').replace(/\[(?![hms]+\])[^\]]*\]/gi, '')
const literal = (p: string): string => p.replace(/\[\$([^\]-]*)(?:-[^\]]*)?\]/g, '$1').replace(/\[[^\]]*\]/g, '').replace(/"([^"]*)"/g, '$1').replace(/\\(.)/g, '$1').replace(/[_*]./g, '')

export const formatCodeOf = (id: number, custom: ReadonlyMap<number, string>): string | undefined =>
  BUILT_IN_DATES.has(id) ? 'yyyy-mm-dd' : BUILT_IN_TIMES.has(id) ? 'h:mm:ss' : (custom.get(id) ?? BUILT_IN[id])

function sections(code: string): string[] {
  const out: string[] = []
  let cur = '', quoted = false
  for (let i = 0; i < code.length; i += 1) {
    const ch = code[i]!
    if (ch === '"') quoted = !quoted
    if (ch === '\\' && !quoted) { cur += ch + (code[i + 1] ?? ''); i += 1 }
    else if (ch === ';' && !quoted) { out.push(cur); cur = '' }
    else cur += ch
  }
  return [...out, cur]
}

type Clock = { readonly date: boolean; readonly time: boolean; readonly seconds: boolean; readonly elapsed: boolean }

export function clockOf(code: string): Clock | undefined {
  const plain = bare(sections(code)[0] ?? '')
  if (!plain || /^\s*general\s*$/i.test(plain)) return undefined
  const elapsed = /\[[hms]+\]/i.test(plain), letters = plain.replace(/\[[hms]+\]/gi, 'h').replace(/am\/pm|a\/p/gi, '')
  const date = /[yd]/i.test(letters) || /mmm/i.test(letters), time = /[hs]/i.test(letters) || elapsed
  return date || time ? { date, time, seconds: /s/i.test(letters), elapsed } : undefined
}

function formatClock(serial: number, clock: Clock, date1904: boolean): string {
  const total = Math.round(serial * 86_400)
  if (clock.elapsed) return `${Math.floor(total / 3600)}:${two(Math.floor(total / 60) % 60)}${clock.seconds ? ':' + two(total % 60) : ''}`
  const days = Math.floor(total / 86_400), base = date1904 ? Date.UTC(1904, 0, 1) : Date.UTC(1899, 11, 31)
  const at = new Date(base + (date1904 || days < 60 ? days : days - 1) * 86_400_000 + (total - days * 86_400) * 1000)
  const day = `${at.getUTCFullYear()}-${two(at.getUTCMonth() + 1)}-${two(at.getUTCDate())}`
  const time = `${two(at.getUTCHours())}:${two(at.getUTCMinutes())}${clock.seconds ? ':' + two(at.getUTCSeconds()) : ''}`
  return clock.date && clock.time ? `${day} ${time}` : clock.date ? day : time
}

export const generalNumber = (value: number): string =>
  !Number.isFinite(value) || (Number.isInteger(value) && Math.abs(value) < 1e15) ? String(value) : String(Number(value.toPrecision(15)))

function formatFixed(value: number, section: string): string | undefined {
  const plain = bare(section)
  if (/[eE][+-]|\?|\//.test(plain) || plain.includes('@')) return undefined
  let first = -1, last = -1
  for (let i = 0; i < section.length; i += 1) {
    const ch = section[i]!
    if (ch === '"' || ch === '[') { const close = section.indexOf(ch === '"' ? '"' : ']', i + 1); i = close < 0 ? section.length : close }
    else if (ch === '\\' || ch === '_' || ch === '*') i += 1
    else if (ch === '0' || ch === '#' || ch === '?') { if (first < 0) first = i; last = i }
    else if (first >= 0 && (ch === ',' || ch === '.') && last === i - 1) last = i
  }
  if (first < 0) return literal(section).trim() || undefined
  const digits = section.slice(first, last + 1)
  const decimals = /\.([0#?]*)/.exec(digits)?.[1]?.length ?? 0
  const scale = /,+$/.exec(digits.replace(/\.[0#?]*$/, ''))?.[0].length ?? 0
  let text = (Math.abs(value) * (plain.includes('%') ? 100 : 1) / 1000 ** scale).toFixed(Math.min(decimals, 20))
  if (/[0#?],[0#?]/.test(digits)) {
    const [whole = '', frac] = text.split('.')
    text = whole.replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (frac === undefined ? '' : '.' + frac)
  }
  return (literal(section.slice(0, first)) + text + literal(section.slice(last + 1))).trim()
}

export function formatCellNumber(value: number, code: string | undefined, date1904: boolean): string {
  if (code === undefined || !Number.isFinite(value)) return generalNumber(value)
  const clock = clockOf(code)
  if (clock) return value >= 0 && value < 2_958_466 ? formatClock(value, clock, date1904) : generalNumber(value)
  const parts = sections(code), negative = value < 0 && parts.length > 1 && parts[1]!.trim() !== ''
  const section = value === 0 && parts.length > 2 && parts[2]!.trim() !== '' ? parts[2]! : negative ? parts[1]! : parts[0]!
  if (/^\s*general\s*$/i.test(bare(section))) return generalNumber(value)
  const fixed = formatFixed(value, section)
  if (fixed === undefined) return generalNumber(value)
  return value < 0 && !negative && Number(fixed.replace(/[^\d.]/g, '')) !== 0 ? '-' + fixed : fixed
}
