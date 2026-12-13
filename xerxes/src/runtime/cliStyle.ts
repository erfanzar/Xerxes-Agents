// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ColorDepth = 'none' | 'ansi16' | 'ansi256' | 'truecolor'
export interface StyleEnvironment { readonly env?: Readonly<Record<string, string | undefined>>; readonly isTTY?: boolean }

const PALETTE = Object.freeze({
  primary: [0x4f, 0x86, 0xff], accent: [0x2f, 0xd4, 0xc4], warn: [0xf0, 0xb4, 0x29],
  error: [0xe0, 0x55, 0x6b], ok: [0x3f, 0xb9, 0x50], muted: [0x7b, 0x97, 0xb5], heading: [0xa9, 0xc7, 0xff],
}) satisfies Readonly<Record<string, readonly [number, number, number]>>
export type PaletteRole = keyof typeof PALETTE

const ANSI16: Readonly<Record<PaletteRole, number>> = Object.freeze({
  primary: 94, accent: 96, warn: 93, error: 91, ok: 92, muted: 90, heading: 96,
})
const TRUE_VALUES = new Set(['1', 'true', 'yes', 'on'])

export function detectColorDepth(source: StyleEnvironment = {}): ColorDepth {
  const env = source.env ?? process.env
  const isTTY = source.isTTY ?? Boolean(process.stdout.isTTY)
  if ('NO_COLOR' in env) return 'none'
  const forced = env.FORCE_COLOR?.trim()
  if (forced !== undefined && forced !== '') {
    return forced === '0' || forced === 'false' ? 'none' : forced === '3' ? 'truecolor' : forced === '2' ? 'ansi256' : 'ansi16'
  }
  const term = env.TERM?.trim().toLowerCase() ?? ''
  if (term === 'dumb' || !isTTY) return 'none'
  const colorTerm = env.COLORTERM?.trim().toLowerCase() ?? ''
  if (colorTerm === 'truecolor' || colorTerm === '24bit') return 'truecolor'
  if (term.includes('256')) return 'ansi256'
  return term === '' ? 'none' : 'ansi16'
}

const to256 = ([r, g, b]: readonly [number, number, number]): number =>
  16 + 36 * Math.round((r / 255) * 5) + 6 * Math.round((g / 255) * 5) + Math.round((b / 255) * 5)

export interface CliStyle {
  readonly depth: ColorDepth; readonly enabled: boolean
  bold(text: string): string; color(role: PaletteRole, text: string): string; dim(text: string): string
}

export function createCliStyle(depth: ColorDepth = detectColorDepth()): CliStyle {
  if (depth === 'none') {
    const id = (text: string) => text
    return { depth, enabled: false, bold: id, dim: id, color: (_r, text) => text }
  }
  const wrap = (open: string, close: string, text: string) => (text.length === 0 ? text : `\u001B[${open}m${text}\u001B[${close}m`)
  return {
    depth, enabled: true,
    bold: text => wrap('1', '22', text),
    dim: text => wrap('2', '22', text),
    color: (role, text) => {
      if (depth === 'ansi16') return wrap(String(ANSI16[role]), '39', text)
      if (depth === 'ansi256') return wrap(`38;5;${to256(PALETTE[role])}`, '39', text)
      const [r, g, b] = PALETTE[role]
      return wrap(`38;2;${r};${g};${b}`, '39', text)
    },
  }
}

export type StatusKind = 'fail' | 'info' | 'ok' | 'pending' | 'warn'
const STATUS: Readonly<Record<StatusKind, { readonly ascii: string; readonly glyph: string; readonly role: PaletteRole }>> = Object.freeze({
  ok: { glyph: '✓', ascii: 'ok', role: 'ok' },
  warn: { glyph: '!', ascii: '!', role: 'warn' },
  fail: { glyph: '✗', ascii: 'x', role: 'error' },
  info: { glyph: '•', ascii: '-', role: 'primary' },
  pending: { glyph: '…', ascii: '...', role: 'muted' },
})

export function supportsUnicode(source: StyleEnvironment = {}): boolean {
  const env = source.env ?? process.env
  if (TRUE_VALUES.has(env.XERXES_CLI_ASCII?.trim().toLowerCase() ?? '')) return false
  const locale = `${env.LC_ALL ?? ''}${env.LC_CTYPE ?? ''}${env.LANG ?? ''}`.toLowerCase()
  return locale.includes('utf-8') || locale.includes('utf8') || Boolean(env.WT_SESSION || env.TERM_PROGRAM)
}

export interface CliWriterOptions { readonly style?: CliStyle; readonly unicode?: boolean; readonly write?: (line: string) => void }

export class CliWriter {
  readonly style: CliStyle
  readonly unicode: boolean
  private readonly sink: (line: string) => void

  constructor(options: CliWriterOptions = {}) {
    this.style = options.style ?? createCliStyle()
    this.unicode = options.unicode ?? supportsUnicode()
    this.sink = options.write ?? (line => console.log(line))
  }

  line(text = ''): string { this.sink(text); return text }

  heading(text: string, width = 0): string {
    const label = this.style.bold(this.style.color('heading', text))
    const ruleWidth = Math.max(0, (width || terminalWidth()) - text.length - 1)
    const rule = ruleWidth > 0 ? ` ${this.style.dim((this.unicode ? '─' : '-').repeat(ruleWidth))}` : ''
    return this.line(`${label}${rule}`)
  }

  status(kind: StatusKind, label: string, message: string, hint = ''): string {
    const spec = STATUS[kind]
    const glyph = this.style.color(spec.role, this.unicode ? spec.glyph : spec.ascii)
    const name = label ? `${this.style.color(spec.role === 'ok' ? 'muted' : spec.role, label)}: ` : ''
    const rendered = this.line(`${glyph} ${name}${message}`)
    if (hint) {
      const arrow = this.unicode ? '→' : '->'
      for (const h of hint.split('\n')) this.line(`    ${this.style.dim(`${arrow} ${h}`)}`)
    }
    return rendered
  }

  field(label: string, value: string, labelWidth = 0): string {
    return this.line(`  ${this.style.color('muted', labelWidth > 0 ? label.padEnd(labelWidth) : label)}  ${value}`)
  }

  step(text: string, ordinal?: number): string {
    const marker = this.style.color('muted', ordinal === undefined ? (this.unicode ? '·' : '-') : `${ordinal}.`)
    return this.line(`  ${marker} ${text}`)
  }

  hint(text: string): string { return this.line(this.style.dim(text)) }
  command(text: string): string { return this.style.color('accent', text) }
  value(text: string): string { return this.style.color('primary', text) }
}

export const terminalWidth = (columns: number | undefined = process.stdout.columns): number =>
  Math.max(40, Math.min(100, Number.isFinite(columns) && (columns ?? 0) > 0 ? (columns as number) : 80))
