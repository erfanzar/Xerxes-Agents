// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  compressFailureSalientText, fitSurrogateSafeText, hasSalientFailureLines,
  isCommandOrDiagnosticTool, safeSlicePrefix, safeSliceSuffix,
} from './failureSalientPreview.js'
import { isRecord, sortValue, stableLocaleJson } from './shared.js'

export const DEFAULT_HEADROOM_PREVIEW_CHARS = 4_000
const IMPORTANT_RE = /\b(error|failed?|failure|fatal|exception|traceback|warning|warn|panic|timeout|denied|segmentation|assert)\b/i
const SUMMARY_RE = /(=+ .* =+|short test summary|tests? passed|tests? failed|passed in|failed in|npm err|cargo test|all checks passed)/i
const SOURCE_TOOLS = new Set(['readfile', 'read_file', 'fileedittool', 'writefile', 'appendfile', 'fileoutlinetool', 'analyze_code_structure', 'apply_diff'])
const SOURCE_DECL_RE = /\b(?:throw\s+new|instanceof|extends|catch\s*\(|import\s+.*?\bfrom|export\s+(?:class|interface|type|function|const))\b/
const splitLines = (v: string): string[] => v.split(/\r?\n/)
const fmtInt = (v: number): string => v.toLocaleString('en-US')

export interface HeadroomResultOptions { readonly compressed: string; readonly contentType: string; readonly notes?: readonly string[]; readonly original: string }
export interface CompressToolResultOptions { readonly maxChars?: number }

export class HeadroomResult {
  readonly compressed: string; readonly compressedChars: number; readonly compressedLines: number
  readonly contentType: string; readonly notes: readonly string[]; readonly originalChars: number; readonly originalLines: number

  constructor(options: HeadroomResultOptions) {
    const preview = options.compressed.trimEnd()
    this.contentType = options.contentType
    this.originalChars = options.original.length
    this.compressedChars = preview.length
    this.originalLines = options.original ? splitLines(options.original).length : 0
    this.compressedLines = preview ? splitLines(preview).length : 0
    this.compressed = preview
    this.notes = Object.freeze([...(options.notes ?? [])])
    Object.freeze(this)
  }

  get keptRatio(): number { return this.originalChars <= 0 ? 1 : Math.min(1, this.compressedChars / this.originalChars) }
  metadataLine(): string { return `${this.contentType} preview: ${fmtInt(this.originalChars)} -> ${fmtInt(this.compressedChars)} chars (${(this.keptRatio * 100).toFixed(1)}% kept)` }
}

export function compressToolResult(toolName: string, content: unknown, options: CompressToolResultOptions = {}): HeadroomResult {
  const maxChars = normalizedMaxChars(options.maxChars)
  const text = typeof content === 'string' ? content : (() => { try { return JSON.stringify(sortValue(content), null, 2) ?? String(content) } catch { return String(content) } })()
  const make = (contentType: string, compressed: string, notes: readonly string[] = []) => new HeadroomResult({ contentType, original: text, compressed, notes })
  if (!text) return make('empty', '', ['empty tool result'])
  if (looksBinary(text)) return make('binary', safeSlicePrefix('[Binary-like tool result omitted. Read the stored project-memory artifact for bytes.]', maxChars), ['binary-like content'])
  const stripped = text.trimStart()
  if (stripped.startsWith('{') || stripped.startsWith('[')) {
    const json = compressJson(text, maxChars, toolName)
    if (json !== undefined) return make('json', json)
  }
  if (text.startsWith('diff --git ') || text.includes('\ndiff --git ') || /^@@ -\d+/m.test(text)) return make('diff', compressDiff(text, maxChars))
  if (looksLikeSearch(text, toolName)) return make('search', compressSearch(text, maxChars))
  if (looksLikeLog(text, toolName, maxChars)) return make('log', compressLog(text, maxChars, toolName))
  return make('text', compressText(text, maxChars))
}

function looksBinary(text: string): boolean {
  if (text.includes('\u0000')) return true
  const n = Math.min(text.length, 4_096)
  if (!n) return false
  let ctrl = 0
  for (let i = 0; i < n; i += 1) { const c = text.charCodeAt(i); if (c < 32 && c !== 10 && c !== 13 && c !== 9) ctrl += 1 }
  return ctrl / n > 0.05
}

const fitText = (text: string, maxChars: number): string =>
  fitSurrogateSafeText(text, maxChars, o => `\n\n[... ${fmtInt(o)} chars omitted by Xerxes headroom ...]\n\n`)

function compressJson(text: string, maxChars: number, toolName: string): string | undefined {
  let value: unknown
  try { value = JSON.parse(text) } catch { return undefined }
  const minified = stableLocaleJson(value)
  if (minified.length <= maxChars) return minified
  if (isRecord(value) && (typeof value.stdout === 'string' || typeof value.stderr === 'string')
    && (isCommandOrDiagnosticTool(toolName) || typeof value.exitCode === 'number' || Array.isArray(value.command))) {
    const stdout = typeof value.stdout === 'string' ? value.stdout : ''
    const stderr = typeof value.stderr === 'string' ? value.stderr : ''
    if (stdout.length + stderr.length >= 240) {
      const shell: Record<string, unknown> = {}
      for (const [k, v] of Object.entries(value)) shell[k] = k === 'stdout' || k === 'stderr' ? '' : shrinkJson(v, 1)
      const rawBudget = Math.max(120, Math.floor((maxChars - JSON.stringify(shell, null, 2).length - 48) / 1.15))
      const both = Boolean(stdout && stderr)
      const errCap = both ? Math.max(80, Math.min(stderr.length, Math.floor(rawBudget * 0.55))) : stderr ? rawBudget : 0
      const outCap = both ? Math.max(80, rawBudget - errCap) : stdout ? rawBudget : 0
      const stream = (s: string, cap: number) => compressFailureSalientText(s, { maxChars: cap, headLines: 8, tailLines: 12, omissionLabel: 'log lines omitted', annotateHeadAndTailRanges: true })
      if (stdout) shell.stdout = stream(stdout, outCap)
      if (stderr) shell.stderr = stream(stderr, errCap)
      return fitText(JSON.stringify(shell, null, 2), maxChars)
    }
  }
  return fitText(JSON.stringify(shrinkJson(value), null, 2), maxChars)
}

function shrinkJson(value: unknown, depth = 0): unknown {
  if (depth >= 4) return atomPreview(value)
  if (Array.isArray(value)) {
    const imp = value.filter(v => IMPORTANT_RE.test(stableLocaleJson(v)))
    const sample = dedupeBy([...imp.slice(0, 5), ...value.slice(0, 3), ...value.slice(-2)], stableLocaleJson)
    return { type: 'array', items: value.length, sample: sample.map(v => shrinkJson(v, depth + 1)), omitted: Math.max(0, value.length - sample.length) }
  }
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
    let sel = entries; let omitted = 0
    if (entries.length > 24) {
      sel = dedupeBy([...entries.filter(([k]) => IMPORTANT_RE.test(k)).slice(0, 8), ...entries.slice(0, 10), ...entries.slice(-5)], ([k]) => k)
      omitted = entries.length - sel.length
    }
    const out: Record<string, unknown> = {}
    for (const [k, v] of sel) out[k] = shrinkJson(v, depth + 1)
    if (omitted > 0) out['...'] = `${omitted} keys omitted`
    return out
  }
  return atomPreview(value)
}

function atomPreview(v: unknown): unknown {
  if (typeof v !== 'string' || v.length <= 240) return v
  const h = safeSlicePrefix(v, 160); const t = safeSliceSuffix(v, 60)
  return `${h} ... [${Math.max(1, v.length - h.length - t.length)} chars omitted] ... ${t}`
}

function dedupeBy<T>(items: readonly T[], keyOf: (item: T) => string): T[] {
  const seen = new Set<string>(); const out: T[] = []
  for (const i of items) { const k = keyOf(i); if (!seen.has(k)) { seen.add(k); out.push(i) } }
  return out
}

function compressDiff(text: string, maxChars: number): string {
  const starts = [...text.matchAll(/^diff --git /gm)].map(m => m.index ?? 0)
  const files = starts.length ? starts.map((s, i) => text.slice(s, starts[i + 1] ?? text.length).trimEnd()) : (text.includes('@@ -') ? [text] : [])
  if (!files.length) return compressText(text, maxChars)
  const sel = files.slice(0, 12)
  const out = [`[Xerxes headroom diff preview: ${files.length} files, showing ${sel.length}]`]
  sel.forEach((f, i) => out.push('', `# File ${i + 1}`, compressDiffFile(f).trimEnd()))
  if (files.length > sel.length) out.push(`\n[... ${files.length - sel.length} diff files omitted ...]`)
  return fitText(out.join('\n'), maxChars)
}

function compressDiffFile(file: string): string {
  const lines = splitLines(file)
  const idx = lines.flatMap((l, i) => (l.startsWith('@@ ') ? [i] : []))
  if (!idx.length) return lines.slice(0, 40).join('\n')
  const header = lines.slice(0, idx[0] ?? 0)
  const hunks = idx.map((s, i) => lines.slice(s, idx[i + 1] ?? lines.length))
  const sel = hunks.length > 6 ? [...hunks.slice(0, 4), ...hunks.slice(-2)] : hunks
  const out = [...header.slice(0, 12)]
  if (header.length > 12) out.push(`[... ${header.length - 12} header lines omitted ...]`)
  for (const h of sel) out.push(...trimDiffHunk(h))
  if (hunks.length > sel.length) out.push(`[... ${hunks.length - sel.length} hunks omitted ...]`)
  return out.join('\n')
}

function trimDiffHunk(hunk: readonly string[], ctx = 2): string[] {
  if (!hunk.length) return []
  const keep = new Set<number>([0])
  for (let i = 1; i < hunk.length; i += 1) {
    const l = hunk[i]!
    if ((l.startsWith('+') && !l.startsWith('+++')) || (l.startsWith('-') && !l.startsWith('---'))) {
      for (let c = Math.max(1, i - ctx); c < Math.min(hunk.length, i + ctx + 1); c += 1) keep.add(c)
    }
  }
  const out: string[] = []; let prev = -1
  for (const i of [...keep].sort((a, b) => a - b)) {
    if (prev !== -1 && i > prev + 1) out.push(`[... ${i - prev - 1} context lines omitted ...]`)
    out.push(hunk[i] ?? ''); prev = i
  }
  return out
}

interface SearchLine { readonly content: string; readonly line: number; readonly path: string }
function parseSearchLine(line: string): SearchLine | undefined {
  const re = /[:\-](\d+)[:\-]/g; let m: RegExpExecArray | null
  while ((m = re.exec(line)) !== null) {
    const path = line.slice(0, m.index); const n = Number(m[1])
    if (path && Number.isSafeInteger(n)) return { path, line: n, content: line.slice(m.index + m[0].length) }
  }
  return undefined
}

function looksLikeSearch(text: string, toolName: string): boolean {
  const lines = splitLines(text).slice(0, 80).filter(l => Boolean(l.trim()))
  if (lines.length < 6) return false
  if (toolName.trim().toLowerCase() !== 'greptool' && hasSalientFailureLines(lines)) return false
  return lines.filter(l => parseSearchLine(l) !== undefined).length >= Math.max(4, Math.floor(lines.length / 3))
}

function compressSearch(text: string, maxChars: number): string {
  const groups = new Map<string, SearchLine[]>(); let unparsed = 0; let total = 0
  for (const line of splitLines(text)) {
    const p = parseSearchLine(line)
    if (!p) { unparsed += 1; continue }
    const arr = groups.get(p.path); if (arr) arr.push(p); else groups.set(p.path, [p]); total += 1
  }
  const out = [`[Xerxes headroom search preview: ${total} matches across ${groups.size} files]`]
  const entries = [...groups.entries()]
  for (const [path, matches] of entries.slice(0, 20)) {
    const sel = selectEdges(matches, 6)
    out.push('', path, ...sel.map(m => `  ${m.line}: ${m.content}`))
    if (matches.length > sel.length) out.push(`  [... ${matches.length - sel.length} more matches in this file ...]`)
  }
  if (entries.length > 20) out.push(`\n[... ${entries.length - 20} files omitted ...]`)
  if (unparsed) out.push(`\n[... ${unparsed} non-search lines omitted ...]`)
  return fitText(out.join('\n'), maxChars)
}

function looksLikeLog(text: string, toolName: string, maxChars: number): boolean {
  if (isCommandOrDiagnosticTool(toolName)) return true
  if (SOURCE_TOOLS.has(toolName.trim().toLowerCase())) return false
  const lines = splitLines(text)
  if ((lines.length >= 20 || text.length > maxChars) && hasSalientFailureLines(lines, { strictSourceCodeGuard: true })) return true
  return lines.length >= 40 && (lines.some(l => SUMMARY_RE.test(l)) || lines.slice(0, 200).some(l => IMPORTANT_RE.test(l) && !SOURCE_DECL_RE.test(l)))
}

function compressLog(text: string, maxChars: number, toolName: string): string {
  if (text.length <= maxChars) return text.trimEnd()
  const strict = !isCommandOrDiagnosticTool(toolName)
  return compressFailureSalientText(text, {
    maxChars, headLines: 10, tailLines: 14, contextLines: 2, omissionLabel: 'log lines omitted',
    annotateHeadAndTailRanges: true, ...(strict ? { strictSourceCodeGuard: true } : {}),
    headerBanner: ({ totalLines, keptLines }) => `[Xerxes headroom log preview: kept ${keptLines} of ${totalLines} lines]`,
  })
}

function compressText(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text.trimEnd()
  const lines = splitLines(text)
  if (hasSalientFailureLines(lines, { strictSourceCodeGuard: true })) {
    return compressFailureSalientText(text, {
      maxChars, headLines: 12, tailLines: 14, contextLines: 2, omissionLabel: 'middle lines omitted',
      annotateHeadAndTailRanges: true, strictSourceCodeGuard: true,
      headerBanner: ({ totalLines, omittedLines }) => `[Xerxes headroom text preview: ${totalLines} lines, ${omittedLines} omitted]`,
    })
  }
  if (lines.length <= 60) return fitText(text, maxChars)
  const sel = selectEdges(lines, 40)
  const omitted = lines.length - sel.length
  const head = sel.slice(0, Math.min(20, sel.length))
  const tail = sel.slice(head.length)
  const out = [`[Xerxes headroom text preview: ${lines.length} lines, ${omitted} omitted]`, ...head]
  if (tail.length) out.push(`[... ${omitted} middle lines omitted ...]`, ...tail)
  return fitText(out.join('\n'), maxChars)
}

function selectEdges<T>(items: readonly T[], limit: number): T[] {
  if (items.length <= limit) return [...items]
  const h = Math.max(1, Math.floor(limit / 2))
  return [...items.slice(0, h), ...items.slice(-Math.max(1, limit - h))]
}

/** Head-first for file-like output (the answer is usually near the top), tail-first for commands (summaries and failures land last). */
export type SpillPreviewMode = 'head' | 'tail'
export interface SpillPreview {
  /** Line-addressable rendering of the full result: the form written to disk, so preview line numbers match the file. */
  readonly text: string
  readonly preview: string
  readonly mode: SpillPreviewMode
  readonly totalLines: number
  /** 1-based inclusive range of `text` lines left out of the preview; absent when the cut is by characters. */
  readonly omittedLines?: { readonly first: number; readonly last: number }
  readonly omittedChars: number
}

const SPILL_PRIMARY_SHARE = 0.85
const SPILL_MARKER_RESERVE = 120

export const spillPreviewMode = (toolName: string): SpillPreviewMode => (isCommandOrDiagnosticTool(toolName) ? 'tail' : 'head')

/** Command JSON becomes readable stream text and other JSON is pretty-printed, so a spilled file can be paged by line. */
export function renderSpillText(content: string): string {
  const s = content.trimStart()
  if (!s.startsWith('{') && !s.startsWith('[')) return content
  let value: unknown
  try { value = JSON.parse(content) } catch { return content }
  if (isRecord(value) && (typeof value.stdout === 'string' || typeof value.stderr === 'string')) {
    const meta: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(value)) if (k !== 'stdout' && k !== 'stderr') meta[k] = v
    const parts = [JSON.stringify(meta)]
    if (typeof value.stdout === 'string' && value.stdout) parts.push('--- stdout ---', value.stdout.trimEnd())
    if (typeof value.stderr === 'string' && value.stderr) parts.push('--- stderr ---', value.stderr.trimEnd())
    return parts.join('\n')
  }
  try { return JSON.stringify(value, null, 2) ?? content } catch { return content }
}

/** Whole-line head/tail preview of an oversized result, with exact omitted line numbers for paging the spilled file. */
export function spillToolResultPreview(toolName: string, content: string, maxChars: number): SpillPreview {
  const budget = normalizedMaxChars(maxChars)
  const mode = spillPreviewMode(toolName)
  const text = renderSpillText(content)
  const lines = text.split('\n')
  const totalLines = text ? lines.length : 0
  if (looksBinary(text)) return { text, preview: '[Binary-like tool result omitted from the preview.]', mode, totalLines, omittedChars: text.length }
  if (text.length <= budget) return { text, preview: text, mode, totalLines, omittedChars: 0 }
  const usable = Math.max(2, budget - SPILL_MARKER_RESERVE)
  const primary = Math.floor(usable * SPILL_PRIMARY_SHARE)
  const headBudget = mode === 'head' ? primary : usable - primary
  const tailBudget = usable - headBudget
  let h = 0
  for (let used = 0; h < lines.length; h += 1) { const add = lines[h]!.length + 1; if (used + add > headBudget) break; used += add }
  let t = 0
  for (let used = 0; lines.length - t - 1 >= h; t += 1) { const add = lines[lines.length - 1 - t]!.length + 1; if (used + add > tailBudget) break; used += add }
  if ((mode === 'head' ? h : t) > 0 && h + t < lines.length) {
    const first = h + 1
    const last = lines.length - t
    const omittedChars = lines.slice(h, lines.length - t).join('\n').length
    const marker = `[... lines ${first}-${last} omitted (${fmtInt(omittedChars)} chars) ...]`
    return { text, preview: [...lines.slice(0, h), marker, ...lines.slice(lines.length - t)].join('\n'), mode, totalLines, omittedLines: { first, last }, omittedChars }
  }
  const head = safeSlicePrefix(text, headBudget)
  const tail = safeSliceSuffix(text, tailBudget)
  const omittedChars = Math.max(0, text.length - head.length - tail.length)
  return { text, preview: `${head}\n[... ${fmtInt(omittedChars)} chars omitted ...]\n${tail}`, mode, totalLines, omittedChars }
}

function normalizedMaxChars(value: number | undefined): number {
  if (value === undefined) return DEFAULT_HEADROOM_PREVIEW_CHARS
  if (!Number.isFinite(value)) throw new RangeError('maxChars must be finite')
  const n = Math.trunc(value)
  if (n < 1) throw new RangeError('maxChars must be a positive integer')
  return n
}
