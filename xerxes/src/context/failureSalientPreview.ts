// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const COMMAND_OR_DIAGNOSTIC_TOOLS = new Set(['exec_command', 'bash', 'check_command', 'lsp', 'pty_open', 'pty_write', 'read_terminal_output'])
const COMMAND_TOOL_HINTS = ['exec', 'shell', 'bash', 'test', 'pytest', 'build', 'npm', 'cargo', 'tsc', 'lsp'] as const

const PRIMARY_FAILURE_PATTERNS: readonly RegExp[] = [
  /Traceback \(most recent call last\):|={3,}\s*(?:FAILURES|ERRORS)\s*={3,}|\berror TS\d+:|\berror\[E\d+\]:|\bpanic:\s|\bthread\s+'[^']*'\s+panicked at\b/,
  /\b(?:AssertionError|SyntaxError|TypeError|ReferenceError|RangeError|URIError|EvalError|AggregateError)\b|\b[A-Z][A-Za-z0-9_]*(?:Error|Exception):|(?:^|\s)Error:\s+\S/,
  /^\s*(?:FAIL|FAILED|ERROR)\s+\S|\sFAILED(?:\s+-|\s*\[|\s*$)|---\s*FAIL:\s+\S|^\s*(?:✕|✗|×|\(fail\))\s+\S|^E\s{2,}\S/u,
  /\bfatal(?:\s+error)?:|\bsegmentation fault\b/i,
]
const SOURCE_CODE_FP_RE = /\b(?:throw\s+new|instanceof|extends|catch\s*\(|import\s+.*?\bfrom|export\s+(?:class|interface|type|function|const))\b/
const STACK_FRAME_PATTERNS: readonly RegExp[] = [
  /^\s*at\s+(?:.+?\s+\()?[^\s()]+\.[A-Za-z0-9]{1,10}:\d+:\d+\)?|(?:^|[\s(])[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,10}(?::\d+:\d+\b|\(\d+,\d+\))/,
  /^\s*File "([^"]+)", line (\d+)\b|^\s*[A-Za-z0-9_./\\-]+\.py:\d+:\s+in\s+\S+|^\s*-->\s+\S+:\d+:\d+/,
]
const ALL_SALIENT_PATTERNS: readonly RegExp[] = [...PRIMARY_FAILURE_PATTERNS, ...STACK_FRAME_PATTERNS]
const SUMMARY_LINE_RE =
  /(=+\s+.*?\s+=+|short test summary|\b\d+\s+(?:tests?\s+)?(?:passed|failed|pass|fail)\b|\bpassed in\b|\bfailed in\b|\bnpm ERR!|\bcargo test\b|\ball checks passed\b|\bRan \d+ tests\b|\bexit code\b|\bexited with code\b)/i

export interface SalientFailureHunk {
  readonly start: number; readonly end: number; readonly maxScore: number; readonly totalScore: number; readonly duplicateCount: number
}
export interface FailureSalientCompressOptions {
  readonly maxChars: number; readonly headLines?: number; readonly tailLines?: number; readonly contextLines?: number
  readonly headerBanner?: (stats: { readonly totalLines: number; readonly keptLines: number; readonly omittedLines: number }) => string
  readonly omissionLabel: string; readonly annotateHeadAndTailRanges?: boolean; readonly strictSourceCodeGuard?: boolean
}
interface RenderedHunk { readonly start: number; readonly end: number; readonly text: string; readonly lineCount: number }

export const isHighSurrogateCode = (code: number): boolean => code >= 0xd800 && code <= 0xdbff
export const isLowSurrogateCode = (code: number): boolean => code >= 0xdc00 && code <= 0xdfff

export function safePrefixEnd(text: string, maxEnd: number): number {
  const c = Math.max(0, Math.min(text.length, Math.floor(maxEnd)))
  return c > 0 && c < text.length && isHighSurrogateCode(text.charCodeAt(c - 1)) ? c - 1 : c
}

export function safeSuffixStart(text: string, minStart: number): number {
  const c = Math.max(0, Math.min(text.length, Math.ceil(minStart)))
  return c > 0 && c < text.length && isLowSurrogateCode(text.charCodeAt(c)) ? c + 1 : c
}

export function safeSlicePrefix(text: string, maxChars: number): string {
  return maxChars <= 0 || !text.length ? '' : text.length <= maxChars ? text : text.slice(0, safePrefixEnd(text, maxChars))
}

export function safeSliceSuffix(text: string, maxChars: number): string {
  return maxChars <= 0 || !text.length ? '' : text.length <= maxChars ? text : text.slice(safeSuffixStart(text, text.length - maxChars))
}

export function safeSliceSubstring(text: string, start: number, end: number): string {
  if (end <= start || !text.length) return ''
  const s = safeSuffixStart(text, Math.max(0, start))
  const e = safePrefixEnd(text, Math.min(text.length, end))
  return e > s ? text.slice(s, e) : ''
}

export function fitSurrogateSafeText(text: string, maxChars: number, markerFactory: (omittedChars: number) => string): string {
  if (maxChars <= 0) return ''
  const trimmed = text.trimEnd()
  if (trimmed.length <= maxChars) return trimmed
  const rough = markerFactory(Math.max(1, trimmed.length - maxChars))
  if (maxChars <= rough.length + 6) return safeSlicePrefix(trimmed, maxChars).trimEnd()
  let avail = Math.max(2, maxChars - rough.length)
  for (let i = 0; i < 4; i += 1) {
    const headEnd = safePrefixEnd(trimmed, Math.ceil(avail / 2))
    const tailStart = safeSuffixStart(trimmed, trimmed.length - Math.floor(avail / 2))
    if (tailStart <= headEnd) return safeSlicePrefix(trimmed, maxChars).trimEnd()
    const h = trimmed.slice(0, headEnd).trimEnd()
    const t = trimmed.slice(tailStart).trimStart()
    const cand = h + markerFactory(Math.max(1, trimmed.length - h.length - t.length)) + t
    if (cand.length <= maxChars) return cand.trimEnd()
    avail = Math.max(2, avail - (cand.length - maxChars) - 2)
  }
  return safeSlicePrefix(trimmed, maxChars).trimEnd()
}

export function isCommandOrDiagnosticTool(toolName: string | undefined): boolean {
  const n = toolName?.trim().toLowerCase()
  return Boolean(n && (COMMAND_OR_DIAGNOSTIC_TOOLS.has(n) || COMMAND_TOOL_HINTS.some(h => n.includes(h))))
}

export function lineSalienceScore(line: string, options: { readonly strictSourceCodeGuard?: boolean } = {}): number {
  if (!line) return 0
  const s = line.length > 16_384 ? safeSlicePrefix(line, 4_096) : line
  if (!s || /^\s*(?:PASS\b|✓\s|ok\s+\S)/u.test(s)) return 0
  if (/\b0\s+(?:failed|fail|errors?)\b/i.test(s) && !/\b[1-9]\d*\s+(?:failed|fail|errors?)\b/i.test(s)) {
    return SUMMARY_LINE_RE.test(s) ? 1 : 0
  }
  const code = options.strictSourceCodeGuard === true && SOURCE_CODE_FP_RE.test(s)
  if (!code && PRIMARY_FAILURE_PATTERNS.some(p => p.test(s))) return 3
  if (!code && STACK_FRAME_PATTERNS.some(p => p.test(s))) return 2
  return SUMMARY_LINE_RE.test(s) ? 1 : 0
}

export function hasSalientFailureLines(lines: readonly string[], options: { readonly strictSourceCodeGuard?: boolean } = {}): boolean {
  let frames = 0
  for (let i = 0; i < lines.length; i += 1) {
    const score = lineSalienceScore(lines[i]!, options)
    if (score >= 3 || (score === 2 && ++frames >= 2)) return true
  }
  return false
}

export function extractSalientFailureHunks(
  lines: readonly string[], startIndex: number, endExclusive: number,
  options: { readonly contextLines?: number; readonly strictSourceCodeGuard?: boolean } = {},
): SalientFailureHunk[] {
  const lower = Math.max(0, startIndex)
  const upper = Math.min(lines.length, endExclusive)
  if (upper <= lower) return []
  const ctx = Math.max(0, options.contextLines ?? 2)
  const strictOpt = options.strictSourceCodeGuard === true ? { strictSourceCodeGuard: true } : {}
  const spans: Array<{ start: number; end: number; maxScore: number; totalScore: number; anchors: number[] }> = []

  for (let i = lower; i < upper; i += 1) {
    const score = lineSalienceScore(lines[i] ?? '', strictOpt)
    if (score < 2) continue
    const s = Math.max(lower, i - ctx)
    const e = Math.min(upper - 1, i + ctx)
    const prev = spans.at(-1)
    if (prev && s <= prev.end + 2) {
      prev.end = Math.max(prev.end, e); prev.maxScore = Math.max(prev.maxScore, score); prev.totalScore += score; prev.anchors.push(i)
    } else spans.push({ start: s, end: e, maxScore: score, totalScore: score, anchors: [i] })
  }

  const qualified = options.strictSourceCodeGuard === true ? spans.filter(s => s.maxScore >= 3 || s.anchors.length >= 2) : spans
  const deduped: Array<{ start: number; end: number; maxScore: number; totalScore: number; duplicateCount: number }> = []
  const seen = new Map<string, number>()
  for (const sp of qualified) {
    const sig = sp.anchors.map(i => safeSlicePrefix((lines[i] ?? '').trim(), 320)
      .replace(/\b0x[0-9a-fA-F]+\b/g, '0xADDR')
      .replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b/g, 'TIMESTAMP')
      .replace(/\[\d+(?:\.\d+)?\s*(?:ms|s)\]/gi, '[DURATION]').replace(/\s+/g, ' ')).filter(Boolean).join('\n')
    const idx = seen.get(sig)
    if (idx !== undefined) { deduped[idx]!.duplicateCount += 1; continue }
    seen.set(sig, deduped.length)
    deduped.push({ start: sp.start, end: sp.end, maxScore: sp.maxScore, totalScore: sp.totalScore, duplicateCount: 0 })
  }
  return deduped
}

function clipLineAroundError(line: string, maxChars: number): string {
  if (line.length <= maxChars) return line
  if (maxChars <= 24) return safeSlicePrefix(line, maxChars)
  const el = ' ... '
  const avail = Math.max(8, maxChars - 10)
  const off = findSalientOffset(line)
  if (off <= 0 || off < Math.floor(avail * 0.6)) return safeSlicePrefix(line, Math.max(4, maxChars - 5)) + el
  const start = Math.max(0, off - Math.floor(Math.floor(avail / 2) * 0.4))
  const end = Math.min(line.length, start + avail)
  const adj = Math.max(0, end - avail)
  const built = (adj > 0 ? el : '') + safeSliceSubstring(line, adj, end) + (end < line.length ? el : '')
  return built.length <= maxChars ? built : safeSlicePrefix(built, maxChars)
}

function findSalientOffset(line: string): number {
  for (let i = 0; i < ALL_SALIENT_PATTERNS.length; i += 1) {
    const m = ALL_SALIENT_PATTERNS[i]!.exec(line)
    if (m?.index !== undefined) return m.index
  }
  return -1
}

function collectEdge(
  lines: readonly string[], limit: number, charCap: number, lineCap: number, annotateChars: number, fromTail: boolean, bound: number,
): { readonly rendered: string[]; readonly boundary: number; readonly charsUsed: number } {
  const rendered: string[] = []
  let charsUsed = annotateChars
  let boundary = fromTail ? lines.length : 0
  const maxWidth = Math.min(lineCap, Math.max(24, charCap))
  while (fromTail ? (boundary > bound && lines.length - boundary < limit) : (boundary < Math.min(limit, lines.length))) {
    const idx = fromTail ? boundary - 1 : boundary
    const clipped = clipLineAroundError(lines[idx] ?? '', maxWidth)
    const added = (rendered.length > 0 ? 1 : 0) + clipped.length
    if (charsUsed + added > charCap) {
      if (rendered.length === 0) {
        const piece = (fromTail ? safeSliceSuffix : safeSlicePrefix)(clipped, Math.max(8, charCap - charsUsed))
        if (piece) { rendered.push(piece); boundary = fromTail ? idx : 1 }
      }
      break
    }
    rendered.push(clipped); charsUsed += added; boundary = fromTail ? idx : boundary + 1
  }
  if (fromTail) rendered.reverse()
  return { rendered, boundary, charsUsed }
}

export function compressFailureSalientText(text: string, options: FailureSalientCompressOptions): string {
  const maxChars = Math.max(1, Math.trunc(options.maxChars))
  if (text.length <= maxChars && options.headerBanner === undefined) return text.trimEnd()
  const lines = text.split(/\r?\n/)
  const strict = options.strictSourceCodeGuard === true
  const maxHead = Math.max(0, options.headLines ?? 10)
  const maxTail = Math.max(0, options.tailLines ?? 14)
  if (lines.length <= Math.max(2, Math.min(4, maxHead + maxTail))) return compressFewGiantLines(text, maxChars, options.omissionLabel)

  const roughHead = Math.min(maxHead, Math.floor(lines.length / 3))
  const roughTail = Math.max(roughHead, lines.length - Math.min(maxTail, Math.floor(lines.length / 3)))
  const hasFail = hasSalientFailureLines(lines.slice(roughHead, roughTail), strict ? { strictSourceCodeGuard: true } : {})
  const annotate = options.annotateHeadAndTailRanges === true
  const reserveBanner = options.headerBanner !== undefined ? 76 : 0
  const markerSample = `[... ${lines.length} ${options.omissionLabel} ...]`
  const usable = Math.max(16, maxChars - (reserveBanner + markerSample.length + 16))
  const frac = (a: number, b: number, f: number, p: number) => (a === 0 ? 0 : b === 0 ? (hasFail ? 0.38 : 0.92) : (hasFail ? f : p))
  const headCap = maxHead === 0 ? 0 : Math.max(24, Math.floor(usable * frac(maxHead, maxTail, 0.22, 0.5)))
  const tailCap = maxTail === 0 ? 0 : Math.max(24, Math.floor(usable * frac(maxTail, maxHead, 0.26, 0.46)))
  const perLineCap = Math.max(160, Math.floor(maxChars * 0.35))

  const head = collectEdge(lines, maxHead, headCap, perLineCap, annotate ? 18 : 0, false, lines.length)
  let desiredTail = maxTail
  if (options.headerBanner !== undefined && maxTail > 0) {
    for (let i = Math.max(head.boundary, lines.length - Math.max(maxTail, 26)); i < lines.length - maxTail; i += 1) {
      if (SUMMARY_LINE_RE.test(lines[i] ?? '')) { desiredTail = lines.length - i; break }
    }
  }
  const tail = collectEdge(lines, desiredTail, tailCap, perLineCap, annotate ? 20 : 0, true, head.boundary)

  if (head.boundary >= tail.boundary) {
    const all = [...head.rendered, ...tail.rendered]
    const body = options.headerBanner !== undefined
      ? [options.headerBanner({ totalLines: lines.length, keptLines: all.length, omittedLines: 0 }), ...(annotate && all.length ? [`[lines 1-${lines.length}]`] : []), ...all].join('\n')
      : all.join('\n')
    return fitSurrogateSafeText(body, maxChars, o => `\n\n[... ${o} chars omitted ...]\n\n`)
  }

  const hunks = extractSalientFailureHunks(lines, head.boundary, tail.boundary, { contextLines: options.contextLines ?? 2, ...(strict ? { strictSourceCodeGuard: true } : {}) })
    .sort((a, b) => b.maxScore - a.maxScore || b.totalScore - a.totalScore || a.start - b.start)
  let remBudget = Math.max(0, maxChars - (reserveBanner + head.charsUsed + tail.charsUsed + markerSample.length + 12))
  const hunkLineCap = Math.max(120, Math.min(perLineCap, Math.floor(Math.max(240, remBudget) * 0.55)))
  const chosen: RenderedHunk[] = []

  for (const hunk of hunks) {
    const hdr = `[lines ${hunk.start + 1}-${hunk.end + 1}]${hunk.duplicateCount > 0 ? ` (+${hunk.duplicateCount} similar omitted)` : ''}`
    const body = [hdr]
    for (let i = hunk.start; i <= hunk.end; i += 1) body.push(clipLineAroundError(lines[i] ?? '', hunkLineCap))
    const rendered = body.join('\n')
    const cost = rendered.length + markerSample.length + 6
    if (cost <= remBudget) { chosen.push({ start: hunk.start, end: hunk.end, text: rendered, lineCount: hunk.end - hunk.start + 1 }); remBudget -= cost }
    else if (!chosen.length && remBudget >= hdr.length + 40) {
      const compact = fitSingleHunk(lines, hunk, hdr, remBudget - markerSample.length - 4)
      if (compact) { chosen.push(compact); break }
    }
  }
  chosen.sort((a, b) => a.start - b.start)

  const totalKept = head.boundary + (lines.length - tail.boundary) + chosen.reduce((s, h) => s + h.lineCount, 0)
  const blocks: string[] = []
  if (options.headerBanner !== undefined) blocks.push(options.headerBanner({ totalLines: lines.length, keptLines: totalKept, omittedLines: Math.max(0, lines.length - totalKept) }))
  let cursor = 0
  if (head.rendered.length) { blocks.push(annotate ? `[lines 1-${head.boundary}]\n${head.rendered.join('\n')}` : head.rendered.join('\n')); cursor = head.boundary }
  for (const h of chosen) {
    if (h.start > cursor) blocks.push(`[... ${h.start - cursor} ${options.omissionLabel} ...]`)
    blocks.push(h.text); cursor = h.end + 1
  }
  if (tail.boundary > cursor) blocks.push(`[... ${tail.boundary - cursor} ${options.omissionLabel} ...]`)
  if (tail.rendered.length) blocks.push(annotate ? `[lines ${tail.boundary + 1}-${lines.length}]\n${tail.rendered.join('\n')}` : tail.rendered.join('\n'))

  const assembled = blocks.join(options.headerBanner !== undefined ? '\n' : '\n\n').trimEnd()
  if (assembled.length <= maxChars) return assembled
  if (chosen.length) {
    const primary = chosen[0]!.text
    const idx = assembled.indexOf(primary)
    if (idx >= 0 && primary.length + 32 < maxChars) {
      const rem = maxChars - primary.length - 4
      const half = Math.max(0, Math.floor(rem / 2))
      const stitched = [safeSlicePrefix(assembled.slice(0, idx).trimEnd(), half), primary, safeSliceSuffix(assembled.slice(idx + primary.length).trimStart(), Math.max(0, rem - half))].filter(Boolean).join('\n').trimEnd()
      if (stitched.length <= maxChars) return stitched
    }
  }
  return fitSurrogateSafeText(assembled, maxChars, o => `\n[... ${o} chars omitted ...]\n`)
}

function fitSingleHunk(lines: readonly string[], hunk: SalientFailureHunk, hdr: string, budget: number): RenderedHunk | undefined {
  if (budget <= hdr.length + 12) return undefined
  let best = hunk.start
  let bestScore = -1
  for (let i = hunk.start; i <= hunk.end; i += 1) { const s = lineSalienceScore(lines[i] ?? ''); if (s > bestScore) { bestScore = s; best = i } }
  const s = Math.max(hunk.start, best - 1)
  const e = Math.min(hunk.end, best + 1)
  const subHdr = `[lines ${s + 1}-${e + 1}]`
  const allow = Math.max(16, Math.floor((budget - subHdr.length - 4) / Math.max(1, e - s + 1)))
  const sub = [subHdr, ...Array.from({ length: e - s + 1 }, (_, k) => clipLineAroundError(lines[s + k] ?? '', allow))].join('\n')
  if (sub.length <= budget) return { start: s, end: e, text: sub, lineCount: e - s + 1 }
  const oneHdr = `[lines ${best + 1}-${best + 1}]`
  const one = `${oneHdr}\n${clipLineAroundError(lines[best] ?? '', Math.max(12, budget - oneHdr.length - 1))}`
  return one.length <= budget ? { start: best, end: best, text: one, lineCount: 1 } : undefined
}

function compressFewGiantLines(text: string, maxChars: number, omissionLabel: string): string {
  const label = omissionLabel.includes('pre-pruning') ? 'chars omitted by pre-pruning' : 'chars omitted'
  const off = findSalientOffset(text)
  const edge = Math.floor(maxChars * 0.25)
  if (off > edge && off < text.length - edge && maxChars >= 160) {
    const usable = Math.max(24, maxChars - 76)
    const eLen = Math.max(8, Math.floor(usable * 0.25))
    const mLen = Math.max(16, usable - eLen * 2)
    const hEnd = safePrefixEnd(text, eLen)
    const tStart = safeSuffixStart(text, text.length - eLen)
    const mStart = Math.max(hEnd, Math.min(off - Math.floor(mLen * 0.25), tStart - mLen))
    const mEnd = Math.min(tStart, mStart + mLen)
    if (mEnd > mStart && mStart >= hEnd && tStart >= mEnd) {
      const cand = `${text.slice(0, hEnd)}\n\n[... ${Math.max(1, mStart - hEnd)} ${label} ...]\n\n${safeSliceSubstring(text, mStart, mEnd)}\n\n[... ${Math.max(1, tStart - mEnd)} ${label} ...]\n\n${text.slice(tStart)}`
      if (cand.length <= maxChars) return cand.trimEnd()
    }
  }
  return fitSurrogateSafeText(text, maxChars, o => `\n\n[... ${o} ${label} ...]\n\n`)
}
