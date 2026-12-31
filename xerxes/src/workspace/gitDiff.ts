// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { GIT_NO_HOOKS_ARGS, sanitizedGitEnv } from '../core/git.js'
import { errorMessage } from '../core/parse.js'

export type DiffLineKind = 'add' | 'context' | 'del' | 'file' | 'hunk' | 'meta'
export interface DiffLine { readonly kind: DiffLineKind; readonly text: string; readonly oldLine?: number | undefined; readonly newLine?: number | undefined }
export interface GitDiffSummary {
  readonly deletions: number; readonly files: number; readonly insertions: number
  readonly lines: readonly DiffLine[]; readonly truncated: boolean; readonly untracked: readonly string[]; readonly untrackedTruncated: boolean
}
export type GitDiffResult = { readonly kind: 'clean' } | { readonly kind: 'error'; readonly message: string } | { readonly kind: 'ok'; readonly diff: GitDiffSummary }
export interface GitDiffRunOutput { readonly code: number; readonly stderr: string; readonly stdout: string }
export type GitDiffRunner = (args: readonly string[], cwd: string) => Promise<GitDiffRunOutput>
export interface CollectGitDiffOptions {
  readonly path?: string; readonly includeUntracked?: boolean; readonly cwd: string
  readonly maxBytes?: number; readonly maxLines?: number; readonly maxUntracked?: number; readonly run?: GitDiffRunner
}

const DEFAULT_MAX_LINES = 4000, DEFAULT_MAX_BYTES = 256 * 1024, DEFAULT_MAX_UNTRACKED = 50
const MAX_RENDERED_ROW_CHARS = 512, TRUNCATED_ROW_SUFFIX = ' … [line truncated]'
const EMPTY_TREE = '4b825dc642cb6eb9a060e54bf8d69288fbee4904'
const GIT_ESCAPES: Record<string, number> = { a: 7, b: 8, t: 9, n: 10, v: 11, f: 12, r: 13, '"': 34, '\\': 92 }

// The Desktop window parses diffs too, and it has no Buffer.
const utf8 = new TextEncoder()
const byteLength = (value: string): number => utf8.encode(value).length

export function isValidRepoRelativePath(path: unknown): path is string {
  return typeof path === 'string' && path.length > 0 && path.length <= 4096
    && !path.startsWith('/') && !path.startsWith('\\') && !/^[A-Za-z]:/.test(path)
    && !/[\0\r\n]/.test(path) && !path.split(/[\\/]/).some(p => p === '..' || p === '.' || p === '')
}

export async function readBoundedStream(stream: ReadableStream<Uint8Array>, limit: number, onLimit?: () => void): Promise<string> {
  const reader = stream.getReader(), chunks: Uint8Array[] = []
  let bytes = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (bytes + value.byteLength > limit) {
        if (onLimit) { onLimit(); break }
        if (bytes < limit) { chunks.push(value.subarray(0, limit - bytes)); bytes = limit }
        continue
      }
      chunks.push(value); bytes += value.byteLength
    }
  } finally { reader.releaseLock() }
  return Buffer.concat(chunks).toString('utf8')
}

const defaultRunner: GitDiffRunner = async (args, cwd) => {
  const proc = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, ...args], { cwd, env: sanitizedGitEnv(), stderr: 'pipe', stdin: 'ignore', stdout: 'pipe' })
  let failure = ''
  const timer = setTimeout(() => { failure = 'Git preview timed out'; proc.kill() }, 15_000)
  timer.unref?.()
  const abortLimit = () => { failure = 'Git preview exceeds the output limit'; proc.kill() }
  try {
    const [stdout, stderr, code] = await Promise.all([readBoundedStream(proc.stdout, 2 * 1024 * 1024, abortLimit), readBoundedStream(proc.stderr, 8192, abortLimit), proc.exited])
    return { code: failure ? 2 : code, stderr: failure || stderr, stdout }
  } finally { clearTimeout(timer) }
}

function sliceSafeUtf16(value: string, maxChars: number): string {
  if (value.length <= maxChars) return value
  let end = maxChars
  if (end > 0) { const c = value.charCodeAt(end - 1); if (c >= 0xd800 && c <= 0xdbff) end -= 1 }
  return value.slice(0, end)
}

function unquoteGitPath(quoted: string): string {
  const bytes: number[] = []
  for (let i = 0; i < quoted.length; i += 1) {
    if (quoted.charCodeAt(i) !== 0x5c || i + 1 >= quoted.length) { bytes.push(...utf8.encode(quoted[i]!)); continue }
    const next = quoted[i + 1]!
    if (next >= '0' && next <= '7') {
      let octal = next, step = 1
      while (step < 3 && i + 1 + step < quoted.length && quoted[i + 1 + step]! >= '0' && quoted[i + 1 + step]! <= '7') { octal += quoted[i + 1 + step]!; step += 1 }
      bytes.push(Number.parseInt(octal, 8) & 0xff); i += step; continue
    }
    i += 1; bytes.push(GIT_ESCAPES[next] ?? next.charCodeAt(0))
  }
  return new TextDecoder('utf-8', { ignoreBOM: true }).decode(new Uint8Array(bytes))
}

function parseDiffGitHeader(raw: string): string {
  const rest = raw.slice('diff --git '.length)
  if (rest.startsWith('"')) {
    const m = rest.match(/^"(?:[^"\\]|\\.)+"\s+"((?:[^"\\]|\\.)+)"$/)
    if (m?.[1]) { const u = unquoteGitPath(m[1]); return u.startsWith('b/') ? u.slice(2) : u }
  }
  if (rest.startsWith('a/') && rest.length >= 7 && (rest.length - 5) % 2 === 0) {
    const half = (rest.length - 5) / 2, cand = rest.slice(2, 2 + half)
    if (rest.slice(2 + half, 5 + half) === ' b/' && rest.slice(5 + half) === cand) return cand
  }
  return rest.match(/^a\/.+? b\/(.+)$/)?.[1] ?? raw
}

export function parseUnifiedDiff(
  text: string,
  { maxBytes = DEFAULT_MAX_BYTES, maxLines = DEFAULT_MAX_LINES, maxRowChars = MAX_RENDERED_ROW_CHARS }: { maxBytes?: number | undefined; maxLines?: number | undefined; maxRowChars?: number | undefined } = {},
): { insertions: number; deletions: number; files: number; lines: DiffLine[]; truncated: boolean } {
  const lines: DiffLine[] = []
  let files = 0, insertions = 0, deletions = 0, bytes = 0, truncated = false
  let oldLine: number | undefined, newLine: number | undefined

  const push = (kind: DiffLineKind, row: string, numbers: Pick<DiffLine, 'oldLine' | 'newLine'> = {}): boolean => {
    if (lines.length >= maxLines || bytes >= maxBytes) { truncated = true; return false }
    let rendered = row
    if (rendered.length > maxRowChars) {
      rendered = sliceSafeUtf16(rendered, maxRowChars - TRUNCATED_ROW_SUFFIX.length) + TRUNCATED_ROW_SUFFIX
      truncated = true
    }
    const rowBytes = byteLength(rendered) + 1
    if (rowBytes > maxBytes - bytes) { truncated = true; return true }
    lines.push({ kind, text: rendered, ...numbers }); bytes += rowBytes; return true
  }

  for (const raw of text.split('\n')) {
    if (raw.startsWith('diff --git ')) { files += 1; oldLine = newLine = undefined; if (!push('file', parseDiffGitHeader(raw))) break }
    else if (raw.startsWith('@@')) {
      const r = raw.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/)
      oldLine = r?.[1] === undefined ? undefined : Number.parseInt(r[1], 10)
      newLine = r?.[2] === undefined ? undefined : Number.parseInt(r[2], 10)
      if (!push('hunk', raw)) break
    } else if (oldLine === undefined && newLine === undefined && (raw.startsWith('+++') || raw.startsWith('---'))) continue
    else if (raw.startsWith('+')) { insertions += 1; if (!push('add', raw, { newLine })) break; if (newLine !== undefined) newLine += 1 }
    else if (raw.startsWith('-')) { deletions += 1; if (!push('del', raw, { oldLine })) break; if (oldLine !== undefined) oldLine += 1 }
    else if (raw.startsWith(' ')) { if (!push('context', raw, { oldLine, newLine })) break; if (oldLine !== undefined) oldLine += 1; if (newLine !== undefined) newLine += 1 }
    else if (/^(?:index |Binary |new file|deleted file|old mode |new mode |similarity|rename |\\)/.test(raw)) { if (!push('meta', raw)) break }
    else if (raw.trim() === '' && lines.length > 0) { if (!push('context', '')) break }
  }
  while (lines.length > 0 && lines[lines.length - 1]!.text === '') lines.pop()
  return { deletions, files, insertions, lines, truncated }
}

export async function collectGitDiff(options: CollectGitDiffOptions): Promise<GitDiffResult> {
  const path = options.path
  if (path !== undefined && !isValidRepoRelativePath(path)) return { kind: 'error', message: 'Choose a workspace-relative file path without parent traversal' }
  const cwd = options.cwd.trim() || process.cwd(), run = options.run ?? defaultRunner
  const maxUntracked = options.maxUntracked ?? DEFAULT_MAX_UNTRACKED
  let inside: GitDiffRunOutput
  try { inside = await run(['rev-parse', '--is-inside-work-tree'], cwd) }
  catch (error) { return { kind: 'error', message: `could not run git: ${errorMessage(error)}` } }
  if (inside.code !== 0 || inside.stdout.trim() !== 'true') return { kind: 'error', message: 'not a git repository — the diff viewer needs a git worktree' }

  const head = await run(['rev-parse', '--verify', 'HEAD'], cwd)
  const base = head.code === 0 ? 'HEAD' : EMPTY_TREE
  const diff = await run([...(path ? ['--literal-pathspecs'] : []), 'diff', '--no-color', '--no-ext-diff', base, '--', ...(path ? [path] : [])], cwd)
  if (diff.code !== 0) return { kind: 'error', message: `git diff failed: ${diff.stderr.trim() || `exit code ${diff.code}`}` }

  const untrackedOut = await run(['ls-files', '--others', '--exclude-standard', ...(options.includeUntracked ? ['-z'] : [])], cwd)
  if (untrackedOut.code !== 0) return { kind: 'error', message: `Could not list untracked files: ${untrackedOut.stderr.trim() || 'Git failed'}` }
  const untrackedAll = untrackedOut.stdout.split(options.includeUntracked ? '\0' : '\n').filter(e => Boolean(e) && (!path || e === path))
  const untracked = untrackedAll.slice(0, maxUntracked), untrackedTruncated = untrackedAll.length > untracked.length

  const maxLines = options.maxLines ?? DEFAULT_MAX_LINES, maxBytes = options.maxBytes ?? DEFAULT_MAX_BYTES
  const parsed = parseUnifiedDiff(diff.stdout, { maxBytes, maxLines })
  if (options.includeUntracked) {
    let usedBytes = parsed.lines.reduce((n, l, i) => n + byteLength(l.text) + (i > 0 ? 1 : 0), 0)
    for (const file of untracked) {
      const remLines = maxLines - parsed.lines.length, remBytes = maxBytes - usedBytes
      if (remLines <= 1 || remBytes <= 0) { parsed.truncated = true; break }
      const preview = await run(['diff', '--no-index', '--no-color', '--no-ext-diff', '--', '/dev/null', file], cwd)
      const extra = preview.code <= 1
        ? parseUnifiedDiff(preview.stdout, { maxLines: remLines, maxBytes: remBytes })
        : { lines: [{ kind: 'file' as const, text: file }, { kind: 'meta' as const, text: `Preview unavailable: ${preview.stderr.trim()}` }], files: 1, insertions: 0, deletions: 0, truncated: false }
      if (!extra.lines.length) extra.lines.push({ kind: 'file', text: file }, { kind: 'meta', text: 'Empty untracked file' })
      else if (preview.code <= 1 && extra.lines.length < remLines && extra.lines.every(l => l.kind === 'file' || l.kind === 'meta') && !extra.lines.some(l => l.text.startsWith('Binary '))) {
        extra.lines.push({ kind: 'meta', text: 'Empty untracked file' })
      }
      for (const l of extra.lines) {
        const line = l.kind === 'file' ? { ...l, text: file } : l
        usedBytes += byteLength(line.text) + (parsed.lines.length > 0 ? 1 : 0)
        parsed.lines.push(line)
      }
      parsed.files += Math.max(1, extra.files); parsed.insertions += extra.insertions; parsed.truncated ||= extra.truncated
    }
  }
  if (parsed.lines.length === 0 && untracked.length === 0) return { kind: 'clean' }
  return { kind: 'ok', diff: { ...parsed, untracked, untrackedTruncated } }
}
