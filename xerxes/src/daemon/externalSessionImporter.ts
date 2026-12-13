// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Strictly read-only discovery and transcript import from external coding agent runtimes
 * (Google Antigravity, Anthropic Claude Code, OpenAI Codex). Never writes or locks external files/DBs.
 */

import { Database } from 'bun:sqlite'
import { closeSync, openSync, readdirSync, readSync, statSync, type Dirent, type Stats } from 'node:fs'
import { homedir } from 'node:os'
import { basename, join, resolve } from 'node:path'

import type { AcpExternalAgentProvider } from '../acp/externalAgents.js'
import { isRecord, optionalString } from '../core/parse.js'
import type { DaemonSession } from './runtime.js'

const VALID_SESSION_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/
const MAX_SCAN_SLICE_BYTES = 24 * 1024
const MAX_TURN_COUNT_SCAN_BYTES = 64 * 1024 * 1024
const TURN_SCAN_CHUNK_BYTES = 256 * 1024
const MAX_IMPORT_FILE_BYTES = 32 * 1024 * 1024
const MAX_IMPORT_MESSAGES = 4_000
const MAX_PREVIEW_CHARS = 160
const MAX_TITLE_CHARS = 100
const MAX_TOOL_OUTPUT_CHARS = 64 * 1024
const MAX_CACHE = 512
const MAX_TRANSCRIPT_CACHE = 32

const CODEX_BOILERPLATE = [
  '# AGENTS.md instructions for ',
  '<environment_context>',
  '<permissions instructions>',
  '<INSTRUCTIONS>',
  '<collaboration_mode>',
  '<turn_aborted>',
] as const

export interface ExternalImportableSession {
  readonly id: string; readonly runtime_id: string; readonly runtime_name: string
  readonly provider: AcpExternalAgentProvider; readonly title: string; readonly cwd: string
  readonly updated_at: string; readonly preview?: string; readonly model?: string
  readonly thought_level?: string; readonly turn_count?: number; readonly message_count?: number
  readonly source?: string; readonly already_imported?: boolean
}

export interface ImportedExternalTranscript {
  readonly title: string; readonly cwd?: string; readonly model?: string; readonly thoughtLevel?: string
  readonly messages: DaemonSession['messages']; readonly toolExecutions: DaemonSession['toolExecutions']
  readonly thinkingContent: string[]; readonly turnCount: number
}

export interface DiscoverImportableSessionsOptions {
  readonly allProjects?: boolean; readonly cwd?: string
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly existingExternalKeys?: ReadonlySet<string>
  readonly homeDir?: string; readonly limit?: number; readonly query?: string; readonly runtime?: string
}

export interface LoadExternalTranscriptOptions {
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly externalSessionId: string; readonly homeDir?: string
  readonly runtimeId: string; readonly source?: string
}

type WireToolCall = { readonly id: string; readonly type: 'function'; readonly function: { readonly name: string; readonly arguments: string } }
type EnvOpts = { readonly env?: Readonly<Record<string, string | undefined>>; readonly homeDir?: string }

// ── Bounded Mtime/Size-Gated Caches & Minimal Read-Only FS Primitives (5 sync FS calls) ──

const metaCache = new Map<string, { readonly sig: string; readonly value: unknown }>()
const transcriptCache = new Map<string, { readonly sig: string; readonly value: ImportedExternalTranscript }>()

function cachedBySig<T>(cache: Map<string, { readonly sig: string; readonly value: unknown }>, max: number, key: string, sig: string, compute: () => T): T {
  const hit = cache.get(key)
  if (hit && hit.sig === sig) return hit.value as T
  const value = compute()
  if (cache.has(key)) cache.delete(key)
  else if (cache.size >= max) { const k = cache.keys().next().value; if (k !== undefined) cache.delete(k) }
  cache.set(key, { sig, value })
  return value
}

/** Clear bounded mtime-gated discovery and transcript caches. */
export function clearExternalSessionImporterCaches(): void { metaCache.clear(); transcriptCache.clear() }

const statSig = (st: Stats, extra = ''): string => `${st.mtimeMs}:${st.size}${extra}`
const safeStat = (p: string): Stats | null => { try { return statSync(p) } catch { return null } }
const safeReaddir = (p: string): readonly Dirent[] => { try { return readdirSync(p, { withFileTypes: true }) } catch { return [] } }
const readBytes = (fd: number, buf: Buffer, len: number, pos: number | null): number => readSync(fd, buf, 0, len, pos)

function withReadFd<T>(filePath: string, fn: (fd: number) => T): T | null {
  let fd: number | undefined
  try { fd = openSync(filePath, 'r'); return fn(fd) } catch { return null }
  finally { if (fd !== undefined) try { closeSync(fd) } catch { /* ignore */ } }
}

function readHeadAndTail(filePath: string, sliceBytes = MAX_SCAN_SLICE_BYTES, st?: Stats | null): { readonly head: string; readonly size: number; readonly tail: string } | null {
  const s = st ?? safeStat(filePath)
  if (!s?.isFile() || s.size === 0) return null
  return withReadFd(filePath, fd => {
    if (s.size <= sliceBytes * 2) {
      const buf = Buffer.allocUnsafe(s.size)
      const text = buf.subarray(0, readBytes(fd, buf, s.size, 0)).toString('utf8')
      return { head: text, tail: text, size: s.size }
    }
    const hBuf = Buffer.allocUnsafe(sliceBytes), tBuf = Buffer.allocUnsafe(sliceBytes)
    return {
      head: hBuf.subarray(0, readBytes(fd, hBuf, sliceBytes, 0)).toString('utf8'),
      tail: tBuf.subarray(0, readBytes(fd, tBuf, sliceBytes, Math.max(0, s.size - sliceBytes))).toString('utf8'),
      size: s.size,
    }
  })
}

function readBoundedFileText(filePath: string, st?: Stats | null, maxBytes = MAX_IMPORT_FILE_BYTES): string | null {
  const s = st ?? safeStat(filePath)
  if (!s?.isFile() || s.size === 0) return null
  return withReadFd(filePath, fd => {
    const len = Math.min(s.size, maxBytes), off = s.size <= maxBytes ? 0 : s.size - maxBytes
    const buf = Buffer.allocUnsafe(len)
    const raw = buf.subarray(0, readBytes(fd, buf, len, off)).toString('utf8')
    if (off === 0) return raw
    const nl = raw.indexOf('\n')
    return nl >= 0 ? raw.slice(nl + 1) : raw
  })
}

function countJsonlMatchingLines(tag: string, filePath: string, match: (line: string) => boolean, st?: Stats | null): number | undefined {
  const s = st ?? safeStat(filePath)
  if (!s?.isFile() || s.size === 0 || s.size > MAX_TURN_COUNT_SCAN_BYTES) return undefined
  return cachedBySig(metaCache, MAX_CACHE, `cnt:${tag}:${filePath}`, statSig(s), () =>
    withReadFd(filePath, fd => {
      const buf = Buffer.allocUnsafe(Math.min(TURN_SCAN_CHUNK_BYTES, s.size))
      let leftover = '', count = 0
      while (true) {
        const n = readBytes(fd, buf, buf.length, null)
        if (n <= 0) break
        const text = leftover + buf.subarray(0, n).toString('utf8')
        let start = 0
        for (let nl = text.indexOf('\n', start); nl >= 0; nl = text.indexOf('\n', start)) {
          const line = text.slice(start, nl)
          if (line.length > 0 && match(line)) count += 1
          start = nl + 1
        }
        leftover = text.slice(start)
      }
      return count + (leftover.length > 0 && match(leftover) ? 1 : 0)
    }) ?? undefined,
  )
}

// ── Shared Parsing & Normalization Helpers ───────────────────────────────────

const resolveHomeDir = (o: EnvOpts): string => resolve(o.homeDir ?? (o.env ?? process.env).HOME?.trim() ?? homedir())
const normalizePath = (raw: string): string => { const t = raw.trim(); return t ? resolve(t).replace(/\/+$/, '') || '/' : '' }
const clipText = (raw: string, limit: number): string => { const c = raw.replace(/\s+/g, ' ').trim(); return c.length <= limit ? c : `${c.slice(0, limit - 1)}…` }
const isSafeSessionId = (id: string): boolean => { const c = id.trim(); return Boolean(c && VALID_SESSION_ID_RE.test(c) && c !== '.' && c !== '..' && !c.includes('..')) }
const boundToolOutput = (raw: string): string => raw.length > MAX_TOOL_OUTPUT_CHARS ? `${raw.slice(0, MAX_TOOL_OUTPUT_CHARS)}\n… (truncated)` : raw
const safeJson = (v: unknown, fb = '{}'): string => { try { return JSON.stringify(v) ?? fb } catch { return fb } }

function parseJsonlRecords(raw: string, onRecord: (record: Record<string, unknown>) => void): void {
  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t.startsWith('{')) continue
    try { const p: unknown = JSON.parse(t); if (isRecord(p)) onRecord(p) } catch { /* skip */ }
  }
}

function finalizeTranscript(
  title: string,
  messages: DaemonSession['messages'],
  toolExecutions: DaemonSession['toolExecutions'],
  thinkingContent: string[],
  meta: { readonly cwd?: string; readonly model?: string; readonly thoughtLevel?: string },
): ImportedExternalTranscript {
  if (messages.length > MAX_IMPORT_MESSAGES) {
    messages.splice(0, messages.length - MAX_IMPORT_MESSAGES)
    while (messages.length > 0 && messages[0]?.role === 'tool') messages.shift()
  }
  return {
    title,
    ...(meta.cwd ? { cwd: meta.cwd } : {}),
    ...(meta.model ? { model: meta.model } : {}),
    ...(meta.thoughtLevel ? { thoughtLevel: meta.thoughtLevel } : {}),
    messages, toolExecutions, thinkingContent,
    turnCount: messages.filter(m => m.role === 'user').length,
  }
}

function cachedTranscript(key: string, sig: string, build: () => ImportedExternalTranscript | null): ImportedExternalTranscript | null {
  const hit = transcriptCache.get(key)
  const val = hit && hit.sig === sig ? hit.value : build()
  if (!val) return null
  if (!hit || hit.sig !== sig) {
    if (transcriptCache.has(key)) transcriptCache.delete(key)
    else if (transcriptCache.size >= MAX_TRANSCRIPT_CACHE) { const k = transcriptCache.keys().next().value; if (k !== undefined) transcriptCache.delete(k) }
    transcriptCache.set(key, { sig, value: val })
  }
  return {
    ...val,
    messages: [...val.messages],
    toolExecutions: val.toolExecutions.map(e => (isRecord(e) ? { ...e } : e)) as DaemonSession['toolExecutions'],
    thinkingContent: [...val.thinkingContent],
  }
}

function makeSession(
  provider: AcpExternalAgentProvider, runtimeName: string, id: string, title: string, cwd: string, mtimeMs: number,
  extra: { readonly preview?: string; readonly model?: string; readonly thoughtLevel?: string; readonly turnCount?: number; readonly stepCount?: number; readonly source?: string },
): ExternalImportableSession {
  return {
    id, runtime_id: provider, runtime_name: runtimeName, provider, title, cwd,
    updated_at: new Date(mtimeMs).toISOString(),
    ...(extra.preview ? { preview: clipText(extra.preview, MAX_PREVIEW_CHARS) } : {}),
    ...(extra.model ? { model: extra.model } : {}),
    ...(extra.thoughtLevel ? { thought_level: extra.thoughtLevel } : {}),
    ...(extra.turnCount && extra.turnCount > 0 ? { turn_count: extra.turnCount } : {}),
    ...(extra.stepCount && extra.stepCount > 0 ? { message_count: extra.stepCount } : {}),
    ...(extra.source ? { source: extra.source } : {}),
  }
}

function recordToolOutput(
  callId: string, fallbackId: string, rawOut: string, isError: boolean,
  execIndexById: Map<string, number>, toolExecutions: DaemonSession['toolExecutions'], messages: DaemonSession['messages'],
): void {
  const bounded = boundToolOutput(rawOut)
  const idx = callId ? execIndexById.get(callId) : undefined
  const exec = idx !== undefined ? toolExecutions[idx] : undefined
  const name = exec && isRecord(exec) && typeof exec.name === 'string' ? exec.name : 'tool'
  if (exec && isRecord(exec)) {
    exec.result = bounded
    if (isError) exec.error = bounded.slice(0, 240) || 'Tool failed'
  }
  messages.push({ role: 'tool', tool_call_id: callId || fallbackId, name, content: bounded, ...(isError ? { is_error: true } : {}) })
}

// ── Antigravity Discovery & Transcript Import ────────────────────────────────

/** Strip Antigravity XML wrappers (`<USER_REQUEST>`, `<ADDITIONAL_METADATA>`, `<USER_SETTINGS_CHANGE>`). */
export function cleanAgyUserPromptText(raw: string): string {
  const open = '<USER_REQUEST>', start = raw.indexOf(open)
  if (start >= 0) {
    const end = raw.indexOf('</USER_REQUEST>', start + open.length)
    return (end < 0 ? raw.slice(start + open.length) : raw.slice(start + open.length, end)).trim()
  }
  return raw
    .replace(/<(ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|CONTEXT_SUMMARY)>[\s\S]*?<\/\1>/gi, '')
    .trim()
}

function extractAgyTaskHeading(sessionDir: string, taskSt?: Stats | null): string | undefined {
  const taskPath = join(sessionDir, 'task.md')
  const st = taskSt === undefined ? safeStat(taskPath) : taskSt
  if (!st?.isFile()) return undefined
  for (const line of (readHeadAndTail(taskPath, 2048, st)?.head ?? '').split('\n')) {
    const c = /^#{1,2}\s+(.+)$/.exec(line.trim())?.[1]?.trim()
    if (c && !/^(?:tasks?|checklist)$/i.test(c)) return clipText(c, MAX_TITLE_CHARS)
  }
  return undefined
}

function inferAgyThoughtLevel(model: string | undefined): string | undefined {
  const l = model?.trim().toLowerCase() ?? ''
  if (!l) return undefined
  if (l.endsWith('-xhigh') || l.includes('extra-high')) return 'xhigh'
  return (['high', 'medium', 'low', 'max'] as const).find(lvl => l.endsWith(`-${lvl}`))
}

const extractAgyCwd = (text: string): string | undefined =>
  (/Command Working Directory:\s*(\/[^\r\n]+)/.exec(text) ?? /Active Workspaces:\s*\n\s*-\s*(\/[^\r\n]+)/.exec(text))?.[1]?.trim() || undefined

const agyBrainRoots = (homeDir: string) => [
  { dir: join(homeDir, '.gemini', 'antigravity-cli', 'brain'), source: 'antigravity-cli' },
  { dir: join(homeDir, '.gemini', 'antigravity', 'brain'), source: 'antigravity' },
] as const

function findAgyTranscript(sessionDir: string, preferCompact: boolean): { readonly path: string; readonly stat: Stats } | undefined {
  const logsDir = join(sessionDir, '.system_generated', 'logs')
  for (const name of preferCompact ? ['transcript.jsonl', 'transcript_full.jsonl'] : ['transcript_full.jsonl', 'transcript.jsonl']) {
    const p = join(logsDir, name), st = safeStat(p)
    if (st?.isFile()) return { path: p, stat: st }
  }
  return undefined
}

const isAgyExplicitUserLine = (l: string): boolean =>
  l.includes('"USER_INPUT"') && (l.includes('"USER_EXPLICIT"') || l.includes('"source":"USER"') || l.includes('"source": "USER"') || !l.includes('"source"'))
const isClaudeRealUserLine = (l: string): boolean =>
  (l.includes('"type":"user"') || l.includes('"type": "user"'))
  && !l.includes('"isMeta":true') && !l.includes('"isMeta": true')
  && !l.includes('"isSidechain":true') && !l.includes('"isSidechain": true') && !l.includes('"tool_result"')
const isCodexRealUserLine = (l: string): boolean =>
  l.includes('"response_item"') && (l.includes('"role":"user"') || l.includes('"role": "user"'))
  && !CODEX_BOILERPLATE.some(m => l.includes(m))

function normalizeAgyToolArgs(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v === 'string') {
      const t = v.trim()
      if (t.length >= 2 && t.startsWith('"') && t.endsWith('"')) {
        try { const p: unknown = JSON.parse(t); out[k] = typeof p === 'string' ? p : v; continue } catch { /* keep */ }
      }
    }
    out[k] = v
  }
  return out
}

function discoverAntigravitySessions(homeDir: string): ExternalImportableSession[] {
  const byId = new Map<string, { readonly mtimeMs: number; readonly session: ExternalImportableSession }>()
  for (const { dir: rootDir, source } of agyBrainRoots(homeDir)) {
    for (const dirent of safeReaddir(rootDir)) {
      const entry = String(dirent.name)
      if (!isSafeSessionId(entry)) continue
      const sessionDir = join(rootDir, entry)
      const found = findAgyTranscript(sessionDir, true)
      if (!found) continue
      const { path: transcriptPath, stat: st } = found
      const prev = byId.get(entry)
      if (prev && prev.mtimeMs >= st.mtimeMs) continue
      const taskSt = safeStat(join(sessionDir, 'task.md'))
      const session = cachedBySig<ExternalImportableSession | null>(
        metaCache, MAX_CACHE, `agy:${transcriptPath}`, statSig(st, `:${taskSt?.mtimeMs ?? 0}`),
        () => {
          const slice = readHeadAndTail(transcriptPath, MAX_SCAN_SLICE_BYTES, st)
          if (!slice) return null
          let firstUser = '', hasExplicit = false, startsSystem = false, sawFirst = false
          let cwd = extractAgyCwd(slice.head) ?? '', model = '', preview = '', headUsers = 0, maxStep = -1
          const inspect = (chunk: string, isHead: boolean): void => parseJsonlRecords(chunk, p => {
            const type = typeof p.type === 'string' ? p.type : '', src = typeof p.source === 'string' ? p.source : ''
            if (typeof p.step_index === 'number' && p.step_index > maxStep) maxStep = p.step_index
            if (isHead && !sawFirst) { sawFirst = true; if (type === 'SYSTEM_MESSAGE' || src === 'SYSTEM') startsSystem = true }
            if (type === 'USER_INPUT' && (!src || src === 'USER_EXPLICIT' || src === 'USER')) {
              if (isHead) hasExplicit = true
              const content = typeof p.content === 'string' ? p.content : ''
              if (isHead && !cwd) cwd = extractAgyCwd(content) ?? ''
              const cleaned = cleanAgyUserPromptText(content)
              if (cleaned) { if (isHead) { headUsers += 1; if (!firstUser) firstUser = cleaned } preview = cleaned }
            } else if (type === 'PLANNER_RESPONSE') {
              model = optionalString(p.model) ?? model
              preview = optionalString(p.content) ?? preview
            }
          })
          inspect(slice.head, true)
          if ((startsSystem && !hasExplicit) || !hasExplicit) return null
          if (slice.tail !== slice.head) inspect(slice.tail, false)
          const turnCount = slice.size <= MAX_SCAN_SLICE_BYTES * 2 ? headUsers : (countJsonlMatchingLines('agy', transcriptPath, isAgyExplicitUserLine, st) ?? headUsers)
          const title = extractAgyTaskHeading(sessionDir, taskSt) || (firstUser ? clipText(firstUser.split('\n')[0] ?? firstUser, MAX_TITLE_CHARS) : `Antigravity ${entry.slice(0, 8)}`)
          const thoughtLevel = inferAgyThoughtLevel(model)
          return makeSession('antigravity', 'Antigravity', entry, title, cwd, st.mtimeMs, {
            preview, model, ...(thoughtLevel ? { thoughtLevel } : {}), turnCount,
            ...(maxStep >= 0 ? { stepCount: maxStep + 1 } : {}), source,
          })
        },
      )
      if (session) byId.set(entry, { mtimeMs: st.mtimeMs, session })
    }
  }
  return [...byId.values()].sort((a, b) => b.mtimeMs - a.mtimeMs).map(i => i.session)
}

export function loadAntigravityTranscript(externalSessionId: string, homeDir: string, preferredSource?: string): ImportedExternalTranscript | null {
  if (!isSafeSessionId(externalSessionId)) return null
  const roots = agyBrainRoots(homeDir)
  const ordered = preferredSource ? [...roots.filter(r => r.source === preferredSource), ...roots.filter(r => r.source !== preferredSource)] : roots
  let sessionDir: string | undefined, found: { readonly path: string; readonly stat: Stats } | undefined
  for (const { dir } of ordered) {
    const candidateDir = join(dir, externalSessionId), f = findAgyTranscript(candidateDir, false)
    if (f) { sessionDir = candidateDir; found = f; break }
  }
  if (!sessionDir || !found) return null
  const taskSt = safeStat(join(sessionDir, 'task.md'))
  return cachedTranscript(`agy:${found.path}`, statSig(found.stat, `:${taskSt?.mtimeMs ?? 0}`), () => {
    const raw = readBoundedFileText(found.path, found.stat)
    if (!raw) return null
    const messages: DaemonSession['messages'] = [], toolExecutions: DaemonSession['toolExecutions'] = [], thinkingContent: string[] = []
    const pending: Array<{ readonly id: string; readonly name: string; readonly inputs: Record<string, unknown> }> = []
    let model = '', cwd = '', firstUser = ''
    parseJsonlRecords(raw, p => {
      const type = typeof p.type === 'string' ? p.type : '', src = typeof p.source === 'string' ? p.source : ''
      const stepIdx = typeof p.step_index === 'number' ? p.step_index : messages.length
      if (type === 'USER_INPUT') {
        if (src && src !== 'USER_EXPLICIT' && src !== 'USER') return
        const content = typeof p.content === 'string' ? p.content : ''
        if (!cwd) cwd = extractAgyCwd(content) ?? ''
        const clean = cleanAgyUserPromptText(content)
        if (!clean) return
        pending.length = 0; if (!firstUser) firstUser = clean; messages.push({ role: 'user', content: clean })
      } else if (type === 'PLANNER_RESPONSE') {
        model = optionalString(p.model) ?? model
        const thinking = typeof p.thinking === 'string' ? p.thinking.trim() : ''
        const content = typeof p.content === 'string' ? p.content : ''
        const wireCalls: WireToolCall[] = []
        const rawCalls = Array.isArray(p.tool_calls) ? p.tool_calls : []
        for (let idx = 0; idx < rawCalls.length; idx += 1) {
          const call = rawCalls[idx]
          if (!isRecord(call)) continue
          const name = optionalString(call.name) ?? 'tool', args = call.args
          let argsStr = '{}', inputs: Record<string, unknown> = {}
          if (typeof args === 'string') {
            argsStr = args
            try { const pa: unknown = JSON.parse(args); if (isRecord(pa)) { inputs = normalizeAgyToolArgs(pa); argsStr = safeJson(inputs) } } catch { inputs = { raw: args } }
          } else if (isRecord(args)) { inputs = normalizeAgyToolArgs(args); argsStr = safeJson(inputs) }
          const id = `agy-imp-${stepIdx}-${idx}`
          wireCalls.push({ id, type: 'function', function: { name, arguments: argsStr } })
          pending.push({ id, name, inputs })
        }
        if (!content && !thinking && wireCalls.length === 0) return
        messages.push({ role: 'assistant', content, ...(thinking ? { thinking } : {}), ...(wireCalls.length > 0 ? { tool_calls: wireCalls } : {}) })
        thinkingContent.push(thinking)
      } else if (type === 'GENERIC' && pending.length > 0) {
        const m = pending.shift()!, bounded = boundToolOutput(typeof p.content === 'string' ? p.content : '')
        messages.push({ role: 'tool', tool_call_id: m.id, name: m.name, content: bounded })
        toolExecutions.push({ toolCallId: m.id, name: m.name, inputs: m.inputs, result: bounded, permitted: true, durationMs: 0 })
      }
    })
    const title = extractAgyTaskHeading(sessionDir, taskSt) || (firstUser ? clipText(firstUser.split('\n')[0] ?? firstUser, MAX_TITLE_CHARS) : `Antigravity ${externalSessionId.slice(0, 8)}`)
    const thoughtLevel = inferAgyThoughtLevel(model)
    return finalizeTranscript(title, messages, toolExecutions, thinkingContent, { cwd, model, ...(thoughtLevel ? { thoughtLevel } : {}) })
  })
}

// ── Claude Code Discovery & Transcript Import ────────────────────────────────

const cleanClaudeUserText = (raw: string): string =>
  raw
    .replace(/<(system-reminder|ide_opened_file|ide_selection|command-message|local-command-stdout)>[\s\S]*?<\/\1>/gi, '')
    .replace(/<command-name>([\s\S]*?)<\/command-name>/gi, '$1')
    .replace(/<command-args>([\s\S]*?)<\/command-args>/gi, ' $1')
    .trim()

function discoverClaudeCodeSessions(homeDir: string): ExternalImportableSession[] {
  const projectsRoot = join(homeDir, '.claude', 'projects')
  const found: Array<{ readonly mtimeMs: number; readonly session: ExternalImportableSession }> = []
  for (const projEntry of safeReaddir(projectsRoot)) {
    const proj = String(projEntry.name), projDir = join(projectsRoot, proj)
    for (const fileEntry of safeReaddir(projDir)) {
      const file = String(fileEntry.name)
      if (!file.endsWith('.jsonl') || file.startsWith('agent-')) continue
      const stem = file.slice(0, -6)
      if (!isSafeSessionId(stem)) continue
      const fullPath = join(projDir, file), st = safeStat(fullPath)
      if (!st?.isFile()) continue
      const session = cachedBySig<ExternalImportableSession | null>(metaCache, MAX_CACHE, `claude:${fullPath}`, statSig(st), () => {
        const slice = readHeadAndTail(fullPath, MAX_SCAN_SLICE_BYTES, st)
        if (!slice) return null
        let sessionId = stem, cwd = '', customTitle = '', firstUser = '', preview = '', model = '', userTurns = 0
        const inspect = (chunk: string, isHead: boolean): void => parseJsonlRecords(chunk, p => {
          if (p.isSidechain === true) return
          sessionId = optionalString(p.sessionId) ?? sessionId
          if (!cwd) cwd = optionalString(p.cwd) ?? ''
          if (p.type === 'custom-title') customTitle = optionalString(p.customTitle) ?? customTitle
          else if (p.type === 'user' && p.isMeta !== true && isRecord(p.message) && typeof p.message.content === 'string') {
            const cleaned = cleanClaudeUserText(p.message.content)
            if (cleaned) { if (isHead) userTurns += 1; if (!firstUser) firstUser = cleaned; preview = cleaned }
          } else if (p.type === 'assistant' && isRecord(p.message)) {
            model = optionalString(p.message.model) ?? model
            if (Array.isArray(p.message.content)) {
              for (const part of p.message.content) if (isRecord(part) && part.type === 'text') preview = optionalString(part.text) ?? preview
            }
          }
        })
        inspect(slice.head, true)
        if (slice.tail !== slice.head) inspect(slice.tail, false)
        if (!firstUser && !customTitle) return null
        const turnCount = slice.size <= MAX_SCAN_SLICE_BYTES * 2 ? userTurns : (countJsonlMatchingLines('claude', fullPath, isClaudeRealUserLine, st) ?? userTurns)
        const title = clipText(customTitle || firstUser.split('\n')[0] || `Claude Code ${sessionId.slice(0, 8)}`, MAX_TITLE_CHARS)
        return makeSession('claude-code', 'Claude Code', sessionId, title, cwd, st.mtimeMs, { preview, model, turnCount, source: proj })
      })
      if (session) found.push({ mtimeMs: st.mtimeMs, session })
    }
  }
  return found.sort((a, b) => b.mtimeMs - a.mtimeMs).map(i => i.session)
}

export function loadClaudeCodeTranscript(externalSessionId: string, homeDir: string, preferredSource?: string): ImportedExternalTranscript | null {
  if (!isSafeSessionId(externalSessionId)) return null
  const projectsRoot = join(homeDir, '.claude', 'projects')
  let filePath: string | undefined, fileStat: Stats | null = null
  const tryPick = (p: string): boolean => { const st = safeStat(p); if (!st?.isFile()) return false; filePath = p; fileStat = st; return true }
  if (!preferredSource || !isSafeSessionId(preferredSource) || !tryPick(join(projectsRoot, preferredSource, `${externalSessionId}.jsonl`))) {
    for (const proj of safeReaddir(projectsRoot)) if (tryPick(join(projectsRoot, String(proj.name), `${externalSessionId}.jsonl`))) break
  }
  if (!filePath || !fileStat) return null
  const pickedPath = filePath, pickedStat = fileStat
  return cachedTranscript(`claude:${pickedPath}`, statSig(pickedStat), () => {
    const raw = readBoundedFileText(pickedPath, pickedStat)
    if (!raw) return null
    const messages: DaemonSession['messages'] = [], toolExecutions: DaemonSession['toolExecutions'] = [], thinkingContent: string[] = []
    const execIndex = new Map<string, number>()
    let customTitle = '', firstUser = '', cwd = '', model = '', openId = '', openText = '', openThink = '', openCalls: WireToolCall[] = []
    const flush = (): void => {
      if (!openText && !openThink && openCalls.length === 0) { openId = ''; return }
      messages.push({ role: 'assistant', content: openText, ...(openThink ? { thinking: openThink } : {}), ...(openCalls.length > 0 ? { tool_calls: openCalls } : {}) })
      thinkingContent.push(openThink)
      openId = ''; openText = ''; openThink = ''; openCalls = []
    }
    parseJsonlRecords(raw, p => {
      if (p.isSidechain === true) return
      if (!cwd) cwd = optionalString(p.cwd) ?? ''
      if (p.type === 'custom-title') { customTitle = optionalString(p.customTitle) ?? customTitle; return }
      if (p.type === 'assistant' && isRecord(p.message)) {
        model = optionalString(p.message.model) ?? model
        const msgId = typeof p.message.id === 'string' ? p.message.id : ''
        if (openId && msgId && msgId !== openId) flush()
        openId = msgId || openId
        const content = p.message.content
        if (typeof content === 'string' && content) openText += (openText ? '\n' : '') + content
        else if (Array.isArray(content)) {
          for (const part of content) {
            if (!isRecord(part)) continue
            if (part.type === 'thinking') { const th = optionalString(part.thinking); if (th) openThink += (openThink ? '\n' : '') + th }
            else if (part.type === 'text' && typeof part.text === 'string' && part.text) openText += (openText ? '\n' : '') + part.text
            else if (part.type === 'tool_use') {
              const callId = optionalString(part.id) ?? `cc-${messages.length}-${openCalls.length}`
              const name = optionalString(part.name) ?? 'tool'
              if (!openCalls.some(c => c.id === callId)) openCalls.push({ id: callId, type: 'function', function: { name, arguments: safeJson(part.input ?? {}) } })
              if (!execIndex.has(callId)) {
                execIndex.set(callId, toolExecutions.length)
                toolExecutions.push({ toolCallId: callId, name, inputs: isRecord(part.input) ? part.input : {}, result: '', permitted: true, durationMs: 0 })
              }
            }
          }
        }
      } else if (p.type === 'user' && p.isMeta !== true && isRecord(p.message)) {
        flush()
        const content = p.message.content
        if (typeof content === 'string') {
          const cleaned = cleanClaudeUserText(content)
          if (cleaned) { if (!firstUser) firstUser = cleaned; messages.push({ role: 'user', content: cleaned }) }
        } else if (Array.isArray(content)) {
          const textParts: string[] = []
          for (const part of content) {
            if (!isRecord(part)) continue
            if (part.type === 'tool_result') {
              const rawRes = typeof part.content === 'string' ? part.content
                : Array.isArray(part.content) ? part.content.map(c => (isRecord(c) && typeof c.text === 'string' ? c.text : '')).filter(Boolean).join('\n') : ''
              recordToolOutput(optionalString(part.tool_use_id) ?? '', `cc-res-${messages.length}`, rawRes, part.is_error === true, execIndex, toolExecutions, messages)
            } else if (part.type === 'text' && typeof part.text === 'string') {
              const cleaned = cleanClaudeUserText(part.text)
              if (cleaned) textParts.push(cleaned)
            }
          }
          if (textParts.length > 0) { const joined = textParts.join('\n'); if (!firstUser) firstUser = joined; messages.push({ role: 'user', content: joined }) }
        }
      }
    })
    flush()
    const title = clipText(customTitle || (firstUser ? firstUser.split('\n')[0] ?? firstUser : '') || `Claude Code ${externalSessionId.slice(0, 8)}`, MAX_TITLE_CHARS)
    return finalizeTranscript(title, messages, toolExecutions, thinkingContent, { cwd, model })
  })
}

// ── Codex Discovery & Transcript Import ──────────────────────────────────────

const codexHomeDir = (o: EnvOpts): string => { const v = (o.env ?? process.env).CODEX_HOME?.trim(); return v ? resolve(v) : join(resolveHomeDir(o), '.codex') }
const isCodexBoilerplate = (t: string): boolean => { const s = t.trim(); return !s || CODEX_BOILERPLATE.some(m => s.startsWith(m)) }
const cleanCodexTitle = (raw: string): string => { const i = raw.indexOf('## My request:'); const b = i >= 0 ? raw.slice(i + 14).trim() : raw.trim(); return clipText(b.split('\n')[0] ?? b, MAX_TITLE_CHARS) }
const extractCodexIdFromFilename = (p: string): string | undefined => { const b = basename(p, '.jsonl'); return /([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$/i.exec(b)?.[1] ?? (isSafeSessionId(b) ? b : undefined) }

function collectCodexRolloutFiles(root: string, out: string[], depth = 0): void {
  if (depth > 4) return
  for (const e of safeReaddir(root)) {
    const name = String(e.name), full = join(root, name)
    if (e.isDirectory()) collectCodexRolloutFiles(full, out, depth + 1)
    else if (e.isFile() && name.endsWith('.jsonl')) out.push(full)
  }
}

function queryCodexDb<T>(sqlitePath: string, fn: (db: Database) => T): T | undefined {
  let db: Database | undefined
  try { db = new Database(sqlitePath, { readonly: true }); return fn(db) } catch { return undefined }
  finally { try { db?.close() } catch { /* ignore */ } }
}

function readCodexSqliteThreads(sqlitePath: string): readonly Record<string, unknown>[] {
  const st = safeStat(sqlitePath)
  if (!st?.isFile()) return []
  const wal = safeStat(`${sqlitePath}-wal`)
  return cachedBySig(metaCache, MAX_CACHE, `codexdb:${sqlitePath}`, statSig(st, `:${wal?.mtimeMs ?? 0}:${wal?.size ?? 0}`), () =>
    queryCodexDb(sqlitePath, db =>
      db.query('SELECT id, title, cwd, updated_at, rollout_path, model, reasoning_effort, first_user_message, preview FROM threads WHERE COALESCE(archived, 0) = 0 ORDER BY updated_at DESC LIMIT 200').all() as Record<string, unknown>[],
    ) ?? [],
  )
}

function extractCodexMessageParts(content: unknown): string {
  if (typeof content === 'string') return content.trim()
  if (!Array.isArray(content)) return ''
  return content.map(i => (isRecord(i) ? optionalString(i.text) ?? '' : '')).filter(Boolean).join('\n').trim()
}

function discoverCodexSessions(options: EnvOpts): ExternalImportableSession[] {
  const codexHome = codexHomeDir(options)
  const byId = new Map<string, { readonly updatedMs: number; readonly session: ExternalImportableSession }>()

  for (const row of readCodexSqliteThreads(join(codexHome, 'state_5.sqlite'))) {
    const id = optionalString(row.id)
    if (!id || !isSafeSessionId(id)) continue
    const rolloutPath = optionalString(row.rollout_path) ?? '', rolloutSt = rolloutPath ? safeStat(rolloutPath) : null
    if (rolloutPath && !rolloutSt) continue
    const rawTs = typeof row.updated_at === 'number' ? row.updated_at : 0
    const updatedMs = rawTs > 0 && rawTs < 10_000_000_000 ? rawTs * 1000 : rawTs || Date.now()
    const rawTitle = optionalString(row.title) ?? optionalString(row.first_user_message) ?? `Codex ${id.slice(0, 8)}`
    const rawPreview = optionalString(row.preview) ?? optionalString(row.first_user_message)
    const model = optionalString(row.model), thoughtLevel = optionalString(row.reasoning_effort)
    const turnCount = rolloutPath ? countJsonlMatchingLines('codex', rolloutPath, isCodexRealUserLine, rolloutSt) : undefined
    byId.set(id, {
      updatedMs,
      session: makeSession('codex', 'Codex', id, cleanCodexTitle(rawTitle), optionalString(row.cwd) ?? '', updatedMs, {
        ...(rawPreview ? { preview: cleanCodexTitle(rawPreview) } : {}),
        ...(model ? { model } : {}),
        ...(thoughtLevel ? { thoughtLevel } : {}),
        ...(turnCount ? { turnCount } : {}), ...(rolloutPath ? { source: rolloutPath } : {}),
      }),
    })
  }

  const files: string[] = []
  collectCodexRolloutFiles(join(codexHome, 'sessions'), files)
  for (const filePath of files) {
    const inferredId = extractCodexIdFromFilename(filePath)
    if (inferredId && byId.has(inferredId)) continue
    const st = safeStat(filePath)
    if (!st?.isFile()) continue
    const entry = cachedBySig<{ readonly id: string; readonly updatedMs: number; readonly session: ExternalImportableSession } | null>(
      metaCache, MAX_CACHE, `codex:${filePath}`, statSig(st),
      () => {
        const slice = readHeadAndTail(filePath, MAX_SCAN_SLICE_BYTES, st)
        if (!slice) return null
        let sessionId = inferredId ?? '', cwd = '', firstUser = '', model = '', effort = ''
        parseJsonlRecords(slice.head, p => {
          const payload = isRecord(p.payload) ? p.payload : undefined
          if (!payload) return
          if (p.type === 'session_meta') { sessionId = optionalString(payload.session_id) ?? optionalString(payload.id) ?? sessionId; cwd = optionalString(payload.cwd) ?? cwd }
          else if (p.type === 'turn_context') { model = optionalString(payload.model) ?? model; effort = optionalString(payload.effort) ?? effort; if (!cwd) cwd = optionalString(payload.cwd) ?? '' }
          else if (p.type === 'response_item' && payload.type === 'message' && payload.role === 'user') {
            const text = extractCodexMessageParts(payload.content)
            if (text && !isCodexBoilerplate(text) && !firstUser) firstUser = text
          }
        })
        if (!sessionId || !isSafeSessionId(sessionId) || !firstUser) return null
        const turnCount = countJsonlMatchingLines('codex', filePath, isCodexRealUserLine, st)
        return {
          id: sessionId, updatedMs: st.mtimeMs,
          session: makeSession('codex', 'Codex', sessionId, cleanCodexTitle(firstUser), cwd, st.mtimeMs, {
            preview: firstUser, model, thoughtLevel: effort, ...(turnCount ? { turnCount } : {}), source: filePath,
          }),
        }
      },
    )
    if (entry && !byId.has(entry.id)) byId.set(entry.id, { updatedMs: entry.updatedMs, session: entry.session })
  }
  return [...byId.values()].sort((a, b) => b.updatedMs - a.updatedMs).map(i => i.session)
}

export function loadCodexTranscript(externalSessionId: string, options: EnvOpts & { readonly preferredSource?: string } = {}): ImportedExternalTranscript | null {
  if (!isSafeSessionId(externalSessionId)) return null
  const codexHome = codexHomeDir(options)
  let rolloutPath: string | undefined, rolloutStat: Stats | null = null
  const accept = (rawPath: string | undefined): void => {
    if (rolloutPath || !rawPath) return
    const p = resolve(rawPath)
    if (!p.startsWith(`${codexHome}/`)) return
    const st = safeStat(p)
    if (st?.isFile()) { rolloutPath = p; rolloutStat = st }
  }
  accept(options.preferredSource)
  if (!rolloutPath) {
    const sqlitePath = join(codexHome, 'state_5.sqlite')
    if (safeStat(sqlitePath)?.isFile()) {
      const row = queryCodexDb(sqlitePath, db => db.query('SELECT rollout_path FROM threads WHERE id = ? LIMIT 1').get(externalSessionId) as Record<string, unknown> | null)
      accept(optionalString(row?.rollout_path))
    }
  }
  if (!rolloutPath) {
    const files: string[] = []
    collectCodexRolloutFiles(join(codexHome, 'sessions'), files)
    const matched = files.find(f => basename(f).includes(externalSessionId))
    if (matched) { rolloutPath = matched; rolloutStat = safeStat(matched) }
  }
  if (!rolloutPath || !rolloutStat) return null
  const pickedPath = rolloutPath, pickedStat = rolloutStat
  return cachedTranscript(`codex:${pickedPath}`, statSig(pickedStat), () => {
    const raw = readBoundedFileText(pickedPath, pickedStat)
    if (!raw) return null
    const messages: DaemonSession['messages'] = [], toolExecutions: DaemonSession['toolExecutions'] = [], thinkingContent: string[] = []
    const execIndex = new Map<string, number>()
    let cwd = '', model = '', effort = '', firstUser = '', pendingThinking = ''
    parseJsonlRecords(raw, p => {
      const payload = isRecord(p.payload) ? p.payload : undefined
      if (!payload) return
      if (p.type === 'session_meta') { if (!cwd) cwd = optionalString(payload.cwd) ?? ''; return }
      if (p.type === 'turn_context') { model = optionalString(payload.model) ?? model; effort = optionalString(payload.effort) ?? effort; if (!cwd) cwd = optionalString(payload.cwd) ?? ''; return }
      if (p.type !== 'response_item') return
      const itemType = typeof payload.type === 'string' ? payload.type : ''
      if (itemType === 'reasoning') {
        const summary = Array.isArray(payload.summary)
          ? payload.summary.map(s => (typeof s === 'string' ? s : isRecord(s) && typeof s.text === 'string' ? s.text : '')).filter(Boolean).join('\n') : ''
        if (summary) pendingThinking += (pendingThinking ? '\n' : '') + summary
      } else if (itemType === 'message') {
        const text = extractCodexMessageParts(payload.content)
        if (!text) return
        if (payload.role === 'user') {
          if (isCodexBoilerplate(text)) return
          pendingThinking = ''; if (!firstUser) firstUser = text; messages.push({ role: 'user', content: text })
        } else if (payload.role === 'assistant') {
          messages.push({ role: 'assistant', content: text, ...(pendingThinking ? { thinking: pendingThinking } : {}) })
          thinkingContent.push(pendingThinking); pendingThinking = ''
        }
      } else if (itemType === 'function_call' || itemType === 'custom_tool_call') {
        const callId = optionalString(payload.call_id) ?? `codex-${messages.length}`, name = optionalString(payload.name) ?? 'tool'
        const rawArgs = payload.arguments ?? payload.input ?? '{}', argsStr = typeof rawArgs === 'string' ? rawArgs : safeJson(rawArgs)
        let inputs: Record<string, unknown> = {}
        try { const pa: unknown = typeof rawArgs === 'string' ? JSON.parse(rawArgs) : rawArgs; if (isRecord(pa)) inputs = pa } catch { inputs = { raw: argsStr } }
        messages.push({ role: 'assistant', content: '', ...(pendingThinking ? { thinking: pendingThinking } : {}), tool_calls: [{ id: callId, type: 'function', function: { name, arguments: argsStr } }] })
        thinkingContent.push(pendingThinking); pendingThinking = ''
        execIndex.set(callId, toolExecutions.length)
        toolExecutions.push({ toolCallId: callId, name, inputs, result: '', permitted: true, durationMs: 0 })
      } else if (itemType === 'function_call_output' || itemType === 'custom_tool_call_output') {
        const rawOut = typeof payload.output === 'string' ? payload.output : safeJson(payload.output ?? '', '')
        recordToolOutput(optionalString(payload.call_id) ?? '', `codex-out-${messages.length}`, rawOut, false, execIndex, toolExecutions, messages)
      }
    })
    return finalizeTranscript(firstUser ? cleanCodexTitle(firstUser) : `Codex ${externalSessionId.slice(0, 8)}`, messages, toolExecutions, thinkingContent, { cwd, model, thoughtLevel: effort })
  })
}

// ── Public Entrypoints ───────────────────────────────────────────────────────

/** Discover importable sessions across Antigravity, Claude Code, and Codex (strictly read-only). */
export function discoverImportableExternalSessions(options: DiscoverImportableSessionsOptions = {}): readonly ExternalImportableSession[] {
  const homeDir = resolveHomeDir(options)
  const runtime = (options.runtime ?? 'all').trim().toLowerCase()
  const include = (id: string) => runtime === '' || runtime === 'all' || runtime === id
  const all: ExternalImportableSession[] = [
    ...(include('antigravity') ? discoverAntigravitySessions(homeDir) : []),
    ...(include('claude-code') ? discoverClaudeCodeSessions(homeDir) : []),
    ...(include('codex') ? discoverCodexSessions(options) : []),
  ]
  const targetCwd = options.cwd ? normalizePath(options.cwd) : ''
  const needle = (options.query ?? '').trim().toLowerCase()
  let filtered = all.map(item => options.existingExternalKeys?.has(`${item.runtime_id}:${item.id}`) ? { ...item, already_imported: true } : item)
  if (targetCwd && options.allProjects !== true) {
    const matching = filtered.filter(item => !item.cwd || normalizePath(item.cwd) === targetCwd)
    if (matching.length > 0) filtered = matching
  }
  if (needle) {
    filtered = filtered.filter(item =>
      item.title.toLowerCase().includes(needle) || item.id.toLowerCase().includes(needle) || item.cwd.toLowerCase().includes(needle)
      || item.runtime_name.toLowerCase().includes(needle) || (item.preview?.toLowerCase().includes(needle) ?? false) || (item.model?.toLowerCase().includes(needle) ?? false),
    )
  }
  filtered.sort((a, b) => Date.parse(b.updated_at || '0') - Date.parse(a.updated_at || '0'))
  return filtered.slice(0, Math.max(1, Math.min(200, options.limit ?? 80)))
}

/** Load the full chronological transcript of an external runtime session (strictly read-only). */
export function loadExternalSessionTranscript(options: LoadExternalTranscriptOptions): ImportedExternalTranscript | null {
  const homeDir = resolveHomeDir(options), runtimeId = options.runtimeId.trim().toLowerCase()
  if (runtimeId === 'antigravity') return loadAntigravityTranscript(options.externalSessionId, homeDir, options.source)
  if (runtimeId === 'claude-code') return loadClaudeCodeTranscript(options.externalSessionId, homeDir, options.source)
  if (runtimeId === 'codex') {
    return loadCodexTranscript(options.externalSessionId, { ...(options.env ? { env: options.env } : {}), homeDir, ...(options.source ? { preferredSource: options.source } : {}) })
  }
  return null
}
