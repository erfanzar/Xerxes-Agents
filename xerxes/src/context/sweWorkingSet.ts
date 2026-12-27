// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { safeSlicePrefix } from './failureSalientPreview.js'
import { firstNonEmpty, hasFailureFlag, isRecord } from './shared.js'

const COMPACTION_REF_PREFIX = '[CONTEXT COMPACTION — REFERENCE ONLY]'
const COMPACTION_MARKER = 'xerxes_compaction_summary'
export const SWE_WORKING_SET_OPEN_TAG = '<swe-working-set>'
export const SWE_WORKING_SET_CLOSE_TAG = '</swe-working-set>'
export const DEFAULT_SWE_WORKING_SET_BUDGET_CHARS = 4_000
export const MAX_ACTIVE_FAILURE_COORDINATES = 5
const MAX_TRACKED_FILES = 32
const MAX_TRACKED_VERIFICATIONS = 8

export type SweFileOperation = 'created' | 'edited' | 'patched' | 'moved' | 'deleted'
/** pending: the edit call has no tool result yet, so whether it landed is unknown. */
export type SweFileTouchStatus = 'applied' | 'failed' | 'pending'
export type SweVerificationStatus = 'passed' | 'failed'
export interface SweTouchedFile { readonly path: string; readonly operation: SweFileOperation; readonly status: SweFileTouchStatus; readonly movedFrom?: string; readonly tool?: string }
export interface SweFailureCoordinate { readonly location: string; readonly summary: string; readonly command: string }
export interface SweVerificationEntry { readonly command: string; readonly status: SweVerificationStatus; readonly exitCode?: number; readonly failures: readonly SweFailureCoordinate[] }
export interface SweWorkingSetLedger { readonly files: readonly SweTouchedFile[]; readonly verifications: readonly SweVerificationEntry[]; readonly activeFailures: readonly SweFailureCoordinate[] }
export interface ExtractSweWorkingSetOptions { readonly priorSummary?: string; readonly callContextMessages?: readonly Record<string, unknown>[] }
interface ParsedCall { readonly id: string; readonly name: string; readonly args: Record<string, unknown>; readonly rawArgsText: string }
interface ParsedResult { readonly callId: string; readonly toolName?: string; readonly rawContent: unknown; readonly text: string; readonly failedFlag: boolean }

const SIMPLE_FILE_TOOLS: Readonly<Record<string, { readonly keys: readonly string[]; readonly op: SweFileOperation | 'overwrite' | 'write' }>> = {
  WriteFile: { keys: ['file_path', 'path'], op: 'write' },
  AppendFile: { keys: ['file_path', 'path'], op: 'edited' },
  FileEditTool: { keys: ['file_path', 'path'], op: 'edited' },
  find_and_replace: { keys: ['file_path', 'path'], op: 'edited' },
  NotebookEditTool: { keys: ['notebook_path', 'file_path'], op: 'edited' },
  copy_file: { keys: ['destination'], op: 'overwrite' },
  XlsxWriter: { keys: ['path'], op: 'overwrite' },
  XlsxConvert: { keys: ['output_path'], op: 'overwrite' },
  PdfWriter: { keys: ['path'], op: 'overwrite' },
  PdfEditor: { keys: ['output_path'], op: 'overwrite' },
  DocxWriter: { keys: ['path'], op: 'overwrite' },
  SlidesWriter: { keys: ['path'], op: 'overwrite' },
  OfficeEditor: { keys: ['output_path'], op: 'overwrite' },
  generate_image: { keys: ['output_path'], op: 'created' },
  delete_file: { keys: ['path', 'file_path'], op: 'deleted' },
}
const FILE_MUTATING_TOOLS = new Set([...Object.keys(SIMPLE_FILE_TOOLS), 'move_file', 'git_apply_patch', 'ApplyPatchTool'])
const COMMAND_TOOLS = new Set(['exec_command', 'Bash', 'bash', 'check_command'])
const FAIL_PREFIXES = ['Tool execution failed:', 'Error:', 'ValidationError', 'Permission denied', '[Tool result unavailable'] as const

const VERIFICATION_COMMAND_RE = new RegExp([
  String.raw`\b(?:bun|npm|pnpm|yarn|deno)\s+(?:run\s+(?:--\S+\s+\S+\s+)*)?(?:test(?::\S+)?|check(?::\S+)?|typecheck(?::\S+)?|lint(?::\S+)?|build(?::\S+)?)\b`,
  String.raw`\b(?:pytest|py\.test|vitest|jest|mocha|ava|tap|playwright\s+test|cypress\s+run)\b`,
  String.raw`\bpython3?\s+-m\s+(?:pytest|unittest|mypy|ruff|flake8|pylint)\b`,
  String.raw`\b(?:tsc|tsgo|vue-tsc|svelte-check|pyright|mypy|ruff\s+check|flake8|pylint|eslint|biome\s+(?:check|lint|ci)|oxlint|golangci-lint)\b`,
  String.raw`\b(?:go\s+(?:test|vet|build)|cargo\s+(?:test|nextest|check|clippy|build)|(?:mvn|gradle|gradlew)\s+(?:test|check|compile|build)|dotnet\s+(?:test|build))\b`,
  String.raw`\b(?:ctest|rspec|phpunit|swift\s+test|mix\s+test|zig\s+build(?:\s+test)?|make\s+(?:test|check|build|all)|assertBunOnly)\b`,
].join('|'), 'i')

const OUTPUT_VERIF_RE = /(?:={3,}\s*(?:FAILURES|ERRORS|test session starts|short test summary)\b|\b\d+\s+(?:passed|failed|pass|fail)\b|\bRan\s+\d+\s+tests\b|\berror TS\d+:|\berror\[E\d+\]:|\btest result:\s*(?:ok|FAILED)\b)/i
const FAILURE_OUTPUT_RE = /\b[1-9]\d*\s+(?:failed|fail|errors?)\b|={3,}\s*(?:FAILURES|ERRORS)\s*={3,}|\berror TS\d+:|\berror\[E\d+\]:|(?:^|\n)\s*(?:FAIL|FAILED|✕|✗)\s+\S|Traceback \(most recent call last\):|\b(?:AssertionError|TypeError|SyntaxError|ReferenceError):|\btest result:\s*FAILED\b/iu
const INLINE_DIAG_RES: readonly RegExp[] = [
  /^\s*([^\s():]+\.[A-Za-z0-9]{1,10})\((\d+),\d+\):\s*(error\s+TS\d+:\s*.+)$/u,
  /^\s*([^\s:]+\.[A-Za-z0-9]{1,10}):(\d+):\d+\s*-\s*(error\s+TS\d+:\s*.+)$/u,
]

export const hasSweWorkingSetEntries = (ledger: SweWorkingSetLedger): boolean =>
  ledger.files.length > 0 || ledger.verifications.length > 0 || ledger.activeFailures.length > 0

export function stripSweWorkingSet(text: string): string {
  if (!text || !text.includes(SWE_WORKING_SET_OPEN_TAG)) return text.trim()
  let cur = text
  for (;;) {
    const open = cur.indexOf(SWE_WORKING_SET_OPEN_TAG)
    if (open < 0) break
    const close = cur.indexOf(SWE_WORKING_SET_CLOSE_TAG, open + SWE_WORKING_SET_OPEN_TAG.length)
    if (close < 0) { cur = cur.slice(0, open); break }
    const before = cur.slice(0, open).trimEnd()
    const after = cur.slice(close + SWE_WORKING_SET_CLOSE_TAG.length).trimStart()
    cur = before && after ? `${before}\n\n${after}` : before || after
  }
  return cur.trim()
}

export function parseSweWorkingSet(text: string): SweWorkingSetLedger {
  const b = new LedgerBuilder()
  if (!text || !text.includes(SWE_WORKING_SET_OPEN_TAG)) return b.build()
  let from = 0
  for (;;) {
    const open = text.indexOf(SWE_WORKING_SET_OPEN_TAG, from)
    if (open < 0) break
    const start = open + SWE_WORKING_SET_OPEN_TAG.length
    const close = text.indexOf(SWE_WORKING_SET_CLOSE_TAG, start)
    b.mergeBlock(close < 0 ? text.slice(start) : text.slice(start, close))
    if (close < 0) break
    from = close + SWE_WORKING_SET_CLOSE_TAG.length
  }
  return b.build()
}

export function extractSweWorkingSet(messages: readonly Record<string, unknown>[], options: ExtractSweWorkingSetOptions = {}): SweWorkingSetLedger {
  const b = new LedgerBuilder()
  if (options.priorSummary) b.mergeLedger(parseSweWorkingSet(options.priorSummary))
  const callById = new Map<string, ParsedCall>()
  const procCmds = new Map<string, string>()
  for (const m of options.callContextMessages ?? []) if (isRecord(m)) for (const c of extractCalls(m)) if (c.id) callById.set(c.id, c)

  const resultsById = new Map<string, ParsedResult[]>()
  for (const m of messages) {
    if (!isRecord(m)) continue
    for (const r of extractResults(m)) {
      if (!r.callId) continue
      const list = resultsById.get(r.callId)
      if (list) list.push(r)
      else resultsById.set(r.callId, [r])
    }
  }

  const consumed = new Set<ParsedResult>()
  for (const m of messages) {
    if (!isRecord(m)) continue
    if (typeof m.content === 'string' && m.content.includes(SWE_WORKING_SET_OPEN_TAG)
      && (m[COMPACTION_MARKER] === true || (m.role === 'user' && (m.content.startsWith(COMPACTION_REF_PREFIX) || /^\s*<swe-working-set>\r?\n/u.test(m.content))))) {
      b.mergeLedger(parseSweWorkingSet(m.content))
      continue
    }
    for (const call of extractCalls(m)) {
      if (call.id) callById.set(call.id, call)
      const paired = call.id ? resultsById.get(call.id)?.shift() : undefined
      if (paired) consumed.add(paired)
      b.applyInteraction(call, paired, procCmds)
    }
    for (const res of extractResults(m)) {
      if (consumed.has(res)) continue
      consumed.add(res)
      const known = res.callId ? callById.get(res.callId) : undefined
      if (known) b.applyInteraction(known, res, procCmds)
      else b.applyOrphan(res, procCmds)
    }
  }
  return b.build()
}

export function renderSweWorkingSet(ledger: SweWorkingSetLedger, budgetChars: number = DEFAULT_SWE_WORKING_SET_BUDGET_CHARS): string {
  if (!hasSweWorkingSetEntries(ledger)) return ''
  const maxChars = Math.max(0, Math.trunc(budgetChars))
  const overhead = SWE_WORKING_SET_OPEN_TAG.length + SWE_WORKING_SET_CLOSE_TAG.length + 2
  if (maxChars < overhead + 2) return ''

  let files = [...ledger.files]
  let verifs = [...ledger.verifications]
  let cap = 120
  for (let i = 0; i < 10; i += 1) {
    const cand = `${SWE_WORKING_SET_OPEN_TAG}\n${formatInner(files, verifs, ledger.files.length - files.length, cap)}\n${SWE_WORKING_SET_CLOSE_TAG}`
    if (cand.length <= maxChars) return cand
    if (cap > 56) { cap = Math.max(56, Math.floor(cap * 0.7)); continue }
    const passIdx = verifs.findIndex(e => e.status === 'passed' && verifs.length > 1)
    if (passIdx >= 0) { verifs.splice(passIdx, 1); continue }
    if (files.length > 4) { files = files.slice(-Math.max(4, Math.floor(files.length * 0.65))); continue }
    if (verifs.length > 2) { verifs = verifs.slice(-2); continue }
    if (files.length > 1) { files = files.slice(-1); continue }
    break
  }
  const innerBudget = maxChars - overhead
  if (innerBudget <= 0) return ''
  const clamped = safeSlicePrefix(formatInner(files.slice(-2), verifs.slice(-1), Math.max(0, ledger.files.length - Math.min(2, files.length)), 40), innerBudget).trimEnd()
  return clamped ? `${SWE_WORKING_SET_OPEN_TAG}\n${clamped}\n${SWE_WORKING_SET_CLOSE_TAG}` : ''
}

function formatInner(files: readonly SweTouchedFile[], verifs: readonly SweVerificationEntry[], omitted: number, cap: number): string {
  const lines: string[] = []
  if (files.length) {
    lines.push('Files touched:')
    if (omitted > 0) lines.push(`- ... (+${omitted} earlier file${omitted === 1 ? '' : 's'})`)
    for (const f of files) lines.push(`- ${f.operation === 'moved' && f.movedFrom ? `${f.movedFrom} -> ${f.path}` : f.path} (${f.operation}, ${f.status})`)
  }
  if (verifs.length) {
    lines.push('Verification:')
    let shown = 0
    for (const v of verifs) {
      lines.push(`- [${v.status === 'passed' ? 'PASS' : 'FAIL'}] ${v.command}${v.exitCode !== undefined ? ` (exit ${v.exitCode})` : ''}`)
      if (v.status === 'failed') {
        for (const f of v.failures) {
          if (shown >= MAX_ACTIVE_FAILURE_COORDINATES) break
          lines.push(`  - failure: ${f.location} — ${safeSlicePrefix(singleLine(f.summary), cap)}`)
          shown += 1
        }
      }
    }
  }
  return lines.join('\n')
}

class LedgerBuilder {
  private readonly files = new Map<string, SweTouchedFile>()
  private readonly verifs = new Map<string, SweVerificationEntry>()

  mergeLedger(l: SweWorkingSetLedger): void {
    for (const f of l.files) this.recordFile(f)
    for (const v of l.verifications) this.recordVerif(v)
  }

  mergeBlock(block: string): void {
    let sec: 'none' | 'files' | 'verif' = 'none'
    let curKey: string | undefined
    for (const raw of block.split(/\r?\n/)) {
      const t = raw.trim()
      if (!t) continue
      if (t === 'Files touched:' || t === 'Verification:') { sec = t === 'Files touched:' ? 'files' : 'verif'; curKey = undefined; continue }
      if (sec === 'files' && t.startsWith('- ') && !t.startsWith('- ... (')) {
        const m = /^(.+?)\s+\((created|edited|patched|moved|deleted),\s*(applied|failed|pending)\)$/u.exec(t.slice(2).trim())
        if (!m?.[1] || !m[2] || !m[3]) continue
        const rawPath = m[1].trim()
        const op = m[2] as SweFileOperation
        const status = m[3] as SweFileTouchStatus
        const moved = op === 'moved' && rawPath.includes(' -> ') ? rawPath.split(' -> ', 2) : undefined
        this.recordFile(moved?.[0] && moved[1] ? { path: moved[1].trim(), movedFrom: moved[0].trim(), operation: op, status } : { path: rawPath, operation: op, status })
      } else if (sec === 'verif') {
        if (/^\s{2,}-\s+failure:\s+/u.test(raw) && curKey !== undefined) {
          const ex = this.verifs.get(curKey)
          const fm = ex?.status === 'failed' ? /^-\s+failure:\s+([^\s—]+)\s+—\s+(.+)$/u.exec(t) : null
          if (ex && fm?.[1] && fm[2]) {
            this.verifs.set(curKey, { ...ex, failures: dedupeFailures([...ex.failures, { location: fm[1].trim(), summary: fm[2].trim(), command: ex.command }]).slice(0, MAX_ACTIVE_FAILURE_COORDINATES) })
          }
        } else if (t.startsWith('- [')) {
          const vm = /^-\s+\[(PASS|FAIL)\]\s+(.+?)(?:\s+\(exit\s+(-?\d+)\))?$/u.exec(t)
          if (vm?.[1] && vm[2]) {
            const exitCode = vm[3] !== undefined ? Number(vm[3]) : undefined
            curKey = normalizeVerificationCommand(vm[2].trim())
            this.recordVerif({ command: vm[2].trim(), status: vm[1] === 'PASS' ? 'passed' : 'failed', ...(exitCode !== undefined && Number.isFinite(exitCode) ? { exitCode } : {}), failures: [] })
          }
        }
      }
    }
  }

  applyInteraction(call: ParsedCall, result: ParsedResult | undefined, procCmds: Map<string, string>): void {
    if (FILE_MUTATING_TOOLS.has(call.name)) {
      // Only a result that shows success makes an edit applied; no result yet means pending.
      const status: SweFileTouchStatus = result === undefined ? 'pending' : isFailedExecution(result) ? 'failed' : 'applied'
      for (const t of extractTouches(call, status, result)) this.recordFile(t)
    } else if (COMMAND_TOOLS.has(call.name) && result) {
      this.applyCommand(call.name, extractCommand(call, procCmds), result, procCmds)
    }
  }

  applyOrphan(result: ParsedResult, procCmds: Map<string, string>): void {
    const parsed = tryJsonRecord(unwrapPersisted(result.text))
    if (parsed && Array.isArray(parsed.command)) {
      const parts = parsed.command.filter((p): p is string => typeof p === 'string')
      if (parts.length) { this.applyCommand(result.toolName ?? 'exec_command', parts.join(' '), result, procCmds); return }
    }
    if (result.toolName && COMMAND_TOOLS.has(result.toolName)) this.applyCommand(result.toolName, undefined, result, procCmds)
  }

  private applyCommand(toolName: string, rawCmd: string | undefined, result: ParsedResult, procCmds: Map<string, string>): void {
    const unwrapped = unwrapPersisted(result.text)
    const parsed = tryJsonRecord(unwrapped)
    const procId = firstNonEmpty(parsed?.procId, parsed?.proc_id)
    const fromRes = parsed && Array.isArray(parsed.command) ? parsed.command.filter((p): p is string => typeof p === 'string').join(' ') : undefined
    const effective = (rawCmd || fromRes || '').trim()
    if (procId && effective) procCmds.set(procId, effective)
    if (parsed?.running === true && parsed.exitCode == null && parsed.exit_code == null) return
    if (!(effective ? VERIFICATION_COMMAND_RE.test(effective) : toolName === 'check_command' && OUTPUT_VERIF_RE.test(unwrapped))) return
    const cmdLabel = normalizeVerificationCommand(effective || toolName)
    const out = evaluateOutcome(result, unwrapped, parsed)
    this.recordVerif(out.status === 'passed'
      ? { command: cmdLabel, status: 'passed', exitCode: out.exitCode ?? 0, failures: [] }
      : { command: cmdLabel, status: 'failed', ...(out.exitCode !== undefined ? { exitCode: out.exitCode } : {}), failures: extractFailureCoordinates(out.combined, cmdLabel) })
  }

  private recordFile(t: SweTouchedFile): void {
    const path = normalizePath(t.path, false)
    if (!path) return
    const movedFrom = t.movedFrom ? normalizePath(t.movedFrom, false) : undefined
    if (t.operation === 'moved' && movedFrom && t.status === 'applied') this.files.delete(movedFrom)
    if (!this.files.has(path) && this.files.size >= MAX_TRACKED_FILES) {
      const oldest = this.files.keys().next().value
      if (oldest !== undefined) this.files.delete(oldest)
    }
    this.files.set(path, { path, operation: t.operation, status: t.status, ...(movedFrom ? { movedFrom } : {}), ...(t.tool ? { tool: t.tool } : {}) })
  }

  private recordVerif(e: SweVerificationEntry): void {
    const key = normalizeVerificationCommand(e.command)
    if (!key) return
    if (this.verifs.has(key)) this.verifs.delete(key)
    else if (this.verifs.size >= MAX_TRACKED_VERIFICATIONS) {
      let evict: string | undefined
      for (const [k, v] of this.verifs) if (v.status === 'passed') { evict = k; break }
      evict ??= this.verifs.keys().next().value
      if (evict !== undefined) this.verifs.delete(evict)
    }
    this.verifs.set(key, {
      command: key, status: e.status, ...(e.exitCode !== undefined ? { exitCode: e.exitCode } : {}),
      failures: e.status === 'passed' ? [] : dedupeFailures(e.failures).slice(0, MAX_ACTIVE_FAILURE_COORDINATES),
    })
  }

  build(): SweWorkingSetLedger {
    const files = Object.freeze([...this.files.values()])
    const verifications = Object.freeze([...this.verifs.values()])
    const active: SweFailureCoordinate[] = []
    const seen = new Set<string>()
    for (const v of verifications) {
      if (v.status !== 'failed') continue
      for (const f of v.failures) {
        if (active.length >= MAX_ACTIVE_FAILURE_COORDINATES) break
        const k = `${f.location}\u0000${f.summary}`
        if (!seen.has(k)) { seen.add(k); active.push(f) }
      }
    }
    return Object.freeze({ files, verifications, activeFailures: Object.freeze(active) })
  }
}

function extractCalls(m: Record<string, unknown>): ParsedCall[] {
  const calls: ParsedCall[] = []
  const parse = (raw: unknown) => {
    if (!isRecord(raw)) return
    const fn = isRecord(raw.function) ? raw.function : undefined
    const name = firstNonEmpty(fn?.name, raw.name, raw.tool_name)
    if (!name) return
    const id = firstNonEmpty(raw.id, raw.tool_call_id) ?? ''
    const rawArgs = [fn?.arguments, raw.arguments, raw.input, raw.args].find(v => v !== undefined)
    if (typeof rawArgs === 'string') calls.push({ id, name, args: tryJsonRecord(rawArgs) ?? {}, rawArgsText: rawArgs })
    else if (isRecord(rawArgs)) calls.push({ id, name, args: rawArgs, rawArgsText: safeJsonStr(rawArgs) })
    else calls.push({ id, name, args: {}, rawArgsText: '' })
  }
  if (Array.isArray(m.tool_calls)) for (const raw of m.tool_calls) parse(raw)
  if (Array.isArray(m.content)) for (const p of m.content) if (isRecord(p) && p.type === 'tool_use') parse(p)
  return calls
}

function extractResults(m: Record<string, unknown>): ParsedResult[] {
  const make = (r: Record<string, unknown>, callId: string, err: boolean): ParsedResult => {
    const toolName = firstNonEmpty(r.name, r.tool_name)
    return { callId, ...(toolName ? { toolName } : {}), rawContent: r.content, text: contentAsText(r.content), failedFlag: err || hasFailureFlag(r) }
  }
  if (m.role === 'tool' || m.role === 'error') return [make(m, firstNonEmpty(m.tool_call_id) ?? '', m.role === 'error')]
  if (!Array.isArray(m.content)) return []
  return m.content.filter((p): p is Record<string, unknown> => isRecord(p) && p.type === 'tool_result')
    .map(p => make(p, firstNonEmpty(p.tool_use_id, p.tool_call_id) ?? '', false))
}

function extractTouches(call: ParsedCall, status: SweFileTouchStatus, result: ParsedResult | undefined): SweTouchedFile[] {
  const args = call.args
  const spec = SIMPLE_FILE_TOOLS[call.name]
  if (spec) {
    const path = firstNonEmpty(...spec.keys.map(k => args[k]))
    if (!path) return []
    const resJson = spec.op === 'write' && result ? tryJsonRecord(unwrapPersisted(result.text)) : undefined
    const op: SweFileOperation = spec.op === 'write' ? (resJson?.overwritten === true || resJson?.created === false ? 'edited' : 'created')
      : spec.op === 'overwrite' ? (args.overwrite === true ? 'edited' : 'created') : spec.op
    return [{ path, operation: op, status, tool: call.name }]
  }
  if (call.name === 'move_file') {
    const dest = firstNonEmpty(args.destination, args.to, args.new_path)
    if (!dest) return []
    const src = firstNonEmpty(args.source, args.from, args.old_path)
    return [{ path: dest, operation: 'moved', status, ...(src ? { movedFrom: src } : {}), tool: call.name }]
  }
  if (call.name === 'git_apply_patch') {
    if (args.check_only === true) return []
    const parsed = parsePatchTouches(firstNonEmpty(args.patch_content, args.patch, args.diff) ?? call.rawArgsText, call.name, status)
    const repo = firstNonEmpty(args.repo_path)
    const pre = repo && repo !== '.' ? `${repo.replace(/\/+$/u, '')}/` : ''
    return pre ? parsed.map(e => ({ ...e, path: `${pre}${e.path}`, ...(e.movedFrom ? { movedFrom: `${pre}${e.movedFrom}` } : {}) })) : parsed
  }
  if (call.name === 'ApplyPatchTool') {
    const parsed = parsePatchTouches(firstNonEmpty(args.patch, args.patch_content, args.diff, args.input, args.content) ?? call.rawArgsText, call.name, status)
    if (parsed.length) return parsed
    const single = firstNonEmpty(args.file_path, args.path)
    return single ? [{ path: single, operation: 'patched', status, tool: call.name }] : []
  }
  return []
}

export function parsePatchTouches(patchText: string, toolName: string, status: SweFileTouchStatus): SweTouchedFile[] {
  if (!patchText) return []
  const lines = patchText.split(/\r?\n/)
  const touches: SweTouchedFile[] = []
  const seen = new Set<string>()
  const push = (t: SweTouchedFile) => { const k = `${t.path}\u0000${t.operation}`; if (!seen.has(k)) { seen.add(k); touches.push(t) } }

  for (let i = 0; i < lines.length; i += 1) {
    const m = /^\*\*\*\s+(Add|Delete|Update) File:\s+(.+?)\s*$/u.exec(lines[i] ?? '')
    if (!m?.[1] || !m[2]) continue
    if (m[1] === 'Add') push({ path: m[2], operation: 'created', status, tool: toolName })
    else if (m[1] === 'Delete') push({ path: m[2], operation: 'deleted', status, tool: toolName })
    else {
      const mv = /^\*\*\*\s+Move to:\s+(.+?)\s*$/u.exec(lines[i + 1] ?? '')
      if (mv?.[1]) { push({ path: mv[1], movedFrom: m[2], operation: 'moved', status, tool: toolName }); i += 1 }
      else push({ path: m[2], operation: 'patched', status, tool: toolName })
    }
  }
  if (touches.length) return touches

  const stripHdr = (s: string) => { const u = (s.split('\t', 1)[0]?.trim() ?? '').replace(/^"(.*)"$/u, '$1'); return u === '/dev/null' ? u : u.startsWith('a/') || u.startsWith('b/') ? u.slice(2) : u }
  let oldP: string | undefined
  let renFrom: string | undefined
  for (const line of lines) {
    const rf = /^rename from\s+(.+?)\s*$/u.exec(line)
    if (rf?.[1]) { renFrom = rf[1]; continue }
    const rt = /^rename to\s+(.+?)\s*$/u.exec(line)
    if (rt?.[1]) { push({ path: rt[1], ...(renFrom ? { movedFrom: renFrom } : {}), operation: 'moved', status, tool: toolName }); renFrom = oldP = undefined; continue }
    if (line.startsWith('--- ')) { oldP = stripHdr(line.slice(4)); continue }
    if (line.startsWith('+++ ')) {
      const np = stripHdr(line.slice(4))
      if (oldP === '/dev/null' && np && np !== '/dev/null') push({ path: np, operation: 'created', status, tool: toolName })
      else if (np === '/dev/null' && oldP && oldP !== '/dev/null') push({ path: oldP, operation: 'deleted', status, tool: toolName })
      else if (np && np !== '/dev/null') push({ path: np, operation: 'patched', status, tool: toolName })
      oldP = undefined
    }
  }
  if (touches.length) return touches
  for (const line of lines) { const g = /^diff --git a\/(.+?) b\/(.+?)\s*$/u.exec(line); if (g?.[2]) push({ path: g[2], operation: 'patched', status, tool: toolName }) }
  return touches
}

function extractCommand(call: ParsedCall, procCmds: ReadonlyMap<string, string>): string | undefined {
  if (call.name === 'exec_command') {
    const cmd = firstNonEmpty(call.args.cmd, call.args.command)
    if (!cmd) return undefined
    return [cmd, ...(Array.isArray(call.args.args) ? call.args.args.filter((a): a is string => typeof a === 'string') : [])].join(' ').trim()
  }
  if (call.name === 'Bash' || call.name === 'bash') return firstNonEmpty(call.args.command, call.args.cmd)
  if (call.name === 'check_command') { const id = firstNonEmpty(call.args.proc_id, call.args.procId); return id ? procCmds.get(id) : undefined }
  return undefined
}

function evaluateOutcome(result: ParsedResult, unwrapped: string, parsed: Record<string, unknown> | undefined): { readonly status: SweVerificationStatus; readonly exitCode?: number; readonly combined: string } {
  if (parsed) {
    const exit = typeof parsed.exitCode === 'number' ? parsed.exitCode : typeof parsed.exit_code === 'number' ? parsed.exit_code : undefined
    const combined = [typeof parsed.stderr === 'string' ? parsed.stderr : '', typeof parsed.stdout === 'string' ? parsed.stdout : ''].filter(Boolean).join('\n') || unwrapped
    if (exit !== undefined && Number.isFinite(exit)) return { status: exit === 0 && !result.failedFlag ? 'passed' : 'failed', exitCode: Math.trunc(exit), combined }
    if (hasFailureFlag(parsed) || result.failedFlag) return { status: 'failed', combined }
  }
  const m = /(?:"exitCode"\s*:\s*(-?\d+)|"exit_code"\s*:\s*(-?\d+)|\bexit\s+(?:code|status)\s*[:=]?\s*(-?\d+)|\bexit\s*[:=]\s*(-?\d+)|\bexited with (?:code|status)\s+(-?\d+))/i.exec(unwrapped)
  const exit = m ? Number(m[1] ?? m[2] ?? m[3] ?? m[4] ?? m[5]) : undefined
  if (exit !== undefined && Number.isFinite(exit)) return { status: exit === 0 && !result.failedFlag ? 'passed' : 'failed', exitCode: Math.trunc(exit), combined: unwrapped }
  return { status: result.failedFlag || FAILURE_OUTPUT_RE.test(unwrapped) ? 'failed' : 'passed', combined: unwrapped }
}

function scanMatch(lines: readonly string[], from: number, to: number, step: 1 | -1, re: RegExp): RegExpExecArray | undefined {
  for (let i = from; step > 0 ? i <= to : i >= to; i += step) { const m = re.exec(lines[i] ?? ''); if (m) return m }
  return undefined
}

export function extractFailureCoordinates(output: string, command: string): SweFailureCoordinate[] {
  if (!output) return []
  const lines = output.split(/\r?\n/)
  const found: SweFailureCoordinate[] = []
  const seen = new Set<string>()
  const add = (rawPath: string, lineNum: string | number, rawSummary: string) => {
    if (found.length >= MAX_ACTIVE_FAILURE_COORDINATES) return
    const path = normalizePath(rawPath, true)
    if (!path || isInternalPath(path)) return
    const n = typeof lineNum === 'number' ? lineNum : Number(lineNum)
    const location = Number.isSafeInteger(n) && n > 0 ? `${path}:${n}` : path
    const summary = safeSlicePrefix(singleLine(rawSummary).replace(/^[-–—:\s]+/u, '').trim(), 140)
    if (!summary || seen.has(location)) return
    seen.add(location); found.push({ location, summary, command })
  }

  for (let i = 0; i < lines.length && found.length < MAX_ACTIVE_FAILURE_COORDINATES; i += 1) {
    const line = lines[i] ?? ''
    const inline = INLINE_DIAG_RES[0]!.exec(line) ?? INLINE_DIAG_RES[1]!.exec(line)
    if (inline?.[1] && inline[2] && inline[3]) { add(inline[1], inline[2], inline[3]); continue }
    const rust = /^\s*(error(?:\[E\d+\])?:\s*.+)$/u.exec(line)
    if (rust?.[1]) { const a = scanMatch(lines, i + 1, Math.min(lines.length - 1, i + 3), 1, /^\s*-->\s*([^\s:]+\.rs):(\d+):\d+/u); if (a?.[1] && a[2]) add(a[1], a[2], rust[1]) }
  }
  for (let i = 0; i < lines.length && found.length < MAX_ACTIVE_FAILURE_COORDINATES; i += 1) {
    const hl = /^\s*(?:Uncaught\s+)?((?:AssertionError|TypeError|SyntaxError|ReferenceError|RangeError|Error|[A-Z][A-Za-z0-9_]*(?:Error|Exception)):\s*.+)$/u.exec(lines[i] ?? '')
    if (!hl?.[1]) continue
    for (let j = i + 1; j < Math.min(lines.length, i + 10); j += 1) { const fr = parseStackFrame(lines[j] ?? ''); if (fr) { add(fr.path, fr.line, hl[1]); break } }
  }
  for (let i = 0; i < lines.length && found.length < MAX_ACTIVE_FAILURE_COORDINATES; i += 1) {
    const line = lines[i] ?? ''
    const pt = /^E\s{2,}(.+)$/u.exec(line)
    if (pt?.[1]) {
      const loc = scanMatch(lines, i + 1, Math.min(lines.length - 1, i + 6), 1, /^\s*([^\s:]+\.py):(\d+):/u) ?? scanMatch(lines, i - 1, Math.max(0, i - 8), -1, /^\s*([^\s:]+\.py):(\d+):/u)
      if (loc?.[1] && loc[2]) add(loc[1], loc[2], pt[1])
      continue
    }
    const pe = /^\s*([A-Z][A-Za-z0-9_]*(?:Error|Exception):\s*.+)$/u.exec(line)
    if (pe?.[1]) {
      for (let j = i - 1; j >= Math.max(0, i - 12); j -= 1) {
        const pf = /^\s*File "([^"]+)", line (\d+)\b/u.exec(lines[j] ?? '')
        if (pf?.[1] && pf[2] && !isInternalPath(pf[1])) { add(pf[1], pf[2], pe[1]); break }
      }
    }
  }
  for (let i = 0; i < lines.length && found.length < MAX_ACTIVE_FAILURE_COORDINATES; i += 1) {
    const g = /^\s*([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,10}):(\d+)(?::\d+)?:\s*(?!in\s+\S+$)(.+)$/u.exec(lines[i] ?? '')
    const msg = g?.[3]?.trim()
    if (g?.[1] && g[2] && msg && !/^\d+$/.test(msg)) add(g[1], g[2], msg)
  }
  if (!found.length) {
    for (let i = 0; i < lines.length && found.length < MAX_ACTIVE_FAILURE_COORDINATES; i += 1) {
      const fr = parseStackFrame(lines[i] ?? '')
      if (!fr) continue
      let near: string | undefined
      for (let d = -3; d <= 3; d += 1) {
        if (!d) continue
        const c = (lines[i + d] ?? '').trim()
        if (c && /(?:Error|FAIL|FAILED|✕|✗|panic:)/u.test(c)) { near = c; break }
      }
      add(fr.path, fr.line, near ?? 'test/diagnostic failure')
    }
  }
  if (!found.length) {
    for (const line of lines) {
      if (found.length >= MAX_ACTIVE_FAILURE_COORDINATES) break
      const ps = /^\s*FAILED\s+([^\s:]+)(?:::(\S+))?(?:\s+-\s+(.+))?$/u.exec(line)
      if (ps?.[1]) { add(ps[1], 1, `${ps[2] ? `${ps[2]}: ` : ''}${ps[3] ?? 'test failed'}`); continue }
      const jf = /^\s*FAIL\s+([^\s]+\.[A-Za-z0-9]{1,10})\b(.*)$/u.exec(line)
      if (jf?.[1]) add(jf[1], 1, jf[2]?.trim() || 'test suite failed')
    }
  }
  return found
}

function parseStackFrame(line: string): { readonly path: string; readonly line: number } | undefined {
  const m = /(?:^|[\s(])([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,10}):(\d+):\d+\)?/u.exec(line)
  const clean = m?.[1] ? normalizePath(m[1], true) : ''
  const n = m?.[2] ? Number(m[2]) : 0
  return clean && !isInternalPath(clean) && Number.isSafeInteger(n) && n > 0 ? { path: clean, line: n } : undefined
}

function isFailedExecution(result: ParsedResult): boolean {
  if (result.failedFlag) return true
  const u = unwrapPersisted(result.text).trimStart()
  if (FAIL_PREFIXES.some(p => u.startsWith(p))) return true
  const p = tryJsonRecord(u)
  return Boolean(p && (hasFailureFlag(p) || p.applied === false || p.success === false || (typeof p.error === 'string' && p.error.trim().length > 0)))
}

function unwrapPersisted(text: string): string {
  const t = text.trim()
  if (!t.startsWith('<persisted-output')) return text
  const nl = t.indexOf('\n')
  const close = t.lastIndexOf('</persisted-output>')
  return nl < 0 || close <= nl ? text : t.slice(nl + 1, close).trimEnd().replace(/\nThe full output (?:is on disk at the path above[^\n]*|was not retained\.)\s*$/u, '').trimEnd()
}

export function normalizeVerificationCommand(command: string): string {
  return command.trim().replace(/\s+/g, ' ').split(' ').map((t, i) => (i > 0 && t.startsWith('./') && t.length > 2 ? t.slice(2) : t)).join(' ')
}

function normalizePath(raw: string, diagnostic: boolean): string {
  let c = diagnostic ? raw.trim().replace(/^['"(`]+|['")`:]+$/gu, '') : raw.trim().replace(/^['"]|['"]$/gu, '')
  if (diagnostic && c.startsWith('file://')) c = c.slice(7)
  else if (!diagnostic && !c.startsWith('/')) c = c.replace(/\\/gu, '/')
  while (c.startsWith('./')) c = c.slice(2)
  return c
}

const isInternalPath = (p: string): boolean =>
  p.startsWith('node:') || p.startsWith('bun:') || p.startsWith('internal/') || p.includes('/node_modules/') || p.startsWith('node_modules/') || p === '<anonymous>'
const singleLine = (s: string): string => s.replace(/[\r\n\t]+/gu, ' ').replace(/\s+/gu, ' ').trim()
const safeJsonStr = (v: unknown): string => { try { return JSON.stringify(v) ?? '' } catch { return '' } }
const tryJsonRecord = (t: string): Record<string, unknown> | undefined => {
  const s = t.trim()
  if (!s.startsWith('{')) return undefined
  try { const p: unknown = JSON.parse(s); return isRecord(p) ? p : undefined } catch { return undefined }
}
const contentAsText = (c: unknown): string =>
  typeof c === 'string' ? c : c == null ? '' : Array.isArray(c) ? c.map(contentAsText).join('\n') : isRecord(c) ? (typeof c.text === 'string' ? c.text : safeJsonStr(c)) : String(c)

function dedupeFailures(items: readonly SweFailureCoordinate[]): SweFailureCoordinate[] {
  const seen = new Set<string>()
  const out: SweFailureCoordinate[] = []
  for (const item of items) { const k = `${item.location}\u0000${item.summary}`; if (!seen.has(k)) { seen.add(k); out.push(item) } }
  return out
}
