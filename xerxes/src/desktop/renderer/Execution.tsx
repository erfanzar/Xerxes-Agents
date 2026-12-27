// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { memo, useMemo, useState, type ReactElement } from 'react'
import { parseToolArgs } from '../../client/toolFormat.js'
import { isPlainObject } from '../../client/wireSchema.js'
import type { ToolContentBlock, ToolItem } from './types.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { OutputViewer, readableOutput } from './OutputViewer.js'
import { Icon, type IconName } from './Icon.js'
import { StructuredResult, structuredOutput } from './StructuredResult.js'
import { CopyButton } from './CopyButton.js'
import { FileToolRow, fileToolOf, fileToolStats } from './FileToolRow.js'
import { ToolImages } from './ImageView.js'
import { chatImageTypeOf } from '../chatMediaShared.js'
import { ArtifactCard, artifactOfTool } from './ArtifactCard.js'
import { SwarmToolCard, isSwarmToolName, swarmPreviewOf } from './SwarmToolCard.js'
import { commandGist } from './commandGist.js'
import { localMachineLabel } from './runModeView.js'

function parseRecord(text: string | undefined): Record<string, unknown> | null {
  if (typeof text !== 'string' || !text) return null
  try { const v: unknown = JSON.parse(text); return isPlainObject(v) ? v : null }
  catch { return null }
}

const AGY_COMMAND_ENVELOPE_RE = /^(?:Created At:[^\n]*\r?\n)?(?:Completed At:[^\n]*\r?\n)?Command exited with code (-?\d+)\.?(?:\r?\n+(?:Command output:\r?\n?)?|$)/i

export function stripAgyCommandEnvelope(raw: string): { readonly stripped: boolean; readonly text: string; readonly exitCode: number | null } {
  const m = AGY_COMMAND_ENVELOPE_RE.exec(raw)
  if (!m) return { stripped: false, text: raw, exitCode: null }
  const code = Number(m[1])
  return { stripped: true, text: raw.slice(m[0].length), exitCode: Number.isFinite(code) ? code : null }
}

const exitCodeOf = (o: Record<string, unknown> | null): number | null =>
  typeof o?.exitCode === 'number' ? o.exitCode : typeof o?.exit_code === 'number' ? o.exit_code : null

// What the boundary tells the cloud model in place of a file the person keeps from it (`sensitiveRefusal`, `DataBoundary`).
const KEPT_RE = /The person keeps (.+?) on this computer, so you do not get |would expose private data \((.+?)\) to a cloud model|references a private path \((.+?)\) and this agent runs on a cloud model/
/** The file or files a step did not get because the person keeps them on this computer; empty for a result without a name. */
export function keptOnComputer(item: ToolItem): string | undefined {
  const kept = item.state === 'failed' ? KEPT_RE.exec(item.error || item.output) : null
  if (!kept) return undefined
  const names = kept[1] ?? kept[2] ?? kept[3] ?? ''
  return names === 'this result' ? '' : names.replace(/[“”]/g, '')
}
/** A step the person said no to went as they asked, so it is not a failure. */
export const toolState = (item: ToolItem): 'working' | 'done' | 'failed' => (toolHasFailed(item) ? 'failed' : item.state === 'failed' ? 'done' : item.state)

const failureByItem = new WeakMap<ToolItem, boolean>()
export function toolHasFailed(item: ToolItem): boolean {
  if (item.state === 'failed') return keptOnComputer(item) === undefined
  const cached = failureByItem.get(item)
  if (cached !== undefined) return cached
  const parsed = parseRecord(item.output)
  let exitCode = exitCodeOf(parsed)
  if (exitCode === null) {
    const rawText = typeof parsed?.output === 'string' ? parsed.output : item.output
    if (rawText) exitCode = stripAgyCommandEnvelope(rawText).exitCode
  }
  const failed = exitCode !== null && exitCode !== 0
  failureByItem.set(item, failed)
  return failed
}

const shellArg = (v: string): string => (/^[a-zA-Z0-9_./:=,+-]+$/.test(v) ? v : `'${v.replaceAll("'", "'\\''")}'`)

export function executionView(item: ToolItem) {
  const parsedInput = parseToolArgs(item.input)
  const input = Object.keys(parsedInput).length > 0 ? parsedInput : null
  const output = parseRecord(item.output)
  const parts = Array.isArray(output?.command) ? output.command : input && typeof input.cmd === 'string' && Array.isArray(input.args) ? [input.cmd, ...input.args] : null
  const command = parts?.every((p): p is string => typeof p === 'string')
    ? parts.map(shellArg).join(' ')
    : (['cmd', 'command', 'CommandLine', 'script'].map(k => input?.[k]).find((v): v is string => typeof v === 'string') ?? null)
  const summary = typeof input?.toolSummary === 'string' && input.toolSummary.trim() ? input.toolSummary.trim() : null
  const rawExit = exitCodeOf(output)
  let stdout: string | null = null, envExit: number | null = null
  if (typeof output?.stdout === 'string') {
    const u = stripAgyCommandEnvelope(output.stdout)
    stdout = u.stripped ? u.text : output.stdout; envExit = u.exitCode
  } else if (typeof output?.output === 'string') {
    const u = stripAgyCommandEnvelope(output.output)
    if (command !== null || rawExit !== null || u.stripped) { stdout = u.stripped ? u.text : output.output; envExit = u.exitCode }
  } else if (!output && typeof item.output === 'string' && item.output) {
    const u = stripAgyCommandEnvelope(item.output)
    if (u.stripped) { stdout = u.text; envExit = u.exitCode }
  }
  return { command, summary, stdout, stderr: typeof output?.stderr === 'string' ? output.stderr : null, exitCode: rawExit ?? envExit, cwd: typeof output?.cwd === 'string' ? output.cwd : null }
}

export type SemanticToolCategory = 'swarm' | 'shell' | 'file' | 'search' | 'web' | 'skill' | 'mcp' | 'memory' | 'schedule' | 'monitor' | 'agent' | 'plan' | 'other'

export interface SemanticToolSummary {
  readonly category: SemanticToolCategory; readonly icon: IconName; readonly badge: string; readonly target: string
  readonly scope?: string; readonly metaPill?: string; readonly metaTone?: 'neutral' | 'ok' | 'failed' | 'working' | 'accent'
  readonly command?: string; readonly exitCode?: number | null
}

const normalizedTail = (raw: string | undefined): string =>
  (typeof raw === 'string' ? raw.split(/[.:/]/).pop() ?? raw : '').trim().replace(/Tool$/i, '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[\s-]+/g, '_').toLowerCase()
const clipText = (text: string, max = 88): string => { const f = text.replace(/\s+/g, ' ').trim(); return f.length > max ? `${f.slice(0, max - 1)}…` : f }
const looksJson = (v: string): boolean => { const t = v.trim(); return (t.startsWith('{') && t.endsWith('}')) || (t.startsWith('[') && t.endsWith(']')) || t.startsWith('{"') }
const cleanArg = (raw: string | undefined): string => { const t = typeof raw === 'string' ? raw.trim() : ''; return !t || t === '{}' || t === '[]' || looksJson(t) ? '' : clipText(t, 88) }
const basenameOf = (p: string): string => { const c = p.replace(/[\\/]+$/, ''); return c.split(/[\\/]/).pop() || c }
const pickStr = (args: Record<string, unknown>, ...keys: readonly string[]): string => {
  for (const k of keys) { const v = args[k]; if (typeof v === 'string' && v.trim()) return v.trim() }
  return ''
}
const formatUrlTarget = (raw: string): string => {
  const t = raw.trim()
  if (!t) return ''
  try { const u = new URL(t); return clipText(`${u.hostname}${u.pathname && u.pathname !== '/' ? u.pathname : ''}`, 64) }
  catch { return clipText(t, 64) }
}
const humanLabel = (raw: string): string => {
  const s = raw.replace(/Tool$/i, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_.-]+/g, ' ').replace(/\s+/g, ' ').trim()
  return s ? s[0]!.toUpperCase() + s.slice(1) : 'Tool'
}
function parseMcpId(raw: string): { readonly server: string; readonly tool: string } | null {
  const t = raw.trim()
  const m = /^mcp__([^_]+(?:_[^_]+)*)__(.+)$/i.exec(t) ?? /^mcp[.:/]([^.:/]+)[.:/](.+)$/i.exec(t)
  if (m) return { server: m[1]!, tool: humanLabel(m[2]!) }
  const s = /^mcp[.:/_-](.+)$/i.exec(t)
  return s ? { server: 'mcp', tool: humanLabel(s[1]!) } : null
}

function countOutputMatches(output: string | undefined, unit: 'match' | 'file' | 'item' | 'result'): string | undefined {
  const trimmed = typeof output === 'string' ? output.trim() : ''
  if (!trimmed) return undefined
  const plural = (n: number): string => (n === 1 ? `1 ${unit}` : unit === 'match' ? `${n} matches` : `${n} ${unit}s`)
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    try {
      const p: unknown = JSON.parse(trimmed)
      if (Array.isArray(p)) return plural(p.length)
      if (isPlainObject(p)) {
        for (const k of ['matches', 'files', 'results', 'entries', 'items', 'symbols', 'locations']) if (Array.isArray(p[k])) return plural((p[k] as unknown[]).length)
        for (const k of ['total', 'count', 'matchCount', 'totalMatches', 'total_matches']) if (typeof p[k] === 'number' && Number.isFinite(p[k])) return plural(p[k] as number)
      }
    } catch { /* line count fallback */ }
  }
  if (/^(no matches|0 matches|no files|nothing found|empty)/i.test(trimmed)) return plural(0)
  const exp = /\b(\d+)\s+(match(?:es)?|files?|results?|entries|items?)\b/i.exec(trimmed)
  if (exp && trimmed.split('\n').length <= 2) return plural(Number(exp[1]))
  return plural(trimmed.split('\n').map(l => l.trim()).filter(l => l.length > 0 && !/^(?:\.\.\.|\[(?:Grep|Glob|ListDir|Search)|Showing |Truncated )/i.test(l)).length)
}

const PREFERRED_ARG_KEYS = ['title', 'toolSummary', 'name', 'skill', 'file_path', 'path', 'Path', 'query', 'Query', 'pattern', 'Pattern', 'url', 'command', 'cmd', 'CommandLine', 'target', 'id', 'key', 'topic', 'action', 'message', 'text'] as const
function firstReadableArg(args: Record<string, unknown>, fallback: string): string {
  const read = (v: unknown): string => (typeof v === 'string' && v.trim() && !looksJson(v) ? clipText(v, 76) : typeof v === 'number' || typeof v === 'boolean' ? String(v) : '')
  for (const k of PREFERRED_ARG_KEYS) { const r = read(args[k]); if (r) return r }
  for (const v of Object.values(args)) { const r = read(v); if (r) return r }
  return cleanArg(fallback)
}

export function classifyToolItem(item: ToolItem, fallbackLabel?: string): SemanticToolSummary {
  const rawName = item.name || item.verb || ''
  const tail = normalizedTail(rawName)
  const args = parseToolArgs(item.input)
  const kept = keptOnComputer(item)
  if (kept !== undefined) return { category: 'file', icon: 'shield', badge: `Kept on ${localMachineLabel()}`, target: clipText(kept) }
  const failed = toolHasFailed(item)
  const countIf = (unit: 'match' | 'file' | 'item' | 'result') => {
    const c = item.state === 'done' && !failed ? countOutputMatches(item.output, unit) : undefined
    return c ? { metaPill: c, metaTone: 'neutral' as const } : {}
  }

  if (isSwarmToolName(rawName)) {
    const p = swarmPreviewOf(item)
    return { category: 'swarm', icon: 'tree', badge: p.verb, target: p.target, ...(failed ? { metaPill: 'failed', metaTone: 'failed' as const } : {}) }
  }
  const ft = fileToolOf(item)
  if (ft) {
    const badge = ft.kind === 'read' ? 'Read' : ft.kind === 'edit' ? (ft.wholeFile ? 'Rewrite' : 'Edit') : ft.kind === 'write' ? (ft.append ? 'Append' : 'Write') : ft.kind === 'patch' ? 'Patch' : 'Outline'
    const stats = !failed && item.state !== 'working' ? fileToolStats(item) : null
    return { category: 'file', icon: ft.kind === 'read' ? 'file' : ft.kind === 'outline' ? 'listBullets' : 'changes', badge, target: basenameOf(ft.path), ...(stats ? { metaPill: `+${stats.adds}${stats.dels > 0 ? ` −${stats.dels}` : ''}`, metaTone: 'ok' as const } : {}) }
  }
  const view = executionView(item)
  if (/^(exec_?command|check_?command|kill_?command|list_?commands|bash|shell|run_?command|terminal|pty_\w+|read_?terminal_?output)$/.test(tail) || Boolean(view.command)) {
    const cmd = view.command || pickStr(args, 'command', 'cmd', 'CommandLine', 'script') || cleanArg(item.arg)
    return {
      category: 'shell', icon: 'terminal', badge: view.summary || fallbackLabel || 'Shell',
      target: cmd || (tail === 'list_commands' ? 'active commands' : 'command'),
      ...(view.cwd ? { scope: basenameOf(view.cwd) } : {}),
      ...(view.exitCode !== null ? { metaPill: `exit ${view.exitCode}`, metaTone: (view.exitCode === 0 ? 'ok' : 'failed') as 'ok' | 'failed' } : {}),
      ...(cmd ? { command: cmd } : {}), exitCode: view.exitCode,
    }
  }
  const mcp = parseMcpId(rawName)
  if (mcp || tail === 'mcp') {
    const toolLabel = mcp?.tool || pickStr(args, 'tool') || 'call'
    const argTarget = firstReadableArg(args, item.arg)
    return { category: 'mcp', icon: 'code', badge: 'MCP', target: argTarget ? `${toolLabel} · ${argTarget}` : toolLabel, scope: mcp?.server || pickStr(args, 'server') || 'server' }
  }
  if (/^(grep|grep_search|ripgrep|rg|search|search_history|find_by_name|tool_search)$/.test(tail)) {
    const scope = pickStr(args, 'path', 'Path', 'directory', 'Directory', 'dir', 'include', 'glob')
    return { category: 'search', icon: 'search', badge: tail === 'search_history' ? 'History' : 'Search', target: pickStr(args, 'pattern', 'Pattern', 'query', 'Query', 'regex', 'text') || cleanArg(item.arg) || 'workspace', ...(scope ? { scope } : {}), ...countIf('match') }
  }
  if (/^(glob|find|find_files)$/.test(tail)) {
    const scope = pickStr(args, 'path', 'Path', 'directory', 'Directory', 'cwd')
    return { category: 'search', icon: 'folder', badge: 'Find files', target: pickStr(args, 'pattern', 'Pattern', 'glob', 'query', 'Query') || cleanArg(item.arg) || '*', ...(scope ? { scope } : {}), ...countIf('file') }
  }
  if (/^(list_dir|listdir|ls)$/.test(tail)) {
    return { category: 'search', icon: 'folder', badge: 'List', target: pickStr(args, 'path', 'Path', 'directory', 'Directory', 'dir') || cleanArg(item.arg) || '.', ...countIf('item') }
  }
  if (/^(lsp|code_intel)$/.test(tail)) {
    const op = pickStr(args, 'operation', 'action', 'method'), file = pickStr(args, 'file_path', 'path', 'Path'), sym = pickStr(args, 'symbol', 'query', 'Query')
    const line = typeof args.line === 'number' ? `:${args.line}` : ''
    return { category: 'search', icon: 'code', badge: 'LSP', target: [op, sym || (file ? `${basenameOf(file)}${line}` : '')].filter(Boolean).join(' ') || cleanArg(item.arg) || 'inspect', ...(file && sym ? { scope: basenameOf(file) } : {}), ...countIf('result') }
  }
  if (/^(web_search|search_web|google_search|duck_duck_go_search|duckduckgosearch)$/.test(tail)) {
    const domain = pickStr(args, 'domain')
    return { category: 'web', icon: 'cloud', badge: 'Web search', target: pickStr(args, 'query', 'Query', 'q') || cleanArg(item.arg) || 'search', ...(domain ? { scope: domain } : {}), ...countIf('result') }
  }
  if (/^(web_fetch|read_url_content|web_scraper|url_analyzer|rss_reader|api_client)$/.test(tail)) {
    const method = pickStr(args, 'method').toUpperCase()
    return { category: 'web', icon: 'cloud', badge: tail === 'api_client' ? 'API' : 'Web fetch', target: formatUrlTarget(pickStr(args, 'url', 'Url', 'endpoint') || cleanArg(item.arg)) || 'request', ...(method ? { scope: method } : {}) }
  }
  if (/^(browser|computer_use)/.test(tail)) {
    const action = tail === 'computer_use' ? pickStr(args, 'action') : tail.replace(/^browser_?/, '').replace(/_/g, ' ') || pickStr(args, 'action')
    const raw = pickStr(args, 'url', 'endpoint', 'selector', 'text')
    const fmt = raw.startsWith('http') || raw.startsWith('ws') ? formatUrlTarget(raw) : clipText(raw, 56)
    return { category: 'web', icon: 'laptop', badge: 'Browser', target: [action, fmt].filter(Boolean).join(' · ') || cleanArg(item.arg) || 'session' }
  }
  if (/^(skill|skill_manage|use_skill|load_skill|read_skill|run_skill)$/.test(tail)) {
    const sn = pickStr(args, 'skill', 'name', 'skill_name') || cleanArg(item.arg), action = pickStr(args, 'action')
    return { category: 'skill', icon: 'spark', badge: 'Skill', target: sn || action || 'skill', ...(action && sn ? { scope: action } : {}) }
  }
  if (/^(memory|save_memory|recall_memory|workspace_memory|lesson_|reflection_)/.test(tail)) {
    return { category: 'memory', icon: 'brain', badge: 'Memory', target: pickStr(args, 'query', 'topic', 'title', 'key', 'action') || cleanArg(item.arg) || humanLabel(tail) }
  }
  if (/^(schedule|manage_schedule|list_schedules|cron|timer)/.test(tail)) {
    const cron = pickStr(args, 'cron', 'cron_expression', 'CronExpression')
    const dur = typeof args.duration_seconds === 'number' ? args.duration_seconds : typeof args.DurationSeconds === 'number' ? args.DurationSeconds : null
    const timing = cron || (dur !== null ? `in ${dur}s` : ''), name = pickStr(args, 'name', 'prompt', 'Prompt', 'action')
    return { category: 'schedule', icon: 'clock', badge: 'Schedule', target: timing && name ? `${timing} · ${clipText(name, 48)}` : timing || clipText(name, 64) || cleanArg(item.arg) || 'schedules' }
  }
  if (/^(monitor_|list_monitors|stop_monitor|list_monitor_sources)/.test(tail)) {
    return { category: 'monitor', icon: 'eye', badge: 'Monitor', target: pickStr(args, 'file_path', 'path', 'source', 'match', 'terminal_id', 'monitor_id') || cleanArg(item.arg) || humanLabel(tail) }
  }
  if (/^(agent|spawn_agents|send_message|await_agents|peek_agent|check_agent_messages|workflow|handoff|task_)/.test(tail)) {
    return { category: 'agent', icon: tail === 'workflow' ? 'lightning' : 'agents', badge: tail === 'workflow' ? 'Workflow' : humanLabel(fallbackLabel || tail), target: pickStr(args, 'name', 'agent', 'title', 'description') || cleanArg(item.arg) }
  }
  if (/^(todo_write|plan|enter_plan_mode|exit_plan_mode)$/.test(tail)) {
    return { category: 'plan', icon: 'plan', badge: 'Plan', target: pickStr(args, 'title') || cleanArg(item.arg) || humanLabel(tail) }
  }
  return { category: 'other', icon: 'tools', badge: fallbackLabel || humanLabel(rawName), target: item.title?.trim() || firstReadableArg(args, item.arg) }
}

export function ToolCallsSection({ items, label = 'Tool calls' }: { items: readonly ToolItem[]; label?: string }): ReactElement {
  const [opened, setOpened] = useState(false)
  const runningItems = useMemo(() => items.filter(i => i.state === 'working'), [items])
  const failed = useMemo(() => items.filter(toolHasFailed).length, [items])
  const diffTotals = useMemo(() => {
    let adds = 0, dels = 0
    for (const item of items) {
      if (toolHasFailed(item)) continue
      const s = fileToolStats(item)
      if (s) { adds += s.adds; dels += s.dels }
    }
    return { adds, dels }
  }, [items])

  return (
    <div className="toolcalls-wrap">
      <details className="toolcalls" open={opened} onToggle={e => setOpened(e.currentTarget.open)}>
        <summary>
          <span className="toolcalls__chev" aria-hidden="true"><Icon name="chevron" size={12} /></span>
          <span className="toolcalls__title">{label}</span>
          <span className="toolcalls__count">{items.length}</span>
          {(diffTotals.adds > 0 || diffTotals.dels > 0) && (
            <span className="toolcalls__diff"><span className="add">+{diffTotals.adds}</span>{diffTotals.dels > 0 && <span className="del">−{diffTotals.dels}</span>}</span>
          )}
          {runningItems.length > 0 && <span className="toolcalls__tone" data-tone="working">{runningItems.length} running</span>}
          {failed > 0 && <span className="toolcalls__tone" data-tone="failed">{failed} failed</span>}
        </summary>
        {opened && (
          <div className="toolcalls__list tool-timeline__rail">
            {items.map(item => {
              const stepState = toolState(item)
              return (
                <div key={item.id} className="tool-timeline__step" data-kind="tool" data-state={stepState}>
                  {(stepState === 'working' || stepState === 'failed') && <span className="tool-timeline__node" aria-hidden="true" />}
                  <div className="tool-timeline__content"><ToolCallRow item={item} label={item.name.replaceAll('_', ' ')} /></div>
                </div>
              )
            })}
          </div>
        )}
      </details>
      {!opened && runningItems.length > 0 && (
        <div className="tool-timeline__live-strip tool-timeline__live-strip--compact" aria-label="Active tool calls">
          {runningItems.slice(-2).map(item => {
            const info = classifyToolItem(item, item.name.replaceAll('_', ' '))
            const previewTarget = info.category === 'shell' && info.command ? commandGist(info.command) : info.target
            return (
              <div key={item.id} className="tool-timeline__live-row" data-state="working" data-category={info.category}>
                <span className="tool-timeline__live-dot" aria-hidden="true" />
                <span className="tool-timeline__live-icon" aria-hidden="true"><Icon name={info.icon} size={12} /></span>
                <span className="tool-timeline__live-badge">{info.badge}</span>
                {previewTarget && <code className="tool-timeline__live-target">{info.category === 'shell' ? `$ ${previewTarget}` : previewTarget}</code>}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export const ToolCallRow = memo(function ToolCallRow({ item, label }: { item: ToolItem; label: string }): ReactElement {
  const artifact = artifactOfTool(item)
  if (artifact) return <ArtifactCard artifact={artifact} />
  if (keptOnComputer(item) !== undefined) return <GenericToolRow item={item} label={label} />
  if (isSwarmToolName(item.name)) return <SwarmToolCard item={item} failed={toolHasFailed(item)} />
  const file = fileToolOf(item)
  if (file?.kind === 'read' && chatImageTypeOf(file.path)) return <GenericToolRow item={item} label={label} />
  return file ? <FileToolRow item={item} tool={file} failed={toolHasFailed(item)} /> : <GenericToolRow item={item} label={label} />
})

const GenericToolRow = memo(function GenericToolRow({ item, label }: { item: ToolItem; label: string }): ReactElement {
  const [inspected, setInspected] = useState(false)
  const view = executionView(item)
  const failed = toolHasFailed(item)
  const semantic = classifyToolItem(item, label)
  const isShell = semantic.category === 'shell'
  const dur = item.dur && item.dur !== '0.0s' ? item.dur : ''
  const targetText = isShell ? (view.command || semantic.target) : semantic.target

  return (
    <details className="toolrow execution-row" data-category={semantic.category} data-state={toolState(item)} data-command={view.command ? '' : undefined} onToggle={e => { if (e.currentTarget.open) setInspected(true) }}>
      <summary>
        <span className="execution-row__main">
          <span className="execution-row__label" data-category={semantic.category} title={label}>
            <span className="execution-row__icon" aria-hidden="true"><Icon name={item.state === 'working' ? 'spinner' : semantic.icon} size={13} /></span>
            <span className="execution-row__badge">{isShell ? (view.summary || label) : semantic.badge}</span>
          </span>
          {targetText && (
            <code className={`execution-row__target${isShell ? ' execution-row__target--cmd' : ''}`} title={targetText}>
              {isShell && <span className="execution-row__prompt" aria-hidden="true">$ </span>}
              {targetText}
            </code>
          )}
          {semantic.scope && <span className="execution-row__scope" title={semantic.scope}>{semantic.scope}</span>}
          {semantic.metaPill && <span className="execution-row__meta" data-tone={semantic.metaTone ?? 'neutral'}>{semantic.metaPill}</span>}
          <span className="execution-row__trail">
            {item.diff && <span className="execution-row__diff"><span className="add">+{item.diff.adds}</span> <span className="del">−{item.diff.dels}</span></span>}
            {(item.state === 'working' || failed || dur) && (
              <span className="execution-row__state">
                {item.state === 'working' ? 'Running' : failed ? 'Failed' : ''}{dur ? (item.state === 'working' || failed ? ` · ${dur}` : dur) : ''}
              </span>
            )}
            <span className="execution-row__disclosure" aria-hidden="true"><Icon name="chevron" size={12} /></span>
          </span>
        </span>
        {failed && (item.error || view.stderr) && <span className="execution-row__error">{item.error || view.stderr}</span>}
      </summary>
      {inspected && <ExecutionDetails item={item} />}
    </details>
  )
})

function ToolContentBlocks({ blocks }: { readonly blocks: readonly ToolContentBlock[] }): ReactElement | null {
  const open = useDesktopNavigation()
  const nonImage = blocks.filter(b => b.type !== 'image' && b.type !== 'text')
  if (nonImage.length === 0) return null
  return (
    <div className="execution__blocks" role="region" aria-label="Tool attachments">
      {nonImage.map((b, i) => {
        if (b.type === 'resource_link') {
          const isExt = /^https?:\/\//i.test(b.uri)
          return (
            <div key={`rlink:${b.uri}:${i}`} className="execution__block execution__block--link">
              <Icon name={isExt ? 'cloud' : 'file'} size={12} />
              <button type="button" className="execution__block-link" title={b.uri} onClick={() => (isExt ? void window.xerxes?.openExternal?.(b.uri) : open('files', b.uri.replace(/^file:\/\//i, '')))}>
                {b.title || b.name || b.uri}
              </button>
              {b.description && <span className="execution__block-meta">{b.description}</span>}
            </div>
          )
        }
        if (b.type === 'resource') {
          if (b.mime_type?.toLowerCase().startsWith('image/') && b.blob) return null
          return (
            <div key={`res:${b.uri}:${i}`} className="execution__block execution__block--resource">
              <div className="execution__block-head"><Icon name="file" size={12} /><span title={b.uri}>{b.uri}</span>{b.mime_type && <span className="execution__block-meta">{b.mime_type}</span>}</div>
              {b.text && <OutputViewer text={b.text} compact />}
            </div>
          )
        }
        if (b.type === 'terminal') {
          return (
            <div key={`term:${b.terminal_id}:${i}`} className="execution__block execution__block--terminal">
              <Icon name="terminal" size={12} />
              <button type="button" className="execution__block-link" onClick={() => open('terminal')}>Terminal · {b.terminal_id}</button>
            </div>
          )
        }
        if (b.type === 'audio') {
          return <div key={`audio:${i}`} className="execution__block execution__block--audio"><Icon name="activity" size={12} /><span>Audio ({b.mime_type})</span></div>
        }
        return null
      })}
    </div>
  )
}

export function ExecutionDetails({ item }: { item: ToolItem }): ReactElement {
  const [expanded, setExpanded] = useState(false)
  const view = executionView(item)
  const failed = toolHasFailed(item)
  const output = view.stdout ?? readableOutput(item.output)
  const structured = view.stdout === null && output === item.output ? structuredOutput(item.output) : null
  const hasBlocks = Boolean(item.contentBlocks?.some(b => b.type !== 'text'))
  const hasActions = Boolean(view.command || output || item.input)
  return (
    <div className="execution">
      {(item.state === 'working' || failed) && (
        <div className="execution__status" data-failed={failed || undefined}>
          <span>{item.state === 'working' ? 'Running' : 'Failed'}{view.exitCode !== null ? ` · Exit ${view.exitCode}` : ''}</span>
          {view.cwd && <span title={view.cwd}>{view.cwd}</span>}
        </div>
      )}
      {view.command && <pre className="execution__command" title={view.cwd ?? undefined}>{view.command}</pre>}
      {output && (structured ? (
        <>
          <div className="execution__viewer-actions">
            <span>Result</span>
            <button type="button" onClick={() => setExpanded(v => !v)} aria-expanded={expanded}>{expanded ? 'Compact view' : 'Expand result'}</button>
          </div>
          <div className="execution__viewer" data-expanded={expanded || undefined} tabIndex={0} role="region" aria-label="Tool output"><StructuredResult value={structured} /></div>
        </>
      ) : <OutputViewer text={output} compact />)}
      {!failed && <ToolImages item={item} />}
      {!failed && item.contentBlocks && item.contentBlocks.length > 0 && <ToolContentBlocks blocks={item.contentBlocks} />}
      {view.stderr && <div className="execution__error"><strong>Standard error</strong><pre>{view.stderr}</pre></div>}
      {item.error && item.error !== output && item.error !== view.stderr && <div className="execution__error"><strong>Error</strong><pre>{item.error}</pre></div>}
      {!output && !item.error && !view.stderr && !hasBlocks && <p className="execution__empty">{item.state === 'working' ? 'Waiting for output…' : 'No output'}</p>}
      <div className="execution__footer">
        <details className="execution__raw"><summary>Raw details</summary><code>{item.name} · {item.id}</code><strong>Input</strong><pre>{item.input || '(no arguments)'}</pre><strong>Result</strong><pre>{item.output || '(no result)'}</pre></details>
        {hasActions && (
          <div className="execution__actions">
            {view.command && <CopyButton text={view.command} label="Copy command" />}
            {output && <CopyButton text={output} label="Copy output" />}
            {item.input && <CopyButton text={item.input} label="Copy arguments" />}
          </div>
        )}
      </div>
    </div>
  )
}
