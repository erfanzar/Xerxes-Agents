// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Semantic file tool cards (read, write, edit, patch, outline) with unified diffs, gutters, outlines, and copy actions. */

import { createContext, memo, useContext, useEffect, useMemo, useState, type ReactElement } from 'react'
import { normalizeToolName, parseToolArgs, splitDiffLines, trimmedChangedLines } from '../../client/toolFormat.js'
import { isPlainObject } from '../../client/wireSchema.js'
import type { ToolItem } from './types.js'
import { Icon, type IconName } from './Icon.js'
import { CopyButton } from './CopyButton.js'
import { useDesktopNavigation } from './DesktopPanels.js'
import { ToolImages } from './ImageView.js'

export type DiffLine = { readonly kind: 'ctx' | 'add' | 'del'; readonly text: string; readonly oldLine?: number; readonly newLine?: number }

export interface PatchFileDiff {
  readonly path: string; readonly moveTo?: string; readonly action: 'add' | 'update' | 'delete'
  readonly lines: readonly DiffLine[]; readonly adds: number; readonly dels: number
}

export interface OutlineSymbolEntry { readonly lineRange: string; readonly kind: string; readonly signature: string; readonly exported: boolean; readonly depth: number }
export interface ParsedOutline { readonly header?: string; readonly importsLine?: string; readonly symbols: readonly OutlineSymbolEntry[] }

export type FileTool =
  | { readonly kind: 'read'; readonly path: string; readonly offset: number }
  | { readonly kind: 'edit'; readonly path: string; readonly before: string; readonly after: string; readonly wholeFile: boolean }
  | { readonly kind: 'write'; readonly path: string; readonly content: string; readonly append: boolean }
  | { readonly kind: 'patch'; readonly path: string; readonly files: readonly PatchFileDiff[]; readonly dryRun: boolean }
  | { readonly kind: 'outline'; readonly path: string; readonly exportedOnly: boolean }

export interface ToolTimelineDiffCommand { readonly mode: 'default' | 'expand' | 'collapse'; readonly rev: number }
export const ToolTimelineDiffContext = createContext<ToolTimelineDiffCommand>({ mode: 'default', rev: 0 })

export interface StructuredToolDiff {
  readonly adds?: number; readonly dels?: number; readonly path?: string
  readonly old_text?: string; readonly new_text?: string; readonly oldText?: string; readonly newText?: string
}

const cleanPatchPath = (raw: string): string => (raw.split('\t')[0]?.trim() ?? '').replace(/^["']|["']$/g, '').trim().replace(/^\.\//, '')
const firstStr = (...vals: readonly unknown[]): string | undefined => vals.find((v): v is string => typeof v === 'string')
const firstTrimStr = (...vals: readonly unknown[]): string => {
  for (const v of vals) if (typeof v === 'string' && v.trim()) return v.trim()
  return ''
}

export function parsePatchDiffs(rawPatch: string, fallbackPath = ''): PatchFileDiff[] {
  const unwrapped = rawPatch.replace(/\r\n/g, '\n')
  const fenced = /^```[a-zA-Z0-9_-]*\n([\s\S]*?)\n```$/.exec(unwrapped.trim())
  const normalized = fenced?.[1] ?? unwrapped
  if (!normalized.trim()) return []
  const lines = normalized.split('\n')
  if (normalized.endsWith('\n') && lines[lines.length - 1] === '') lines.pop()

  type MutFile = { path: string; moveTo?: string; action: 'add' | 'update' | 'delete'; lines: DiffLine[]; adds: number; dels: number; oldC?: number; newC?: number }
  const files: PatchFileDiff[] = []
  const state: { cur: MutFile | null } = { cur: null }
  const flush = (): void => {
    const cur = state.cur
    if (!cur) return
    if (cur.path || cur.lines.length > 0) {
      files.push({ path: cur.path || fallbackPath || 'patch', ...(cur.moveTo ? { moveTo: cur.moveTo } : {}), action: cur.action, lines: cur.lines, adds: cur.adds, dels: cur.dels })
    }
    state.cur = null
  }
  const start = (path: string, action: 'add' | 'update' | 'delete'): MutFile => {
    flush()
    return (state.cur = { path: cleanPatchPath(path), action, lines: [], adds: 0, dels: 0 })
  }
  const push = (kind: DiffLine['kind'], text: string): void => {
    const t = state.cur ?? start(fallbackPath || 'patch', 'update')
    const oldLine = kind !== 'add' ? t.oldC : undefined
    const newLine = kind !== 'del' ? t.newC : undefined
    if (kind !== 'add' && t.oldC !== undefined) t.oldC += 1
    if (kind !== 'del' && t.newC !== undefined) t.newC += 1
    t.lines.push({ kind, text, ...(oldLine !== undefined ? { oldLine } : {}), ...(newLine !== undefined ? { newLine } : {}) })
    if (kind === 'add') t.adds += 1
    else if (kind === 'del') t.dels += 1
  }

  let pendingOld = ''
  for (const line of lines) {
    const trimmed = line.trim()
    if (trimmed === '*** Begin Patch' || trimmed === '*** End Patch' || trimmed === '*** End of File' || line.startsWith('\\ No newline at end of file')) continue
    if (line.startsWith('*** Update File:')) { start(line.slice(16), 'update'); continue }
    if (line.startsWith('*** Add File:')) { start(line.slice(13), 'add').newC = 1; continue }
    if (line.startsWith('*** Delete File:')) { start(line.slice(16), 'delete').oldC = 1; continue }
    if (line.startsWith('*** Move to:') && state.cur) { state.cur.moveTo = cleanPatchPath(line.slice(12)); continue }
    if (line.startsWith('diff --git ')) { flush(); pendingOld = ''; continue }
    if (/^(?:index |new file mode |deleted file mode |old mode |new mode |similarity index |rename from |rename to )/.test(line)) {
      if (line.startsWith('rename to ') && state.cur) state.cur.moveTo = cleanPatchPath(line.slice(10))
      continue
    }
    if (line.startsWith('--- ')) {
      const r = cleanPatchPath(line.slice(4))
      pendingOld = r === '/dev/null' ? '/dev/null' : r.startsWith('a/') ? r.slice(2) : r
      continue
    }
    if (line.startsWith('+++ ')) {
      const r = cleanPatchPath(line.slice(4))
      const np = r === '/dev/null' ? '/dev/null' : r.startsWith('b/') ? r.slice(2) : r
      if (pendingOld === '/dev/null' && np !== '/dev/null') start(np, 'add')
      else if (np === '/dev/null' && pendingOld && pendingOld !== '/dev/null') start(pendingOld, 'delete')
      else start(np !== '/dev/null' ? np : pendingOld, 'update')
      pendingOld = ''
      continue
    }
    if (line.startsWith('@@')) {
      const t = state.cur ?? start(fallbackPath || 'patch', 'update')
      const m = /^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@/.exec(trimmed)
      if (m) { t.oldC = Number(m[1]); t.newC = Number(m[2]) }
      else { delete t.oldC; delete t.newC }
      continue
    }
    if (line.startsWith('+')) push('add', line.slice(1))
    else if (line.startsWith('-')) push('del', line.slice(1))
    else if (line.startsWith(' ')) push('ctx', line.slice(1))
    else if (state.cur && state.cur.action === 'add' && line.length > 0) push('add', line)
  }
  flush()
  return files
}

export function parseOutlineSymbols(output: string): ParsedOutline {
  const trimmed = output.trim()
  if (!trimmed) return { symbols: [] }
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    try {
      const parsed: unknown = JSON.parse(trimmed)
      const list = Array.isArray(parsed) ? parsed : isPlainObject(parsed) && Array.isArray(parsed.symbols) ? parsed.symbols : null
      if (list) {
        const symbols: OutlineSymbolEntry[] = []
        const walk = (entries: readonly unknown[], depth: number): void => {
          for (const e of entries) {
            if (!isPlainObject(e)) continue
            const sig = typeof e.signature === 'string' ? e.signature : typeof e.name === 'string' ? e.name : ''
            if (!sig) continue
            const start = typeof e.startLine === 'number' ? e.startLine : typeof e.line === 'number' ? e.line : undefined
            const end = typeof e.endLine === 'number' ? e.endLine : start
            const lineRange = start !== undefined ? (end !== undefined && end !== start ? `${start}–${end}` : String(start)) : ''
            symbols.push({ lineRange, kind: typeof e.kind === 'string' ? e.kind : 'symbol', signature: sig, exported: e.exported === true, depth })
            if (Array.isArray(e.children)) walk(e.children, depth + 1)
          }
        }
        walk(list, 0)
        return { symbols }
      }
    } catch { /* fall through */ }
  }
  let header: string | undefined, importsLine: string | undefined
  const symbols: OutlineSymbolEntry[] = []
  const re = /^(\s*)\[(\d+(?:-\d+)?)\]\s+(export\s+)?([a-zA-Z_-]+)\s+(.+)$/
  for (const raw of trimmed.replace(/\r\n/g, '\n').split('\n')) {
    if (!header && raw.startsWith('# ')) { header = raw.slice(2).trim(); continue }
    if (!importsLine && raw.startsWith('imports [')) { importsLine = raw.trim(); continue }
    const m = re.exec(raw)
    if (m) symbols.push({ lineRange: m[2]!.replace('-', '–'), kind: m[4]!, signature: m[5]!.trim(), exported: Boolean(m[3]), depth: Math.floor((m[1]?.length ?? 0) / 2) })
  }
  return { ...(header ? { header } : {}), ...(importsLine ? { importsLine } : {}), symbols }
}

const KNOWN_FILE_TOOLS = new Set(['readfile', 'fileedittool', 'editfile', 'writefile', 'appendfile'])

export function fileToolOf(
  item: Pick<ToolItem, 'name' | 'input'> & { readonly path?: string; readonly diff?: StructuredToolDiff; readonly diffs?: readonly StructuredToolDiff[] },
): FileTool | null {
  const name = normalizeToolName(item.name)
  const args = parseToolArgs(item.input ?? '')
  const diffObj = item.diff
  const path = firstTrimStr(args.file_path, args.path, args.Path, diffObj?.path, item.diffs?.[0]?.path, item.path)

  if (item.diffs && item.diffs.length > 1) {
    const files: PatchFileDiff[] = []
    for (const entry of item.diffs) {
      const ep = firstTrimStr(entry.path) || path
      const rb = firstStr(entry.old_text, entry.oldText), ra = firstStr(entry.new_text, entry.newText)
      if (!ep && rb === undefined && ra === undefined) continue
      let before = rb ?? '', after = ra ?? ''
      if (before && after) {
        const span = trimmedChangedLines(before, after, 3)
        before = span.before.join('\n'); after = span.after.join('\n')
      }
      const lines = lineDiff(before, after)
      const action: PatchFileDiff['action'] = !rb && ra !== undefined ? 'add' : rb !== undefined && ra === '' ? 'delete' : 'update'
      files.push({ path: ep || 'file', action, lines, adds: lines.filter(l => l.kind === 'add').length, dels: lines.filter(l => l.kind === 'del').length })
    }
    if (files.length > 1) return { kind: 'patch', path: files[0]!.path, files, dryRun: false }
  }

  if (name === 'applypatchtool' || name === 'applypatch') {
    const patchText = firstStr(args.patch, args.diff) ?? ''
    const files = patchText.trim() ? parsePatchDiffs(patchText, path) : []
    return files.length > 0 ? { kind: 'patch', path: files[0]!.path, files, dryRun: args.dry_run === true } : null
  }
  if (name === 'fileoutlinetool' || name === 'fileoutline') {
    return path ? { kind: 'outline', path, exportedOnly: args.exported_only === true } : null
  }

  const diffBefore = firstStr(diffObj?.old_text, diffObj?.oldText)
  const diffAfter = firstStr(diffObj?.new_text, diffObj?.newText)
  const hasDiff = diffBefore !== undefined || diffAfter !== undefined
  const isKnown = KNOWN_FILE_TOOLS.has(name)
  if ((!isKnown && !hasDiff) || !path) return null

  if (name === 'readfile') {
    const offset = typeof args.offset === 'number' && args.offset > 0 ? Math.floor(args.offset) : typeof args.StartLine === 'number' && args.StartLine > 1 ? Math.floor(args.StartLine) - 1 : 0
    return { kind: 'read', path, offset }
  }
  if (name === 'fileedittool' || name === 'editfile' || (!isKnown && hasDiff)) {
    const ab = firstStr(args.old_string, args.Target, args.old_text, args.oldText)
    const aa = firstStr(args.new_string, args.Replacement, args.new_text, args.newText)
    const hasArg = ab !== undefined || aa !== undefined
    let before = hasArg ? (ab ?? '') : (diffBefore ?? ''), after = hasArg ? (aa ?? '') : (diffAfter ?? '')
    if (!hasArg && diffBefore && diffAfter) {
      const span = trimmedChangedLines(diffBefore, diffAfter, 3)
      before = span.before.join('\n'); after = span.after.join('\n')
    }
    return { kind: 'edit', path, before, after, wholeFile: args.edit_mode === 'whole_file' }
  }
  return { kind: 'write', path, content: firstStr(args.content, args.Content, diffAfter) ?? '', append: name === 'appendfile' }
}

export function fileToolStats(
  item: Pick<ToolItem, 'name' | 'input'> & { readonly path?: string; readonly diff?: StructuredToolDiff; readonly diffs?: readonly StructuredToolDiff[] },
): { readonly adds: number; readonly dels: number } | null {
  const tool = fileToolOf(item)
  if (!tool) return item.diff && typeof item.diff.adds === 'number' && typeof item.diff.dels === 'number' ? { adds: item.diff.adds, dels: item.diff.dels } : null
  if (tool.kind === 'edit') {
    const lines = lineDiff(tool.before, tool.after)
    return { adds: lines.filter(l => l.kind === 'add').length, dels: lines.filter(l => l.kind === 'del').length }
  }
  if (tool.kind === 'write') return { adds: splitDiffLines(tool.content).length, dels: 0 }
  if (tool.kind === 'patch') return { adds: tool.files.reduce((s, f) => s + f.adds, 0), dels: tool.files.reduce((s, f) => s + f.dels, 0) }
  return null
}

export function lineDiff(before: string, after: string, limit = 400): DiffLine[] {
  const a = splitDiffLines(before), b = splitDiffLines(after)
  if (a.length > limit || b.length > limit) return [...a.map(text => ({ kind: 'del' as const, text })), ...b.map(text => ({ kind: 'add' as const, text }))]
  const cols = b.length + 1
  const dp = new Int32Array((a.length + 1) * cols)
  for (let i = a.length - 1; i >= 0; i -= 1) {
    const row = i * cols, next = (i + 1) * cols
    for (let j = b.length - 1; j >= 0; j -= 1) {
      dp[row + j] = a[i] === b[j] ? dp[next + j + 1]! + 1 : Math.max(dp[next + j]!, dp[row + j + 1]!)
    }
  }
  const out: DiffLine[] = []
  let i = 0, j = 0
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) { out.push({ kind: 'ctx', text: a[i++]! }); j += 1 }
    else if (j < b.length && (i >= a.length || dp[i * cols + j + 1]! >= dp[(i + 1) * cols + j]!)) out.push({ kind: 'add', text: b[j++]! })
    else out.push({ kind: 'del', text: a[i++]! })
  }
  const ordered: DiffLine[] = []
  for (let k = 0; k < out.length;) {
    if (out[k]!.kind === 'ctx') { ordered.push(out[k++]!); continue }
    const run: DiffLine[] = []
    while (k < out.length && out[k]!.kind !== 'ctx') run.push(out[k++]!)
    ordered.push(...run.filter(l => l.kind === 'del'), ...run.filter(l => l.kind === 'add'))
  }
  return ordered
}

export const readBody = (output: string): string => output.replace(/\n\n\[ReadFile\] Showing lines[\s\S]*$/, '')

const formatDiffForCopy = (lines: readonly DiffLine[]): string =>
  lines.map(l => `${l.kind === 'add' ? '+' : l.kind === 'del' ? '-' : ' '}${l.text}`).join('\n')

const PREVIEW_LINES = 14
const VERBS = { read: 'Read', edit: 'Edit', write: 'Write', patch: 'Patch', outline: 'Outline' } as const
const TOOL_ICONS: Record<FileTool['kind'], IconName> = { read: 'file', edit: 'changes', write: 'note', patch: 'changes', outline: 'listBullets' }
const KIND_TAGS: Record<string, string> = {
  function: 'fn', method: 'fn', interface: 'iface', class: 'class', type: 'type', enum: 'enum',
  struct: 'struct', trait: 'trait', impl: 'impl', constant: 'const', variable: 'var', property: 'prop', module: 'mod',
}

function DiffBlock({ lines, numberFrom, forceAll = false }: { readonly lines: readonly DiffLine[]; readonly numberFrom?: number; readonly forceAll?: boolean }): ReactElement {
  const [all, setAll] = useState(forceAll)
  useEffect(() => { if (forceAll) setAll(true) }, [forceAll])
  const shown = all ? lines : lines.slice(0, PREVIEW_LINES)
  return (
    <div className="filetool__code">
      <pre tabIndex={0} aria-label="Changes">
        {shown.map((line, i) => {
          const lineNum = numberFrom !== undefined ? numberFrom + i : line.kind === 'add' ? line.newLine : line.kind === 'del' ? line.oldLine : (line.newLine ?? line.oldLine)
          const sign = numberFrom !== undefined ? '' : line.kind === 'add' ? '+' : line.kind === 'del' ? '−' : ' '
          return (
            <span key={i} className={`filetool__line filetool__line--${line.kind}`}>
              <span className="filetool__gutter" aria-hidden="true">
                {lineNum !== undefined && <span className="filetool__lnum">{lineNum}</span>}
                {sign && <span className="filetool__sign">{sign}</span>}
              </span>
              <code>{line.text || ' '}</code>
            </span>
          )
        })}
      </pre>
      {lines.length > PREVIEW_LINES && (
        <button type="button" className="filetool__more" onClick={() => setAll(v => !v)}>
          {all ? 'Show less' : `Show ${lines.length - PREVIEW_LINES} more line${lines.length - PREVIEW_LINES === 1 ? '' : 's'}`}
        </button>
      )}
    </div>
  )
}

function FilePathButton({ path, onOpen }: { readonly path: string; readonly onOpen: (path: string) => void }): ReactElement {
  const norm = path.replace(/\\/g, '/'), slash = norm.lastIndexOf('/')
  const dir = slash < 0 ? '' : norm.slice(0, slash + 1), base = slash < 0 ? path : (norm.slice(slash + 1) || path)
  return (
    <button type="button" className="filetool__path" data-path={path} title={`Open ${path} in Files`} onClick={() => onOpen(path)}>
      {dir && <span className="filetool__dir">{dir}</span>}
      <span className="filetool__base">{base}</span>
    </button>
  )
}

function OutlineList({ parsed }: { readonly parsed: ParsedOutline }): ReactElement {
  return (
    <div className="filetool__outline" role="region" aria-label="File symbols">
      {parsed.importsLine && <div className="filetool__outline-imports">{parsed.importsLine}</div>}
      {parsed.symbols.length === 0 ? <div className="filetool__outline-empty">No matching symbols</div> : (
        <ul className="filetool__symbols">
          {parsed.symbols.map((s, i) => (
            <li key={`${s.lineRange}-${s.signature}-${i}`} className="filetool__symbol" style={{ paddingLeft: `${8 + s.depth * 14}px` }}>
              <span className="filetool__symbol-kind" data-kind={s.kind.toLowerCase()}>{KIND_TAGS[s.kind.toLowerCase()] ?? s.kind.slice(0, 6)}</span>
              {s.exported && <span className="filetool__symbol-exp">export</span>}
              <code className="filetool__symbol-sig">{s.signature}</code>
              {s.lineRange && <span className="filetool__symbol-range">L{s.lineRange}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export const FileToolRow = memo(function FileToolRow({ item, tool, failed, defaultExpanded }: { item: ToolItem; tool: FileTool; failed: boolean; defaultExpanded?: boolean }): ReactElement {
  const open = useDesktopNavigation()
  const diffCmd = useContext(ToolTimelineDiffContext)
  const isDiffKind = tool.kind === 'edit' || tool.kind === 'write' || tool.kind === 'patch'
  const [expanded, setExpanded] = useState(defaultExpanded ?? false)
  const [forceAllLines, setForceAllLines] = useState(false)

  useEffect(() => {
    if (diffCmd.rev === 0 || !isDiffKind) return
    if (diffCmd.mode === 'expand') { setExpanded(true); setForceAllLines(true) }
    else if (diffCmd.mode === 'collapse') { setExpanded(false); setForceAllLines(false) }
  }, [diffCmd.mode, diffCmd.rev, isDiffKind])

  const lines = useMemo<readonly DiffLine[]>(() => {
    if (tool.kind === 'edit') return lineDiff(tool.before, tool.after)
    if (tool.kind === 'write') return splitDiffLines(tool.content).map((text, i) => ({ kind: 'add' as const, text, newLine: i + 1 }))
    if (tool.kind === 'read') return splitDiffLines(readBody(item.output)).map(text => ({ kind: 'ctx' as const, text }))
    return []
  }, [tool, item.output])

  const parsedOutline = useMemo<ParsedOutline | null>(() => (tool.kind === 'outline' ? parseOutlineSymbols(item.output) : null), [tool.kind, item.output])
  const { adds, dels } = useMemo(() => (tool.kind === 'patch'
    ? { adds: tool.files.reduce((s, f) => s + f.adds, 0), dels: tool.files.reduce((s, f) => s + f.dels, 0) }
    : { adds: lines.filter(l => l.kind === 'add').length, dels: lines.filter(l => l.kind === 'del').length }), [tool, lines])

  const verb = tool.kind === 'write' && tool.append ? 'Append' : tool.kind === 'edit' && tool.wholeFile ? 'Rewrite' : tool.kind === 'patch' && tool.dryRun ? 'Check patch' : VERBS[tool.kind]
  const error = failed ? (item.error || item.output).split('\n')[0]!.replace(/^Tool execution failed: /, '').slice(0, 240) : ''
  const hasDiffContent = tool.kind === 'patch' ? tool.files.some(f => f.lines.length > 0) : isDiffKind && lines.length > 0
  const showBody = !failed && expanded
  const copyPayload = useMemo(() => (
    tool.kind === 'read' ? readBody(item.output)
    : tool.kind === 'write' ? tool.content
    : tool.kind === 'edit' ? formatDiffForCopy(lines)
    : tool.kind === 'patch' ? tool.files.map(f => `--- ${f.path}\n${formatDiffForCopy(f.lines)}`).join('\n\n')
    : item.output
  ), [tool, item.output, lines])

  const extraPatchFiles = tool.kind === 'patch' && tool.files.length > 1 ? tool.files.length - 1 : 0
  const symbolCount = parsedOutline?.symbols.length ?? 0
  const stateLabel = failed ? 'Failed' : item.state === 'working' ? 'Running' : item.dur && item.dur !== '0.0s' ? item.dur : ''

  return (
    <div className="filetool" data-kind={tool.kind} data-state={failed ? 'failed' : item.state} data-expanded={showBody || undefined}>
      <div className="filetool__head">
        <span className="filetool__icon" data-kind={tool.kind} aria-hidden="true"><Icon name={item.state === 'working' ? 'spinner' : TOOL_ICONS[tool.kind]} size={13} /></span>
        <span className="filetool__verb">{verb}</span>
        <FilePathButton path={tool.path} onOpen={t => open('files', t)} />
        {extraPatchFiles > 0 && <span className="filetool__badge">+{extraPatchFiles} file{extraPatchFiles === 1 ? '' : 's'}</span>}
        {tool.kind === 'read' && !failed && item.state !== 'working' && lines.length > 0 && (
          <button type="button" className="filetool__toggle" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>
            {`lines ${tool.offset + 1}–${tool.offset + lines.length}`}<Icon name="chevron" size={11} />
          </button>
        )}
        {tool.kind === 'outline' && !failed && item.state !== 'working' && (
          <button type="button" className="filetool__toggle" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>
            {symbolCount > 0 ? `${symbolCount} symbol${symbolCount === 1 ? '' : 's'}` : 'Outline'}<Icon name="chevron" size={11} />
          </button>
        )}
        {isDiffKind && !failed && item.state !== 'working' && (
          <span className="filetool__stats">
            <span className="add">+{adds}</span>
            {(tool.kind === 'edit' || (tool.kind === 'patch' && dels > 0)) && <span className="del">−{dels}</span>}
          </span>
        )}
        {hasDiffContent && !failed && (
          <button type="button" className="filetool__toggle filetool__toggle--diff" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>
            {expanded ? 'Hide diff' : 'Show diff'}<Icon name="chevron" size={11} />
          </button>
        )}
        {stateLabel && <span className="filetool__state">{stateLabel}</span>}
      </div>
      {error && <p className="filetool__error" title={item.error || item.output}>{error}</p>}
      {showBody && tool.kind === 'patch' && tool.files.length > 0 && (
        <div className="filetool__patch-files">
          {tool.files.map((file, idx) => (
            <div key={`${file.path}-${idx}`} className="filetool__patch-file">
              {tool.files.length > 1 && (
                <div className="filetool__patch-head">
                  <span className="filetool__patch-op" data-op={file.action}>{file.action}</span>
                  <FilePathButton path={file.path} onOpen={t => open('files', t)} />
                  {file.moveTo && <span className="filetool__patch-move">→ {file.moveTo}</span>}
                  <span className="filetool__stats"><span className="add">+{file.adds}</span>{file.dels > 0 && <span className="del">−{file.dels}</span>}</span>
                </div>
              )}
              {file.lines.length > 0 && <DiffBlock lines={file.lines} forceAll={forceAllLines} />}
            </div>
          ))}
          {copyPayload && <div className="filetool__actions"><CopyButton icon text={copyPayload} label="Copy patch" /></div>}
        </div>
      )}
      {showBody && tool.kind === 'outline' && parsedOutline && (
        <>
          <OutlineList parsed={parsedOutline} />
          {copyPayload && <div className="filetool__actions"><CopyButton icon text={copyPayload} label="Copy outline" /></div>}
        </>
      )}
      {showBody && (tool.kind === 'edit' || tool.kind === 'write' || tool.kind === 'read') && lines.length > 0 && (
        <>
          <DiffBlock lines={lines} {...(tool.kind === 'read' ? { numberFrom: tool.offset + 1 } : {})} forceAll={forceAllLines} />
          {copyPayload && (
            <div className="filetool__actions">
              <CopyButton icon text={copyPayload} label={tool.kind === 'read' ? 'Copy text' : tool.kind === 'write' ? 'Copy content' : 'Copy diff'} />
            </div>
          )}
        </>
      )}
      {showBody && <ToolImages item={item} />}
    </div>
  )
})
