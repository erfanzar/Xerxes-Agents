// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useRef, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, record, records } from './desktopRpc.js'
import { store, type Snapshot } from './store.js'
import { Icon } from './Icon.js'

export function contextTitle(title: string): string {
  const assembled = / · assembled reference$/.exec(title)
  if (assembled) return `${contextTitle(title.slice(0, assembled.index))} (as last assembled)`
  if (!/^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$/.test(title)) return title
  const words = title.replace(/_/g, ' ')
  return words[0]!.toUpperCase() + words.slice(1)
}
export function reflowContextText(text: string): string {
  const structural = /^\s*(?:[-*•+]\s|\d+[.)]\s|#|>|\||```|\s{2,}\S)/
  return text.replace(/\r\n/g, '\n').split(/\n{2,}/).map(p => {
    if (p.includes('```')) return p
    const [first = '', ...rest] = p.split('\n')
    return rest.reduce((out, line) => out + (structural.test(line) || structural.test(out.split('\n').at(-1) ?? '') ? `\n${line}` : ` ${line.trim()}`), first)
  }).join('\n\n')
}

export const contextSections = ['instructions', 'memory', 'conversation', 'tools', 'compaction'] as const
type Section = typeof contextSections[number]
type Control = { scope: 'global' | 'project'; path: string; pinned: boolean; excluded: boolean }
type Entry = { index: number; title: string; text: string; truncated: boolean; estimated_tokens: number; control?: Control }
type Summary = { id: string; count: number; available: boolean; estimated_tokens: number; provenance: string }
type Page = { generation: string; controls_revision?: number; note: string; section: Section; offset: number; next_offset: number | null; entries: Entry[]; sections: Summary[] }

export function parseContextPage(value: unknown, section: Section, offset: number): Page {
  const data = record(value), sections = records(data.sections), entries = records(data.entries)
  if (data.section !== section || data.offset !== offset || typeof data.generation !== 'string' || typeof data.note !== 'string' || (data.next_offset !== null && (!Number.isSafeInteger(data.next_offset) || Number(data.next_offset) <= offset))) throw new Error('Context changed or returned an invalid page. Try again.')
  if (sections.length !== contextSections.length || new Set(sections.map(r => r.id)).size !== contextSections.length || sections.some(r => !contextSections.includes(r.id as Section) || typeof r.available !== 'boolean' || typeof r.count !== 'number' || typeof r.estimated_tokens !== 'number' || typeof r.provenance !== 'string')) throw new Error('Invalid context sections')
  if (entries.length > 20) throw new Error('Invalid context page size')
  for (const entry of entries) {
    if (!Number.isSafeInteger(entry.index) || typeof entry.title !== 'string' || typeof entry.text !== 'string' || typeof entry.truncated !== 'boolean' || typeof entry.estimated_tokens !== 'number') throw new Error('Invalid context entry')
    if (entry.control !== undefined) {
      const c = record(entry.control)
      if (section !== 'memory' || !['global', 'project'].includes(String(c.scope)) || typeof c.path !== 'string' || typeof c.pinned !== 'boolean' || typeof c.excluded !== 'boolean' || !Number.isSafeInteger(data.controls_revision) || Number(data.controls_revision) < 0) throw new Error('Invalid context controls')
    }
  }
  return data as unknown as Page
}

export type ContextPart = 'conversation' | 'instructions' | 'tools' | 'memory'
/** What fills the context. The four parts do not overlap. `null` means this runtime does not report it. */
export interface ContextUse {
  readonly total: number; readonly limit: number; readonly compactAt: number; readonly assembled: boolean; readonly external: boolean
  readonly instructions: number; readonly memory: number | null; readonly tools: number; readonly conversation: number
  readonly toolResults: number | null; readonly run: number | null; readonly summaries: number
}

export function parseContextUse(value: unknown): ContextUse {
  const data = record(value)
  const optional = (key: string): number | null => { const v = data[key]; return typeof v === 'number' && Number.isFinite(v) ? Math.max(0, v) : null }
  const need = (key: string): number => { const v = optional(key); if (v === null) throw new Error('Context sizes are not available'); return v }
  const system = need('system_prompt_tokens'), tools = need('tools_tokens'), conversation = need('messages_tokens'), memory = optional('memory_tokens')
  return {
    total: need('total_tokens'), limit: need('context_limit'), compactAt: optional('compact_at_tokens') ?? 0,
    // Runtimes before this field report zeros until the first turn after a restart.
    assembled: typeof data.assembled === 'boolean' ? data.assembled : system > 0 || tools > 0, external: data.external === true,
    instructions: Math.max(0, system - (memory ?? 0)), memory, tools, conversation,
    toolResults: optional('tool_result_tokens'), run: optional('run_tokens'), summaries: optional('summary_count') ?? 0,
  }
}

/** The rows, biggest first. Before the first turn after a restart only the conversation is known. */
export function contextRows(use: ContextUse): readonly { readonly id: ContextPart; readonly tokens: number | null }[] {
  const conversation = { id: 'conversation' as const, tokens: use.conversation }
  if (!use.assembled) return [conversation]
  return [conversation, { id: 'instructions' as const, tokens: use.instructions }, { id: 'tools' as const, tokens: use.tools }, { id: 'memory' as const, tokens: use.memory }]
    .sort((a, b) => (b.tokens ?? 0) - (a.tokens ?? 0))
}

export function contextShare(tokens: number, whole: number): string {
  if (!(whole > 0) || tokens <= 0) return ''
  const percent = tokens / whole * 100
  return percent < 1 ? '<1%' : `${Math.min(100, Math.round(percent))}%`
}

const LABELS: Readonly<Record<ContextPart, string>> = { instructions: 'Instructions', memory: 'Memory', conversation: 'Conversation', tools: 'Tools' }
const BAR_ORDER = ['instructions', 'memory', 'tools', 'conversation'] as const
/** The runtime keeps the latest 100 summaries. */
const MAX_SUMMARIES = 100
const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })
const nearlyCompacts = (use: ContextUse): boolean => use.compactAt > 0 && use.total >= use.compactAt * 0.9
const summariesOf = (count: number): string => count === 0 ? 'Not summarized yet' : count === 1 ? 'Summarized once' : `Summarized ${count >= MAX_SUMMARIES ? `${MAX_SUMMARIES}+` : count} times`

/** How full the context is, one bar split by what fills it, and what the running turn has added. */
export function ContextMeter({ use }: { use: ContextUse }): ReactElement {
  const whole = use.limit > 0 ? use.limit : use.total, run = Math.min(use.run ?? 0, use.conversation)
  const headline = use.limit > 0 ? contextShare(use.total, use.limit) || '0%' : compact.format(use.total), word = use.limit > 0 ? 'full' : 'in use'
  const tokensOf = (id: typeof BAR_ORDER[number]): number => id === 'conversation' ? use.conversation - run : use[id] ?? 0
  const width = (tokens: number): string => `${whole > 0 ? Math.min(100, tokens / whole * 100) : 0}%`
  const segments = use.external ? [{ id: 'conversation', tokens: use.total }] : [...BAR_ORDER.map(id => ({ id, tokens: tokensOf(id) })), { id: 'run', tokens: run }]
  return <>
    <div className="context-use" data-full={nearlyCompacts(use) || (use.limit > 0 && use.total / use.limit >= 0.85) || undefined}>
      <span className="context-use__percent">{headline} <small>{word}</small></span>
      <span className="context-use__total">{use.limit > 0 ? `${compact.format(use.total)} of ${compact.format(use.limit)}` : 'Limit unknown'}</span>
    </div>
    <div className="context-bar" role="img" aria-label={`Context ${headline} ${word}`}>{segments.filter(s => s.tokens > 0).map(s => <span key={s.id} data-part={s.id} style={{ width: width(s.tokens) }} />)}</div>
    {run > 0 && !use.external && <p className="context-run"><span className="context-swatch" data-part="run" aria-hidden="true" />Added by this run<span>{compact.format(run)} · {contextShare(run, whole)}</span></p>}
  </>
}

export function ContextInspector({ snap }: { snap: Snapshot }): ReactElement {
  const [open, setOpen] = useState<ContextPart | null>('memory'), [offset, setOffset] = useState(0), [refresh, setRefresh] = useState(0)
  const [use, setUse] = useState<ContextUse | null>(null), [useError, setUseError] = useState('')
  const [page, setPage] = useState<Page | null>(null), [error, setError] = useState(''), [notice, setNotice] = useState(''), [loading, setLoading] = useState(false), [saving, setSaving] = useState(false)
  const generation = useRef<string | undefined>(undefined), mutation = useRef(false), epoch = useRef(0), shown = useRef(''), wasActive = useRef(snap.turnActive)
  const online = snap.connection === 'online', ready = online && Boolean(snap.currentId)
  const known = use !== null && use.assembled && !use.external, section = open === 'instructions' || open === 'memory' ? open : null
  const reload = () => { generation.current = undefined; setRefresh(v => v + 1) }
  // A finished turn changes what the agent sees. Update in place so an open entry stays open.
  useEffect(() => { const ended = wasActive.current && !snap.turnActive; wasActive.current = snap.turnActive; if (ended) reload() }, [snap.turnActive])
  // The live size changes once per model reply, which is when the split is worth measuring again.
  useEffect(() => {
    if (!ready) return
    let current = true
    void desktopCall(window.xerxes, snap.sessionKey, 'context_breakdown', {})
      .then(v => { if (current) { setUse(parseContextUse(v)); setUseError('') } })
      .catch(f => { if (current) setUseError(desktopError(f)) })
    return () => { current = false }
  }, [snap.sessionKey, ready, snap.turnActive, snap.contextTokens, refresh])
  useEffect(() => {
    const version = ++epoch.current, key = `${section}:${offset}`
    if (shown.current !== key) { shown.current = key; setPage(null) }
    setError(''); setLoading(ready && known && section !== null)
    if (!ready || !known || section === null) return
    void desktopCall(window.xerxes, snap.sessionKey, 'context.inspect', { section, offset, ...(generation.current ? { generation: generation.current } : {}) })
      .then(v => { if (epoch.current === version) { const next = parseContextPage(v, section, offset); generation.current = next.generation; setPage(next) } })
      .catch(f => { if (epoch.current === version) setError(desktopError(f)) })
      .finally(() => { if (epoch.current === version) setLoading(false) })
    return () => { epoch.current++ }
  }, [snap.sessionKey, ready, known, section, offset, refresh])
  const toggle = (id: ContextPart): void => { setNotice(''); generation.current = undefined; setOffset(0); setOpen(open === id ? null : id) }
  const retry = (): void => { setError(''); setUseError(''); setOffset(0); reload() }
  const change = async (control: Control, action: string): Promise<void> => {
    if (!page || mutation.current || loading || error || snap.turnActive) return
    mutation.current = true; setSaving(true); setNotice(''); const version = epoch.current
    try {
      await desktopCall(window.xerxes, snap.sessionKey, 'context.control', { action, scope: control.scope, path: control.path, revision: page.controls_revision, generation: page.generation })
      if (epoch.current === version) { setNotice('Saved. Applies on the next turn.'); reload() }
    } catch (f) { if (epoch.current === version) setError(desktopError(f)) } finally { mutation.current = false; setSaving(false) }
  }
  const blocked = loading || saving || !!error, summary = page?.sections.find(r => r.id === page.section)
  // Entry sizes are raw estimates. Scale them like the row above them, so they add up to it.
  const rowTokens = page?.section === 'memory' ? use?.memory : use?.instructions, scale = summary && summary.estimated_tokens > 0 && rowTokens ? rowTokens / summary.estimated_tokens : 1
  // The assembled text repeats the files listed beside it.
  const sources = page?.entries.some(e => e.control) ? page.entries.filter(e => e.control) : page?.entries ?? []
  const entries = page && (
    <>
      {sources.length === 0 && <p className="activity-note">{page.section === 'memory' ? 'No memory is in this chat yet' : 'Nothing here yet'}</p>}
      {sources.map(e => {
        const tokens = Math.round(e.estimated_tokens * scale)
        return (
          <details className="context-source" key={`${page.section}:${e.index}:${e.title}`}>
            <summary><Icon name="chevron" size={11} /><span className="context-source__title" title={e.title}>{e.control ? e.control.path : contextTitle(e.title)}</span>{e.control && <span className="context-source__scope">{e.control.scope === 'global' ? 'All projects' : 'This project'}</span>}{e.control?.pinned ? <span className="context-source__tag">Pinned</span> : e.control?.excluded ? <span className="context-source__tag">Excluded</span> : null}<span className="context-source__tokens" title={`About ${tokens.toLocaleString('en')} tokens`}>{compact.format(tokens)}</span></summary>
            <div className="context-source__body" tabIndex={0}>{reflowContextText(e.text)}</div>
            {e.truncated && <p className="activity-note">Only the first 8,000 characters are shown</p>}
            {e.control && <div className="context-source__actions">
              <button type="button" className="activity-action" disabled={blocked || snap.turnActive} onClick={() => void change(e.control!, e.control!.pinned ? 'unpin' : 'pin')}>{e.control.pinned ? 'Unpin' : 'Pin'}</button>
              <button type="button" className="activity-action" disabled={blocked || snap.turnActive} onClick={() => void change(e.control!, e.control!.excluded ? 'include' : 'exclude')}>{e.control.excluded ? 'Include' : 'Exclude'}</button>
              {snap.turnActive && <span className="activity-note">Available when this turn finishes</span>}
            </div>}
          </details>
        )
      })}
      {!(offset === 0 && page.next_offset === null) && <div className="context-pager"><button type="button" aria-label="Previous page" disabled={blocked || offset === 0} onClick={() => setOffset(Math.max(0, offset - 20))}><Icon name="chevron" size={12} /></button><span>{page.entries.length ? `${offset + 1}–${offset + page.entries.length}` : '0'} of {(summary?.count ?? 0).toLocaleString('en')}</span><button type="button" aria-label="Next page" disabled={blocked || page.next_offset === null} onClick={() => setOffset(page.next_offset!)}><Icon name="chevron" size={12} /></button></div>}
    </>
  )
  const line = (label: string, tokens: number): ReactElement => <div className="context-line" key={label}><span>{label}</span><span>{compact.format(tokens)}</span></div>
  const bodyOf = (id: ContextPart, current: ContextUse): ReactElement | readonly ReactElement[] | null | false => {
    if (id === 'tools') return line('Tool definitions', current.tools)
    if (id === 'conversation') return current.toolResults === null ? line('Messages and tool results', current.conversation)
      : [line('Your messages and replies', Math.max(0, current.conversation - current.toolResults)), line('Tool results', current.toolResults)]
    return entries || (loading && <p className="activity-note" role="status">Loading…</p>)
  }
  const whole = use === null ? 0 : use.limit > 0 ? use.limit : use.total, failure = useError || error
  return (
    <section className="activity-section context-inspector" aria-label="Context and memory">
      <header className="activity-section__head"><h3>Context and memory</h3></header>
      {!ready ? <p className="activity-note">{online ? 'Appears after your first message' : 'Reconnect to see what the agent has in context'}</p> : <>
        {use === null && !useError && <p className="activity-note" role="status">Loading…</p>}
        {use && <>
          {(known || use.external) && use.total > 0 && <ContextMeter use={use} />}
          {use.external ? <p className="activity-note">This agent manages its own context</p> : <div className="context-sections">
            {contextRows(use).map(({ id, tokens }) => {
              const expanded = open === id
              return (
                <div className="context-section" key={id} data-open={expanded || undefined}>
                  <button type="button" className="context-section__row" aria-expanded={expanded} onClick={() => toggle(id)}>
                    <span className="context-swatch" data-part={id} aria-hidden="true" /><span className="context-section__name">{LABELS[id]}</span><span className="context-section__tokens">{tokens === null ? '' : tokens === 0 ? 'None' : compact.format(tokens)}</span><span className="context-section__share">{known && tokens !== null ? contextShare(tokens, whole) : ''}</span><Icon name="chevron" size={12} />
                  </button>
                  {expanded && <div className="context-section__body">{bodyOf(id, use)}</div>}
                </div>
              )
            })}
          </div>}
          {!use.assembled && !use.external && <p className="activity-note">Percentages, instructions and memory appear after your next message</p>}
          {known && use.limit === 0 && <p className="activity-note">Percentages are shares of what is in use</p>}
        </>}
        {failure && <div className="context-failure"><p className="studio-error" role="alert">{failure}</p><button type="button" className="activity-action" onClick={retry}>Try again</button></div>}
        {notice && <p className="activity-note" role="status">{notice}</p>}
        {use && !use.external && <div className="context-foot">
          <span>{nearlyCompacts(use) ? 'Older messages will be summarized soon' : summariesOf(use.summaries)}</span>
          <button type="button" className="context-foot__compact" title="Summarize older messages to free up context" disabled={!online || snap.turnActive || use.conversation === 0} onClick={() => void store.submit('/compact')}>Summarize now</button>
        </div>}
      </>}
    </section>
  )
}
