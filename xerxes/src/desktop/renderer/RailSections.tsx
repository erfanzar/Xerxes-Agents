// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactElement, type RefObject } from 'react'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { XerxesThinkingMark } from './XerxesSprites.js'
import { Markdown } from './markdown.js'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'
import { copyToClipboard } from './CopyButton.js'
import { highlightCode } from './richMarkdown.js'
import { desktopCall, desktopError, record, text } from './desktopRpc.js'
import { createListPoll, type ListPoll } from './listPoll.js'
import { agentKindLabel, agentState } from './AgentRoster.js'
import { AgentInspector } from './AgentInspector.js'
import { subscribeArtifactEvents } from './ArtifactCard.js'
import { ChatImage } from './ImageView.js'
import { isMacPlatform } from './runModeView.js'
import { store } from './store.js'
import type { SwarmStatusSnapshot } from './swarmState.js'
import { WidgetFrame, decodeHtmlEntities } from './WidgetFrame.js'
import type { SessionRow } from './types.js'

export interface ArtifactRow { readonly id: string; readonly title: string; readonly kind: string; readonly language?: string; readonly size: number; readonly createdAt: string; readonly updatedAt: string; readonly pinned: boolean; readonly version: number }

export function artifactRowsOf(value: unknown): readonly ArtifactRow[] {
  if (!Array.isArray(value)) return []
  return value.flatMap(raw => {
    const row = record(raw), id = text(row.id), title = decodeHtmlEntities(text(row.title)), language = text(row.language)
    return id && title ? [{ id, title, kind: text(row.kind) || 'markdown', ...(language ? { language } : {}), size: typeof row.size === 'number' ? row.size : 0, createdAt: text(row.created_at), updatedAt: text(row.updated_at), pinned: row.pinned === true, version: typeof row.version === 'number' ? row.version : 1 }] : []
  })
}

export function compactAge(iso: string, now = Date.now()): string {
  const at = Date.parse(iso)
  if (!Number.isFinite(at)) return ''
  const s = Math.max(0, Math.round((now - at) / 1000))
  return s < 60 ? 'now' : s < 3600 ? `${Math.floor(s / 60)}m` : s < 86400 ? `${Math.floor(s / 3600)}h` : `${Math.floor(s / 86400)}d`
}

const dateLabel = (iso: string): string => { const at = new Date(iso); return Number.isFinite(at.getTime()) ? at.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }) : '' }
export function documentTitle(content: string, fallback: string): { title: string; body: string } {
  const m = /^\s*#[ \t]+([^\n]+?)[ \t]*#*[ \t]*(?:\n|$)/.exec(content)
  return m ? { title: m[1]!.trim(), body: content.slice(m[0].length) } : { title: fallback, body: content }
}
export function documentOutline(markdown: string): Array<{ level: number; text: string }> {
  const out: Array<{ level: number; text: string }> = []; let fenced = false
  for (const line of markdown.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) { fenced = !fenced; continue }
    if (fenced) continue
    const m = /^(#{1,3})[ \t]+(.+?)[ \t]*#*[ \t]*$/.exec(line)
    if (m) out.push({ level: m[1]!.length, text: m[2]!.replace(/[*_`]/g, '') })
  }
  return out
}

const sizeLabel = (b: number): string => b >= 1024 * 1024 ? `${(b / 1024 / 1024).toFixed(1)} MB` : b >= 1024 ? `${Math.round(b / 1024)} KB` : `${b} B`
const kindBadgeLabel = (r: ArtifactRow): string => r.kind === 'html' ? 'Interactive' : r.kind === 'image' ? 'Image' : r.kind === 'markdown' ? 'Doc' : r.kind === 'code' ? (r.language || 'Code') : 'Text'
const kindFullLabel = (r: ArtifactRow): string => r.kind === 'html' ? 'Interactive' : r.kind === 'image' ? 'Image' : r.kind === 'markdown' ? 'Document' : r.kind === 'code' ? (r.language ? `Code · ${r.language}` : 'Code') : 'Text'
const KIND_ICON: Record<string, T3IconName> = { html: 'sparkles', image: 'image', code: 'codeEditor', markdown: 'fileText' }
const ROLE_ICONS: readonly [RegExp, T3IconName][] = [
  [/(research|explor|search|investigat|study|read|audit)/, 'compass'], [/(verif|test|check|review|lint|qa|guard|security)/, 'shieldCheck'],
  [/(plan|architect|design|strateg)/, 'sparkles'], [/(monitor|watch|stall)/, 'activity'], [/(swarm|coord|orchestr|immortal)/, 'network'],
]
export const subagentRoleIcon = (row: SessionRow): T3IconName => { const h = `${row.title} ${row.agentDetails?.baseAgent ?? ''}`.toLowerCase(); return ROLE_ICONS.find(([re]) => re.test(h))?.[1] ?? 'bot' }
const editedAgeLabel = (iso: string): string => { const a = compactAge(iso); return !a || a === 'now' ? 'edited just now' : `edited ${a} ago` }
const readingStatsLabel = (md: string): string => { const t = md.trim(); if (!t) return ''; const w = t.split(/\s+/).length; return `${w.toLocaleString('en-US')} ${w === 1 ? 'word' : 'words'} · ${Math.max(1, Math.round(w / 220))} min read` }

function usePanelFilter() {
  const [needle, setNeedle] = useState(''), input = useRef<HTMLInputElement>(null)
  const clearFilter = (): void => { setNeedle(''); input.current?.focus() }
  return { needle, setNeedle, input, clearFilter }
}
const SectionSearch = ({ input, placeholder, value, onChange }: { input: RefObject<HTMLInputElement | null>; placeholder: string; value: string; onChange: (v: string) => void }): ReactElement => (
  <label className="rsec__search"><T3Icon name="search" size={13} /><input ref={input} type="search" aria-label={placeholder} placeholder={placeholder} value={value} onChange={e => onChange(e.target.value)} spellCheck={false} /></label>
)

export const unsavedArtifactDrafts = new Map<string, string>()
const draftListeners = new Set<() => void>()
function subscribeDrafts(listener: () => void): () => void {
  draftListeners.add(listener)
  return () => draftListeners.delete(listener)
}
export const artifactDraftKey = (sessionKey: string, artifactId: string): string => `${sessionKey}\u0000${artifactId}`

export function ArtifactsSection({ sessionKey, sessionId, online, onTitle, onBack, target, initialDocument, initialSource, initialRows }: {
  sessionKey: string; sessionId?: string; online: boolean; onTitle?: (title: string) => void; onBack?: () => void
  target?: { readonly id: string; readonly count: number }; initialDocument?: { readonly row: ArtifactRow; readonly content: string }; initialSource?: boolean; initialRows?: readonly ArtifactRow[]
}): ReactElement {
  const [rows, setRows] = useState<readonly ArtifactRow[]>(initialRows ?? []), [error, setError] = useState(''), [listError, setListError] = useState(''), [loaded, setLoaded] = useState(Boolean(initialRows))
  const { needle, setNeedle, input, clearFilter } = usePanelFilter(), [pickedId, setPickedId] = useState(initialDocument?.row.id ?? ''), [document, setDocument] = useState<{ row: ArtifactRow; content: string; readRetry?: number } | null>(initialDocument ?? null)
  const artifactId = target?.id ?? pickedId, open = document?.row.id === artifactId ? document : null
  const [announced, setAnnounced] = useState<{ id: string; version: number } | null>(null)
  const [readRetry, setReadRetry] = useState(0)
  const artifactReload = useMemo(() => online && artifactId.startsWith('agy:')
    ? { request: () => setReadRetry(v => v + 1), revision: open?.readRetry ?? 0 } : null, [online, artifactId, open?.readRetry])
  const listedVersion = rows.find(r => r.id === artifactId)?.version, announcedVersion = announced?.id === artifactId ? announced.version : undefined
  const [source, setSource] = useState(initialSource ?? false), [outlineOpen, setOutlineOpen] = useState(false), [widgetKey, setWidgetKey] = useState(0), [reload, setReload] = useState(0)
  const [pendingDiscardAction, setPendingDiscardAction] = useState<'cancel' | 'back' | null>(null), [saving, setSaving] = useState(false), [copied, setCopied] = useState<'idle' | 'copied' | 'failed'>('idle')
  const key = artifactDraftKey(sessionKey, artifactId)
  const readDraft = () => unsavedArtifactDrafts.get(key) ?? null
  const draft = useSyncExternalStore(subscribeDrafts, readDraft, readDraft)
  const currentKey = useRef(key)
  currentKey.current = key
  const docBody = useRef<HTMLDivElement>(null), copiedTimer = useRef<ReturnType<typeof setTimeout>>(undefined), unsupported = useRef(false), listPoll = useRef<ListPoll | null>(null)

  const setDraft = (next: string | null): void => {
    if (!artifactId) return
    if (next === null) unsavedArtifactDrafts.delete(key); else unsavedArtifactDrafts.set(key, next)
    for (const listener of draftListeners) listener()
  }
  useEffect(() => () => clearTimeout(copiedTimer.current), [])
  useEffect(() => { setOutlineOpen(false); setWidgetKey(0); setPendingDiscardAction(null) }, [artifactId])
  const copy = (value: string): void => { void copyToClipboard(value).then(ok => { setCopied(ok ? 'copied' : 'failed'); clearTimeout(copiedTimer.current); copiedTimer.current = setTimeout(() => setCopied('idle'), 1400) }) }
  const save = (): void => {
    if (!online || !open || draft === null || saving) return
    setSaving(true)
    void desktopCall(window.xerxes, sessionKey, 'artifacts.update', { id: open.row.id, content: draft }).then(res => {
      const art = record(res.artifact), row = artifactRowsOf([art])[0]
      if (row?.id !== open.row.id || typeof art.content !== 'string') throw new Error('Could not verify the saved document. Your draft has been kept.')
      if (readDraft() === draft) setDraft(null)
      if (currentKey.current !== key) return
      setDocument(cur => !cur || cur.row.id !== row.id || cur.row.version <= row.version ? { row, content: text(art.content) } : cur)
      setPendingDiscardAction(null); setError(''); setReload(v => v + 1)
    }).catch(reason => { if (currentKey.current === key) setError(desktopError(reason)) }).finally(() => setSaving(false))
  }

  listPoll.current ??= createListPoll(
    key => desktopCall(window.xerxes, key, 'artifacts.list'),
    res => { setRows(artifactRowsOf(res.artifacts)); setListError(''); setLoaded(true) },
    reason => { const msg = desktopError(reason), outdated = /unknown method/i.test(msg); if (outdated) unsupported.current = true; setListError(outdated ? 'outdated' : msg); setLoaded(true) },
    { pauseWhenInactive: true },
  )
  useEffect(() => { if (online && !unsupported.current) listPoll.current?.request(sessionKey, true) }, [sessionKey, online, reload])
  useEffect(() => {
    if (!online) return
    const refresh = () => { if (!unsupported.current && !pageIsInactive()) listPoll.current?.request(sessionKey) }
    const t = setInterval(refresh, 10_000)
    const u = subscribePerfPaused(refresh)
    return () => { clearInterval(t); u() }
  }, [sessionKey, online])
  useEffect(() => { onTitle?.(open?.row.title ?? '') }, [open?.row.title])
  useEffect(() => online ? subscribeArtifactEvents(sessionId || undefined, saved => {
    if (saved.id.startsWith('agy:')) setReload(v => v + 1)
    if (artifactId && saved.id === artifactId) setAnnounced(p => saved.id.startsWith('agy:') ? { id: saved.id, version: (p?.id === artifactId ? p.version : 0) + 1 } : p?.id === artifactId && p.version >= saved.version ? p : saved)
  }) : undefined, [artifactId, online, sessionId])
  useEffect(() => {
    if (!online || !artifactId) return
    let live = true; setError('')
    void desktopCall(window.xerxes, sessionKey, 'artifacts.read', { id: artifactId }).then(res => {
      if (!live) return
      const art = record(res.artifact), row = artifactRowsOf([art])[0]
      if (row?.id !== artifactId) throw new Error('The requested artifact was not returned')
      setDocument(cur => cur?.row.id === row.id && cur.row.version > row.version ? cur : { row, content: text(art.content), readRetry })
    }).catch(reason => { if (live) setError(desktopError(reason)) })
    return () => { live = false }
  }, [artifactId, target?.count, sessionKey, online, listedVersion, announcedVersion, readRetry])

  const isDirtyDraft = draft !== null && open !== null && draft !== open.content
  const performBack = (): void => { setPickedId(''); setDocument(null); setDraft(null); setPendingDiscardAction(null); setSource(false); setOutlineOpen(false); setWidgetKey(0); setError(''); onBack?.() }
  const runDiscard = (action: 'cancel' | 'back' | null): void => { setPendingDiscardAction(null); if (action === 'back') performBack(); else setDraft(null) }
  const requestDiscard = (action: 'cancel' | 'back'): void => { if (isDirtyDraft) setPendingDiscardAction(action); else runDiscard(action) }
  const back = (): void => requestDiscard('back')
  const pin = (row: ArtifactRow): void => {
    void desktopCall(window.xerxes, sessionKey, 'artifacts.pin', { id: row.id, pinned: !row.pinned })
      .then(() => { setReload(v => v + 1); setDocument(cur => cur?.row.id === row.id ? { ...cur, row: { ...cur.row, pinned: !row.pinned } } : cur) })
      .catch(reason => setError(desktopError(reason)))
  }

  if (open) {
    const { row } = open, isHtml = row.kind === 'html', isImage = row.kind === 'image', isMarkdown = row.kind === 'markdown'
    const isMarkdownDoc = isMarkdown && !source && draft === null, isHtmlPreview = isHtml && !source && draft === null
    const doc = isMarkdown ? documentTitle(open.content, row.title) : null, outline = doc && isMarkdownDoc ? documentOutline(doc.body) : []
    const readStats = isMarkdownDoc ? readingStatsLabel(doc?.body ?? open.content) : '', sourceLanguage = isMarkdown ? 'markdown' : isHtml ? 'html' : (row.language || '')
    const jump = (i: number): void => { docBody.current?.querySelectorAll('.artdoc__body :is(h1,h2,h3)')[i]?.scrollIntoView({ block: 'start' }); setOutlineOpen(false) }
    return <div className="rsec rsec--detail" data-kind={row.kind}>
      <div className="rsec__bar">
        <button type="button" className="rsec__icon rsec__back" aria-label="Back to artifacts" title="Back to artifacts" onClick={back}><T3Icon name="arrowLeft" size={14} /></button>
        {outline.length > 0 && <button type="button" className="rsec__icon artdoc__outline-toggle" aria-expanded={outlineOpen} aria-label="Outline" title="Document outline" onClick={() => setOutlineOpen(v => !v)}><T3Icon name="squareMenu" size={14} /></button>}
        {!isMarkdownDoc && <><span className="rsec__kind-pill" data-kind={row.kind}>{kindBadgeLabel(row)}</span><strong className="rsec__title" title={row.title}>{row.title}</strong>{row.version > 1 && <span className="rsec__ver-pill">v{row.version}</span>}</>}
        <span className="rsec__spacer" />
        <span className="rsec__actions">
          {draft !== null ? <><button type="button" className="rsec__text" onClick={() => requestDiscard('cancel')} disabled={saving}>Cancel</button><button type="button" className="rsec__text rsec__text--primary" onClick={save} disabled={!online || saving || draft === open.content}>{saving ? 'Saving…' : 'Save'}</button></> : <>
            {(isMarkdown || isHtml) && <span className="rsec__seg" role="group" aria-label="View mode">
              <button type="button" className="rsec__seg-btn" aria-pressed={!source} title={isHtml ? 'Show live interactive preview' : 'Show rendered document'} onClick={() => setSource(false)}>Preview</button>
              <button type="button" className="rsec__seg-btn" aria-pressed={source} title={isHtml ? 'Show HTML source' : 'Show Markdown source'} onClick={() => setSource(true)}>Source</button>
            </span>}
            {isHtmlPreview && <button type="button" className="rsec__icon" aria-label="Reload preview" title="Reload preview" onClick={artifactReload?.request ?? (() => setWidgetKey(v => v + 1))}><T3Icon name="refresh" size={14} /></button>}
            <button type="button" className="rsec__icon" aria-pressed={row.pinned} disabled={!online} aria-description={row.title} aria-label={row.pinned ? 'Unpin artifact' : 'Pin artifact'} title={row.pinned ? 'Unpin' : 'Pin'} onClick={() => pin(row)}><T3Icon name={row.pinned ? 'pinOff' : 'pin'} size={14} /></button>
            {!isImage && !row.id.startsWith('agy:') && <button type="button" className="rsec__icon" aria-label="Edit artifact" title="Edit" disabled={!online} onClick={() => setDraft(open.content)}><T3Icon name="edit" size={14} /></button>}
            {!isImage && <button type="button" className="rsec__icon" data-copied={copied} aria-label={copied === 'copied' ? 'Copied' : 'Copy artifact'} title={copied === 'copied' ? 'Copied' : copied === 'failed' ? `Copy failed. Select and press ${isMacPlatform() ? '⌘C' : 'Ctrl+C'}` : 'Copy'} onClick={() => copy(open.content)}><T3Icon name={copied === 'copied' ? 'check' : copied === 'failed' ? 'alertCircle' : 'copy'} size={14} /></button>}
          </>}
        </span>
      </div>
      {!isMarkdownDoc && <p className="rsec__meta">
        <span>{kindFullLabel(row)}</span><span className="rsec__meta-dot" aria-hidden="true">·</span><span>{sizeLabel(row.size)}</span><span className="rsec__meta-dot" aria-hidden="true">·</span><span>{editedAgeLabel(row.updatedAt)}</span>
        {row.version > 1 && <><span className="rsec__meta-dot" aria-hidden="true">·</span><span className="rsec__meta-ver">v{row.version}</span></>}
        {draft !== null && <><span className="rsec__meta-dot" aria-hidden="true">·</span><span className="rsec__meta-editing">Editing</span></>}
      </p>}
      {pendingDiscardAction && <div className="rsec__confirm" role="alertdialog" aria-label="Unsaved artifact changes"><span>Discard unsaved changes to this artifact?</span><span className="rsec__confirm-actions"><button type="button" className="rsec__text" onClick={() => setPendingDiscardAction(null)}>Keep editing</button><button type="button" className="rsec__text rsec__text--primary" onClick={() => runDiscard(pendingDiscardAction)}>Discard</button></span></div>}
      {error && <p className="studio-error" role="alert">{error}</p>}
      {outlineOpen && outline.length > 0 && <nav className="artdoc__outline" aria-label="Outline">{outline.map((h, i) => <button type="button" key={i} data-level={h.level} title={h.text} onClick={() => jump(i)}>{h.text}</button>)}</nav>}
      <div className="rsec__body" ref={docBody}>
        {draft !== null ? <textarea className="rsec__editor" aria-label={`Edit ${row.title}`} value={draft} spellCheck={false} autoFocus onChange={e => { setDraft(e.target.value); if (pendingDiscardAction) setPendingDiscardAction(null) }} onKeyDown={e => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') { e.preventDefault(); save() } if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); requestDiscard('cancel') } }} />
          : isImage ? <div className="rsec__image-stage"><ChatImage key={row.id} src={open.content} alt={row.title} /></div>
          : isHtmlPreview ? <div className="rsec__widget-stage"><WidgetFrame key={`${row.id}:${row.version}:${widgetKey}`} html={open.content} title={row.title} mode="panel" artifactId={row.id} className="rsec__widget-frame" {...(artifactReload ? { artifactReload } : {})} /></div>
          : source || !isMarkdown ? <pre className="rsec__source"><code>{sourceLanguage ? highlightCode(open.content, sourceLanguage) : open.content}</code></pre>
          : <article className="artdoc">
              <header className="artdoc__head">
                <h1 className="artdoc__title">{doc?.title ?? row.title}</h1>
                <div className="artdoc__chips rsec__meta">
                  <span className="artdoc__chip artdoc__chip--kind" data-kind={row.kind}>Document</span><span className="artdoc__chip">{sizeLabel(row.size)}</span>
                  <span className="artdoc__chip"><T3Icon name="timer" size={11} />{dateLabel(row.updatedAt) ? `${dateLabel(row.updatedAt)} · ${editedAgeLabel(row.updatedAt)}` : editedAgeLabel(row.updatedAt)}</span>
                  {row.version > 1 && <span className="artdoc__chip artdoc__chip--ver">v{row.version}</span>}{readStats && <span className="artdoc__chip">{readStats}</span>}
                </div>
              </header>
              <Markdown text={doc?.body ?? open.content} className="rsec__doc artdoc__body" />
            </article>}
      </div>
    </div>
  }
  if (artifactId) return <div className="rsec rsec--detail">
    <div className="rsec__bar"><button type="button" className="rsec__icon rsec__back" aria-label="Back to artifacts" title="Back to artifacts" onClick={back}><T3Icon name="arrowLeft" size={14} /></button></div>
    {online && error ? <div className="rsec__empty" role="alert">
      <p className="studio-error">{error}</p>
      <button type="button" className="rsec__text" onClick={() => setReadRetry(v => v + 1)}>Retry</button>
    </div> : <p className="rsec__empty" role="status">{online ? 'Opening document…' : 'Waiting for workspace connection…'}</p>}
  </div>

  const query = needle.trim().toLowerCase(), shown = rows.filter(r => r.title.toLowerCase().includes(query))
  return <div className="rsec">
    <SectionSearch input={input} placeholder="Search artifacts" value={needle} onChange={setNeedle} />
    {!online ? <p className="rsec__empty" role="status">Reconnect to load artifacts.</p>
      : !loaded ? <p className="rsec__empty" role="status">Loading artifacts…</p>
      : listError === 'outdated' ? <p className="rsec__empty" role="status">This workspace runtime is older than the app and can't list artifacts yet. They appear here after the runtime restarts on the new build.</p>
      : listError ? <div className="rsec__empty" role="alert"><p className="studio-error">{listError}</p><button type="button" className="rsec__text" onClick={() => { setListError(''); setLoaded(false); setReload(value => value + 1) }}>Retry</button></div>
      : error && <p className="studio-error" role="alert">{error}</p>}
    {online && loaded && !listError && rows.length === 0 && <div className="rsec__empty rsec__empty--artifacts"><span className="rsec__empty-icon" aria-hidden="true"><T3Icon name="layers" size={18} /></span><p className="rsec__empty-title">No artifacts yet</p><p className="rsec__empty-sub">Reports, plans, and interactive documents the agent saves appear here.</p></div>}
    {rows.length > 0 && shown.length === 0 && query && <div className="rsec__empty rsec__empty--filter" role="status"><span>No matching artifacts</span><button type="button" className="rsec__text" onClick={clearFilter}>Clear filter</button></div>}
    {shown.length > 0 && <div className="rsec__group"><span>Artifacts</span><span className="rsec__count">{shown.length}</span></div>}
    {shown.map(row => <div className="rsec__row rsec__row--artifact" key={row.id}>
      <button type="button" className="rsec__open" disabled={!online} onClick={() => { setError(''); setPickedId(row.id) }} title={row.title}>
        <span className="rsec__row-icon" data-kind={row.kind} aria-hidden="true"><T3Icon name={KIND_ICON[row.kind] ?? 'layers'} size={14} /></span>
        <span className="rsec__name">{row.title}</span><span className="rsec__kind-pill" data-kind={row.kind}>{kindBadgeLabel(row)}</span>
        {unsavedArtifactDrafts.has(artifactDraftKey(sessionKey, row.id)) && <span className="rsec__ver-pill">Draft</span>}
        {row.version > 1 && <span className="rsec__ver-pill">v{row.version}</span>}<span className="rsec__age">{compactAge(row.updatedAt)}</span>
      </button>
      <button type="button" className="rsec__icon rsec__pin" aria-pressed={row.pinned} disabled={!online} aria-description={row.title} aria-label={row.pinned ? 'Unpin artifact' : 'Pin artifact'} onClick={() => pin(row)}><T3Icon name={row.pinned ? 'pinOff' : 'pin'} size={13} /></button>
    </div>)}
  </div>
}

export function SubagentsSection({ rows, onInspect, sessionKey, online, onTitle, swarm, onOpenSwarm }: {
  rows: readonly SessionRow[]; onInspect?: (id: string) => void; sessionKey?: string; online?: boolean; onTitle?: (title: string) => void; swarm?: SwarmStatusSnapshot | null; onOpenSwarm?: () => void
}): ReactElement {
  const { needle, setNeedle, input, clearFilter } = usePanelFilter(), [hideFinished, setHideFinished] = useState(false), [openId, setOpenId] = useState('')
  const openRow = rows.find(r => r.id === openId)
  useEffect(() => { onTitle?.(openRow?.title ?? '') }, [openRow?.title])
  const query = needle.trim().toLowerCase()
  const filtered = useMemo(() => query ? rows.filter(row => row.title.toLowerCase().includes(query) || agentKindLabel(row.agentDetails).toLowerCase().includes(query)) : rows, [rows, query])
  if (openRow && sessionKey !== undefined) {
    return <div className="rsec rsec--detail rsec--agent">
      <div className="rsec__bar">
        <button type="button" className="rsec__icon" aria-label="Back to subagents" onClick={() => setOpenId('')}><T3Icon name="arrowLeft" size={14} /></button>
        <span className="rsec__agent-ico" data-tone={agentState(openRow.status).tone} aria-hidden="true"><T3Icon name={subagentRoleIcon(openRow)} size={14} /></span>
        <strong className="rsec__title" title={openRow.title}>{openRow.title}</strong>
        {onInspect && <button type="button" className="rsec__icon" aria-label="Inspect in Activity" title="Inspect in Activity" onClick={() => onInspect(openRow.id)}><T3Icon name="maximize" size={13} /></button>}
      </div>
      <div className="rsec__body rsec__agent"><AgentInspector row={openRow} rows={rows} sessionKey={sessionKey} online={online ?? false} /></div>
    </div>
  }
  const running = filtered.filter(r => agentState(r.status).priority < 2), finished = filtered.filter(r => agentState(r.status).priority >= 2)
  const firstKind = agentKindLabel(running[0]?.agentDetails), sharedKind = running.length > 1 && firstKind && running.every(r => agentKindLabel(r.agentDetails) === firstKind) ? firstKind : ''
  const line = (row: SessionRow): ReactElement => {
    const state = agentState(row.status), kind = agentKindLabel(row.agentDetails)
    return <button type="button" key={row.id} className="rsec__open rsec__row rsec__row--subagent" data-tone={state.tone} onClick={() => sessionKey !== undefined ? setOpenId(row.id) : onInspect?.(row.id)} title={kind ? row.title + ' · ' + kind : row.title}>
      <span className="rsec__agent-ico" data-tone={state.tone} aria-hidden="true">{state.tone === 'working' ? <XerxesThinkingMark size={14} active /> : <T3Icon name={state.tone === 'failed' ? 'alertCircle' : subagentRoleIcon(row)} size={14} />}</span>
      <span className="rsec__name">{row.title}</span>{kind && (state.priority >= 2 || !sharedKind) && <span className="rsec__kind">{kind}</span>}
      {state.tone === 'done' ? <><span className="rsec__done-ico" aria-hidden="true"><T3Icon name="check" size={12} /></span><span className="sr-only">Completed</span></> : <span className={state.label === 'Working' ? 'sr-only' : 'rsec__state'} data-tone={state.tone}>{state.label.toLowerCase()}</span>}
      {row.age && <span className="rsec__age">{row.age}</span>}
    </button>
  }
  const living = swarm?.active ? swarm.members.filter(m => m.role !== 'coordinator' && !m.killed && m.state !== 'killed') : [], workingCount = living.filter(m => m.state === 'working').length
  const swarmSummary = workingCount > 0 ? `${workingCount} Immortals ${workingCount === 1 ? 'worker' : 'workers'} running` : living.length > 0 ? `${living.length} Immortals ${living.length === 1 ? 'worker' : 'workers'} active` : 'Immortals swarm active'
  return <div className="rsec">
    <SectionSearch input={input} placeholder="Search subagents" value={needle} onChange={setNeedle} />
    {rows.length === 0 && (swarm?.active ? <div className="rsec__empty rsec__empty--swarm" role="status"><span>{swarmSummary}. </span><button type="button" className="linkish rsec__swarm-jump" onClick={() => { if (onOpenSwarm) onOpenSwarm(); else store.openSwarmBoard() }}>View board</button></div> : <p className="rsec__empty">No subagents in this task yet.</p>)}
    {rows.length > 0 && filtered.length === 0 && needle.trim() && <div className="rsec__empty rsec__empty--filter" role="status"><span>No matching subagents</span><button type="button" className="rsec__text" onClick={clearFilter}>Clear filter</button></div>}
    {running.length > 0 && <><div className="rsec__group"><span>Running</span><span className="rsec__count">{running.length}</span>{sharedKind && <span className="rsec__shared-model" title={sharedKind}>{sharedKind}</span>}</div>{running.map(line)}</>}
    {finished.length > 0 && <><div className="rsec__group"><span>Finished</span><span className="rsec__count">{finished.length}</span>{!query && <button type="button" className="rsec__toggle" aria-expanded={!hideFinished} onClick={() => setHideFinished(v => !v)}>{hideFinished ? 'Show finished' : 'Hide finished'}<T3Icon name={hideFinished ? 'chevronRight' : 'chevronDown'} size={12} /></button>}</div>{(!hideFinished || query) && finished.map(line)}</>}
  </div>
}
