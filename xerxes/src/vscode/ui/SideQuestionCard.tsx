// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type FormEvent, type ReactElement } from 'react'

import { desktopCall, desktopError } from '../../desktop/renderer/desktopRpc.js'
import { Icon } from '../../desktop/renderer/Icon.js'
import { Markdown } from '../../desktop/renderer/markdown.js'
import { bareModelName } from '../../desktop/renderer/Overlays.js'
import { useSideQuestionDraft } from '../../desktop/renderer/panelDrafts.js'
import { SideQuestionModelPicker, useSideQuestionModels, useSideQuestionScrollPin } from '../../desktop/renderer/SideQuestion.js'
import {
  formatSideQuestionToolLabel, mergeSideQuestionTool, parseSideQuestionToolPayload, settleSideQuestionTools,
  type SideQuestionToolEvent,
} from '../../desktop/renderer/sideQuestionState.js'
import { store, type Snapshot } from '../../desktop/renderer/store.js'
import { XerxesThinkingMark } from '../../desktop/renderer/XerxesSprites.js'

export interface VscodeBtwEntry {
  readonly requestId: string
  readonly question: string
  readonly answer: string
  readonly model?: string
  readonly status: 'streaming' | 'done' | 'error'
  readonly error?: string
  readonly tools?: readonly SideQuestionToolEvent[]
}

export interface VscodeBtwHistoryTurn { readonly role: 'user' | 'assistant'; readonly content: string }

export interface ParsedVscodeBtwEvent {
  readonly sessionId: string
  readonly requestId: string
  readonly kind: 'begin' | 'delta' | 'tool' | 'end' | 'error'
  readonly question?: string
  readonly delta?: string
  readonly answer?: string
  readonly model?: string
  readonly error?: string
  readonly tool?: SideQuestionToolEvent
}

let nextVscodeBtwSeq = 0
export const createVscodeBtwRequestId = (): string => `xv-btw-${Date.now().toString(36)}-${++nextVscodeBtwSeq}`

export function stripLeadingBtwPrefix(raw: string): string {
  const m = raw.trim().match(/^\/(?:btw|side)(?:\s+(.*))?$/i)
  return m ? (m[1] ?? '').trim() : raw.trim()
}

export function buildVscodeBtwHistory(entries: readonly VscodeBtwEntry[]): VscodeBtwHistoryTurn[] {
  const history: VscodeBtwHistoryTurn[] = []
  for (const e of entries) {
    if (e.status !== 'done') continue
    const q = e.question.trim(), a = e.answer.trim()
    if (q && a) history.push({ role: 'user', content: q }, { role: 'assistant', content: a })
  }
  return history
}

export function parseVscodeBtwEvent(payload: unknown): ParsedVscodeBtwEvent | null {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return null
  const r = payload as Record<string, unknown>
  const requestId = typeof r.request_id === 'string' ? r.request_id.trim() : ''
  if (!requestId) return null
  const rk = typeof r.kind === 'string' ? r.kind : ''
  const kind: ParsedVscodeBtwEvent['kind'] = rk === 'begin' || rk === 'delta' || rk === 'tool' || rk === 'end' || rk === 'error' ? rk : typeof r.error === 'string' && r.error ? 'error' : typeof r.delta === 'string' ? 'delta' : 'end'
  const tool = kind === 'tool' ? parseSideQuestionToolPayload(r) : null
  if (kind === 'tool' && !tool) return null
  const str = (v: unknown) => (typeof v === 'string' && v.trim() ? v.trim() : undefined)
  const question = str(r.question), model = str(r.model), error = str(r.error)
  return {
    sessionId: typeof r.session_id === 'string' ? r.session_id.trim() : '',
    requestId, kind,
    ...(question ? { question } : {}),
    ...(typeof r.delta === 'string' ? { delta: r.delta } : {}),
    ...(typeof r.answer === 'string' ? { answer: r.answer } : {}),
    ...(model ? { model } : {}), ...(error ? { error } : {}), ...(tool ? { tool } : {}),
  }
}

export function foldVscodeBtwEvent(entries: readonly VscodeBtwEntry[], ev: ParsedVscodeBtwEvent): readonly VscodeBtwEntry[] {
  const idx = entries.findIndex(i => i.requestId === ev.requestId), existing = idx >= 0 ? entries[idx] : undefined
  if (!existing && ev.kind !== 'begin' && ev.kind !== 'tool' && !ev.question) return entries
  const base: VscodeBtwEntry = existing ?? { requestId: ev.requestId, question: ev.question ?? '', answer: '', ...(ev.model ? { model: ev.model } : {}), status: 'streaming' }
  const q = ev.question || base.question, m = ev.model ?? base.model, mProp = m ? { model: m } : {}
  let updated: VscodeBtwEntry = base
  if (ev.kind === 'begin') updated = { ...base, question: q, ...mProp, status: base.status === 'done' ? 'done' : 'streaming' }
  else if (ev.kind === 'delta') updated = { ...base, question: q, answer: `${base.answer}${ev.delta ?? ''}`, ...mProp, status: 'streaming' }
  else if (ev.kind === 'tool' && ev.tool) updated = { ...base, question: q, ...mProp, tools: mergeSideQuestionTool(base.tools, ev.tool), status: 'streaming' }
  else if (ev.kind === 'end') {
    const tools = settleSideQuestionTools(base.tools, 'done')
    updated = { requestId: base.requestId, question: q, answer: ev.answer ? ev.answer : base.answer, ...mProp, ...(tools ? { tools } : {}), status: 'done' }
  } else if (ev.kind === 'error') {
    const tools = settleSideQuestionTools(base.tools, 'error')
    updated = { requestId: base.requestId, question: q, answer: base.answer, ...mProp, ...(tools ? { tools } : {}), status: 'error', error: ev.error || 'Side question failed.' }
  }
  if (idx >= 0) return entries.map((item, i) => (i === idx ? updated : item))
  const next = [...entries, updated]
  return next.length > 40 ? next.slice(next.length - 40) : next
}

export interface SideQuestionCardProps {
  readonly snap: Snapshot
  readonly entries?: readonly VscodeBtwEntry[]
  readonly defaultModelPickerOpen?: boolean
  readonly onEntriesChange?: (updater: (prev: readonly VscodeBtwEntry[]) => readonly VscodeBtwEntry[]) => void
  readonly onClear?: () => void
  readonly onClose?: () => void
}

export function SideQuestionCard({ snap, entries, defaultModelPickerOpen = false, onEntriesChange, onClear, onClose }: SideQuestionCardProps): ReactElement {
  const { text: draft, write: setDraft, restore } = useSideQuestionDraft(snap)
  const [copied, setCopied] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null), listRef = useRef<HTMLDivElement>(null), generationRef = useRef(0), copyTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => { if (copyTimerRef.current !== undefined) clearTimeout(copyTimerRef.current) }, [])

  const resolvedEntries: readonly VscodeBtwEntry[] = entries ?? snap.sideQuestionTurns ?? []
  const streaming = entries ? resolvedEntries.some(i => i.status === 'streaming') : Boolean(snap.sideQuestionStreaming || resolvedEntries.some(i => i.status === 'streaming'))
  const cardError = !entries && snap.sideQuestionError && !resolvedEntries.some(i => i.status === 'error') ? snap.sideQuestionError : null
  const latestDone = [...resolvedEntries].reverse().find(i => i.answer.trim().length > 0)
  const { online, acpBinding, models, effectiveSelectedModel, sessionModel, modelsLoading, modelsError } = useSideQuestionModels(snap)

  const closeCard = () => { if (onClose) onClose(); else store.closeSideQuestion() }
  const closeRef = useRef(closeCard); closeRef.current = closeCard
  useEffect(() => { inputRef.current?.focus() }, [])
  useEffect(() => {
    if (typeof window === 'undefined') return
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || (typeof document !== 'undefined' && document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]'))) return
      if (e.key === ';' && (e.metaKey || e.ctrlKey) && !e.altKey) { e.preventDefault(); e.stopPropagation(); closeRef.current() }
    }
    window.addEventListener('keydown', onKey, true); return () => window.removeEventListener('keydown', onKey, true)
  }, [])
  useSideQuestionScrollPin(listRef, resolvedEntries.length, resolvedEntries, 24)

  const submit = async (e?: FormEvent): Promise<void> => {
    e?.preventDefault()
    const question = stripLeadingBtwPrefix(draft)
    if (!question || !online || streaming) return
    const chosenModel = effectiveSelectedModel.trim()
    setDraft('')
    if (!onEntriesChange) {
      if (!await store.askSideQuestion(question, chosenModel || undefined)) restore(draft)
      return
    }
    const requestId = createVscodeBtwRequestId(), history = buildVscodeBtwHistory(resolvedEntries), gen = generationRef.current
    onEntriesChange(prev => [...prev.filter(i => i.requestId !== requestId), { requestId, question, answer: '', ...(chosenModel || sessionModel ? { model: chosenModel || sessionModel } : {}), status: 'streaming' }])
    try {
      const raw = await desktopCall(window.xerxes, snap.sessionKey, 'session.side_question', { ...(snap.currentId ? { session_id: snap.currentId } : {}), request_id: requestId, question, ...(chosenModel ? { model: chosenModel } : {}), ...(history.length ? { history } : {}) })
      if (generationRef.current !== gen) return
      const ok = raw.ok !== false, answer = typeof raw.answer === 'string' ? raw.answer : '', model = typeof raw.model === 'string' && raw.model.trim() ? raw.model.trim() : undefined, errText = typeof raw.error === 'string' && raw.error.trim() ? raw.error.trim() : undefined
      if (!ok) restore(draft)
      onEntriesChange(prev => prev.map(item => {
        if (item.requestId !== requestId) return item
        const tools = settleSideQuestionTools(item.tools, ok ? 'done' : 'error'), m = model ?? item.model
        return ok
          ? { requestId: item.requestId, question: item.question, answer: answer || item.answer, ...(m ? { model: m } : {}), ...(tools ? { tools } : {}), status: 'done' }
          : { requestId: item.requestId, question: item.question, answer: item.answer, ...(m ? { model: m } : {}), ...(tools ? { tools } : {}), status: 'error', error: errText || 'Could not answer side question.' }
      }))
    } catch (failure) {
      if (generationRef.current !== gen) return
      const message = desktopError(failure)
      restore(draft)
      onEntriesChange(prev => prev.map(item => {
        if (item.requestId !== requestId) return item
        const tools = settleSideQuestionTools(item.tools, 'error')
        return { requestId: item.requestId, question: item.question, answer: item.answer, ...(item.model ? { model: item.model } : {}), ...(tools ? { tools } : {}), status: 'error', error: message }
      }))
    }
  }

  const copyLatest = () => {
    if (!latestDone?.answer) return
    void navigator.clipboard?.writeText(latestDone.answer).then(() => { setCopied(true); if (copyTimerRef.current !== undefined) clearTimeout(copyTimerRef.current); copyTimerRef.current = setTimeout(() => setCopied(false), 1_400) }, () => undefined)
  }
  const clearAll = () => { generationRef.current += 1; if (onClear) onClear(); else store.clearSideQuestion(); inputRef.current?.focus() }

  return (
    <section className="xv-btw" aria-label="Side question" onKeyDown={e => { if (e.key === 'Escape' && !e.nativeEvent.isComposing) { e.preventDefault(); e.stopPropagation(); closeCard() } }}>
      <header className="xv-btw__head">
        <span className="xv-btw__title">Side question</span><span className="xv-btw__badge">Temporary · read-only</span><span className="xv-btw__flex" />
        <div className="xv-btw__actions">
          {latestDone && <button type="button" className="xv-btw__action" title="Copy latest answer" onClick={copyLatest}><Icon name={copied ? 'check' : 'copy'} size={12} /><span>{copied ? 'Copied' : 'Copy'}</span></button>}
          {resolvedEntries.length > 0 && <button type="button" className="xv-btw__action" disabled={streaming} title="Clear side thread" onClick={clearAll}><span>Clear</span></button>}
          <button type="button" className="xv-btw__close" aria-label="Close side question" title="Close (Esc; main task keeps running)" onClick={closeCard}><Icon name="close" size={13} /></button>
        </div>
      </header>
      <div className="xv-btw__bar">
        <SideQuestionModelPicker models={models} modelsLoading={modelsLoading} modelsError={modelsError} sessionModel={sessionModel} selectedModel={effectiveSelectedModel} online={online} compact defaultOpen={defaultModelPickerOpen} triggerClassName="xv-btw__model-btn" onSelectModel={m => store.setSideQuestionModel(m)} onRequestModels={() => { if (online && !acpBinding) void store.loadModels(models.length === 0) }} />
      </div>
      <div className="xv-btw__body" ref={listRef}>
        {!resolvedEntries.length ? <p className="xv-btw__empty">Ask an aside about this task or codebase, even while a turn is running. Nothing here is saved to the conversation.</p>
          : resolvedEntries.map(entry => {
            const hasRunningTool = Boolean(entry.tools?.some(t => t.status === 'running'))
            return (
              <article key={entry.requestId} className="xv-btw__turn">
                <div className="xv-btw__q">{entry.question}</div>
                <div className="xv-btw__a">
                  {entry.tools && entry.tools.length > 0 && (
                    <div className="side-question__tools xv-btw__tools" aria-label="Read-only tools used">
                      {entry.tools.map((tool, i) => {
                        const fmt = formatSideQuestionToolLabel(tool)
                        return <span key={`${tool.name}:${tool.target ?? ''}:${i}`} className="side-question__tool-pill" data-status={tool.status} title={tool.target ? `${fmt.verb} ${tool.target}` : fmt.verb}><span className="side-question__tool-dot" aria-hidden="true" /><span className="side-question__tool-verb">{fmt.verb}</span>{fmt.target && <span className="side-question__tool-target">{fmt.target}</span>}</span>
                      })}
                    </div>
                  )}
                  {entry.status === 'streaming' && !entry.answer ? <span className="xv-btw__thinking side-question__thinking"><XerxesThinkingMark size={13} active /><span>{hasRunningTool ? 'Inspecting files…' : 'Thinking…'}</span></span>
                    : entry.answer ? <Markdown text={entry.answer} className="md--compact" tail={entry.status === 'streaming' ? '▍' : undefined} />
                    : entry.status === 'done' ? <p className="side-question__empty-reply">No response was returned.</p> : null}
                  {entry.status === 'error' && <p className="xv-btw__err" role="alert">{entry.error || 'Side question failed.'}</p>}
                  {entry.status === 'done' && entry.model && <span className="xv-btw__model side-question__model" title={entry.model}>{bareModelName(entry.model)}</span>}
                </div>
              </article>
            )
          })}
        {cardError && <p className="xv-btw__err" role="alert">{cardError}</p>}
      </div>
      <form className="xv-btw__form" onSubmit={e => void submit(e)}>
        <input ref={inputRef} className="xv-btw__input" aria-label="Ask a side question" placeholder={!online ? 'Connect to runtime first…' : resolvedEntries.length > 0 ? 'Ask a follow-up…' : 'Ask a side question…'} spellCheck={false} value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={e => { if (e.nativeEvent.isComposing && e.key === 'Enter') e.preventDefault() }} />
        <button type="submit" className="xv-btw__send" disabled={!online || streaming || !stripLeadingBtwPrefix(draft)} title="Ask side question (Enter)" aria-label="Send side question"><Icon name="arrowUp" size={14} /></button>
      </form>
    </section>
  )
}
