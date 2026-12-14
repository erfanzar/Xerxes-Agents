// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactElement, type RefObject } from 'react'

import { CopyButton, copyToClipboard } from './CopyButton.js'
import { ActionDialog } from './ActionDialog.js'
import { useSideQuestionDraft } from './panelDrafts.js'
import { RailStarters, sideStarters } from './RailStarters.js'
import { T3Icon } from './T3Icons.js'
import { Icon } from './Icon.js'
import { Markdown } from './markdown.js'
import { PickerLayer, bareModelName } from './Overlays.js'
import {
  applyBtwEventPayload, formatSideQuestionToolLabel, parseSideQuestionSlashCommand,
  type SideQuestionSlashAction, type SideQuestionToolEvent, type SideQuestionTurn,
} from './sideQuestionState.js'
import { store, type Snapshot } from './store.js'
import type { ModelChoice } from './types.js'
import { QuestionProgress, SideQuestionActivity } from './SideQuestionActivity.js'

export {
  applyBtwEventPayload, formatSideQuestionToolLabel, parseSideQuestionSlashCommand,
  type SideQuestionSlashAction, type SideQuestionToolEvent, type SideQuestionTurn,
}

export interface SideQuestionModelOption { readonly id: string; readonly label: string; readonly provider: string }

export interface SideQuestionModelPickerProps {
  readonly models?: readonly ModelChoice[] | undefined
  readonly modelsLoading?: boolean | undefined
  readonly modelsError?: string | null | undefined
  readonly sessionModel?: string | undefined
  readonly selectedModel?: string | undefined
  readonly online?: boolean | undefined
  readonly compact?: boolean | undefined
  readonly defaultOpen?: boolean | undefined
  readonly triggerClassName?: string | undefined
  readonly onSelectModel?: ((model: string) => void) | undefined
  readonly onRequestModels?: (() => void) | undefined
}

export interface SideQuestionViewProps {
  readonly turns: readonly SideQuestionTurn[]
  readonly online: boolean
  readonly streaming: boolean
  readonly turnActive: boolean
  readonly draft: string
  readonly copied: 'idle' | 'copied' | 'failed'
  readonly models?: readonly ModelChoice[]
  readonly modelsLoading?: boolean
  readonly modelsError?: string | null
  readonly sessionModel?: string
  readonly selectedModel?: string
  readonly defaultModelPickerOpen?: boolean
  readonly onSelectModel?: (model: string) => void
  readonly onRequestModels?: () => void
  readonly onChangeDraft: (value: string) => void
  readonly onSubmit: (event?: FormEvent) => void
  readonly onClear: () => void
  readonly onCopyAll: () => void
}

const sideQuestionShortcutLabel = (): string =>
  typeof navigator === 'undefined' ? '⌘;' : /Mac|iPhone|iPad|iPod/i.test(`${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`) ? '⌘;' : 'Ctrl+;'

export function buildSideQuestionModelChoices(models: readonly ModelChoice[] | undefined, selectedModel: string): readonly SideQuestionModelOption[] {
  const seen = new Set<string>(), rows: SideQuestionModelOption[] = []
  for (const choice of models ?? []) {
    const id = choice.id.trim()
    if (!id || seen.has(id)) continue
    seen.add(id)
    const rawProvider = choice.provider?.trim() ?? ''
    rows.push({
      id,
      label: choice.label?.trim() || bareModelName(id),
      provider: rawProvider && rawProvider !== 'Models' ? rawProvider : id.includes('/') ? id.split('/')[0]! : '',
    })
  }
  const cleanSelected = selectedModel.trim()
  if (cleanSelected && !seen.has(cleanSelected)) {
    rows.unshift({ id: cleanSelected, label: bareModelName(cleanSelected), provider: cleanSelected.includes('/') ? cleanSelected.split('/')[0]! : 'custom' })
  }
  return rows
}

export function useSideQuestionModels(snap: Snapshot, onLoadModels?: () => void) {
  const autoLoadedRef = useRef(false)
  const online = snap.connection === 'online', selectedModel = snap.sideQuestionModel ?? '', storeSnap = store.getSnapshot()
  const nativeModels = snap.models.length > 0 ? snap.models : storeSnap.models
  const acpBinding = snap.acpBinding?.connected && snap.acpBinding.transport !== 'native' ? snap.acpBinding
    : storeSnap.acpBinding?.connected && storeSnap.acpBinding.transport !== 'native' ? storeSnap.acpBinding : null
  const acpModels = useMemo<ModelChoice[]>(() => acpBinding?.models?.map(i => ({ id: i.id, label: i.name || i.id, provider: acpBinding.name })) ?? [], [acpBinding?.models, acpBinding?.name])
  const models = acpBinding ? acpModels : nativeModels
  const effectiveSelectedModel = acpBinding && selectedModel && acpModels.length > 0 && !acpModels.some(e => e.id === selectedModel) ? '' : selectedModel
  const sessionModel = acpBinding?.current_model || snap.model
  const modelsLoading = acpBinding ? false : Boolean(snap.modelsLoading || storeSnap.modelsLoading)
  const modelsError = acpBinding ? null : (snap.modelsError ?? storeSnap.modelsError ?? null)

  useEffect(() => {
    if (!online || acpBinding) { autoLoadedRef.current = false; return }
    if (!models.length && !modelsLoading && !modelsError && !autoLoadedRef.current) {
      autoLoadedRef.current = true
      if (onLoadModels) onLoadModels()
      else void store.loadModels()
    }
  }, [online, acpBinding, models.length, modelsLoading, modelsError, onLoadModels])

  const requestModels = (): void => {
    if (!online || acpBinding) return
    if (onLoadModels) { onLoadModels(); return }
    void store.loadModels(models.length === 0)
  }
  return { online, acpBinding, models, effectiveSelectedModel, sessionModel, modelsLoading, modelsError, requestModels }
}

export function SideQuestionModelPicker({
  models, modelsLoading = false, modelsError = null, sessionModel = '', selectedModel = '',
  online = true, compact = false, defaultOpen = false, triggerClassName, onSelectModel, onRequestModels,
}: SideQuestionModelPickerProps): ReactElement {
  const [open, setOpen] = useState(defaultOpen), [query, setQuery] = useState(''), [customDraft, setCustomDraft] = useState('')
  const triggerRef = useRef<HTMLButtonElement>(null), popoverRef = useRef<HTMLDivElement>(null), searchInputRef = useRef<HTMLInputElement>(null)
  const cleanSelected = selectedModel.trim(), cleanSession = sessionModel.trim(), sessionModelShort = cleanSession ? bareModelName(cleanSession) : 'active'
  const modelOptions = useMemo(() => buildSideQuestionModelChoices(models, cleanSelected), [models, cleanSelected])
  const activeChoice = useMemo(() => (cleanSelected ? modelOptions.find(o => o.id === cleanSelected) : undefined), [modelOptions, cleanSelected])
  const triggerLabel = cleanSelected ? activeChoice?.label ?? bareModelName(cleanSelected) : cleanSession ? modelOptions.find(o => o.id === cleanSession)?.label || sessionModelShort : 'Session default'
  const showSearch = modelOptions.length > 6, needle = query.trim().toLowerCase()
  const filteredOptions = useMemo(() => !needle ? modelOptions : modelOptions.filter(o => o.id.toLowerCase().includes(needle) || o.label.toLowerCase().includes(needle) || o.provider.toLowerCase().includes(needle)), [modelOptions, needle])
  const showSessionDefault = !needle || 'session default'.includes(needle) || cleanSession.toLowerCase().includes(needle) || sessionModelShort.toLowerCase().includes(needle)

  useLayoutEffect(() => {
    if (!open || typeof window === 'undefined') return
    const popup = popoverRef.current, anchor = triggerRef.current
    if (!popup || !anchor) return
    const place = (): void => {
      const rect = anchor.getBoundingClientRect()
      popup.style.position = 'fixed'; popup.style.right = 'auto'; popup.style.bottom = 'auto'
      popup.style.maxWidth = 'calc(100vw - 24px)'; popup.style.maxHeight = `${Math.max(160, window.innerHeight - 24)}px`
      const w = popup.getBoundingClientRect().width || 284, h = popup.getBoundingClientRect().height || 240
      const left = Math.max(12, Math.min(compact ? rect.right - w : rect.left, window.innerWidth - w - 12))
      const aboveTop = rect.top - h - 6, belowTop = rect.bottom + 6
      const top = aboveTop >= 12 ? aboveTop : belowTop + h <= window.innerHeight - 12 ? belowTop : Math.max(12, Math.min(aboveTop, window.innerHeight - h - 12))
      popup.style.left = `${left}px`; popup.style.top = `${top}px`
    }
    place()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(place) : null
    observer?.observe(popup); observer?.observe(anchor)
    window.addEventListener('resize', place); window.addEventListener('scroll', place, true)
    return () => { observer?.disconnect(); window.removeEventListener('resize', place); window.removeEventListener('scroll', place, true) }
  }, [open, compact, filteredOptions.length, modelsLoading])

  useEffect(() => { if (open) (showSearch ? searchInputRef.current : popoverRef.current)?.focus() }, [open, showSearch])
  useEffect(() => {
    if (!open || typeof window === 'undefined') return
    const onEscape = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setOpen(false); triggerRef.current?.focus() } }
    window.addEventListener('keydown', onEscape, true)
    return () => window.removeEventListener('keydown', onEscape, true)
  }, [open])

  const close = () => { setOpen(false); triggerRef.current?.focus() }
  const pick = (id: string) => { onSelectModel?.(id); setOpen(false); setQuery(''); setCustomDraft(''); triggerRef.current?.focus() }
  const applyCustom = () => { const c = customDraft.trim(); if (c) pick(c) }
  const toggleOpen = () => { if (open) { setOpen(false); return }; setQuery(''); setCustomDraft(''); setOpen(true); onRequestModels?.() }

  return <>
    <button ref={triggerRef} type="button" className={`side-question__model-btn${cleanSelected ? ' is-custom' : ''}${triggerClassName ? ` ${triggerClassName}` : ''}`} aria-label="Side question model" aria-haspopup="dialog" aria-expanded={open} title={cleanSelected ? `Side question model: ${cleanSelected} (change without affecting main chat)` : `Side question model: Session default (${sessionModelShort})`} onClick={toggleOpen}>
      <Icon name="spark" size={compact ? 10 : 11} /><span className="side-question__model-label">{triggerLabel}</span><span className="side-question__model-caret" aria-hidden="true"><Icon name="caretDown" size={9} /></span>
    </button>
    {open && (
      <PickerLayer>
        <div className="backdrop backdrop--clear" onClick={close} />
        <div ref={popoverRef} className="btw-model-pop" role="dialog" aria-label="Side question model" tabIndex={-1} onKeyDown={(e: KeyboardEvent<HTMLDivElement>) => {
          if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); return }
          if (e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'Home' || e.key === 'End') {
            if ((e.target as HTMLElement | null)?.classList.contains('btw-model-pop__custom-input')) return
            const items = Array.from(popoverRef.current?.querySelectorAll<HTMLButtonElement>('[role="option"]') ?? [])
            if (!items.length) return
            e.preventDefault()
            const cur = items.indexOf(document.activeElement as HTMLButtonElement)
            items[e.key === 'Home' ? 0 : e.key === 'End' ? items.length - 1 : e.key === 'ArrowDown' ? (cur < 0 ? 0 : (cur + 1) % items.length) : (cur <= 0 ? items.length - 1 : cur - 1)]?.focus()
          }
        }}>
          <header className="btw-model-pop__head"><span className="btw-model-pop__title">Side question model</span><button type="button" className="btw-model-pop__close" aria-label="Close side question model picker" onClick={close}><Icon name="close" size={11} /></button></header>
          {showSearch && <label className="btw-model-pop__search"><Icon name="search" size={12} /><input ref={searchInputRef} type="search" className="btw-model-pop__filter" aria-label="Filter side question models" placeholder="Filter models…" spellCheck={false} value={query} onChange={e => setQuery(e.target.value)} /></label>}
          <div className="btw-model-pop__list" role="listbox" aria-label="Available side question models">
            {showSessionDefault && (
              <button type="button" role="option" aria-selected={!cleanSelected} className={`btw-model-pop__item btw-model-pop__item--default${!cleanSelected ? ' is-active' : ''}`} title={`Follow the active session model (${sessionModelShort})`} onClick={() => pick('')}>
                <span className="btw-model-pop__check" aria-hidden="true">{!cleanSelected ? <Icon name="check" size={12} /> : null}</span>
                <span className="btw-model-pop__name">Session default</span><span className="btw-model-pop__tag">{sessionModelShort}</span>
              </button>
            )}
            {showSessionDefault && (filteredOptions.length > 0 || modelsLoading) && <div className="btw-model-pop__sep" role="separator" />}
            {modelsLoading && !modelOptions.length && <p className="btw-model-pop__status" role="status">Loading models…</p>}
            {!modelsLoading && !modelOptions.length && <p className="btw-model-pop__empty">{modelsError || (online ? 'No discovered models yet. Enter a custom model ID below.' : 'Offline. Enter a custom model ID below.')}</p>}
            {!filteredOptions.length && modelOptions.length > 0 && <p className="btw-model-pop__empty">No matching models. Enter a custom model ID below.</p>}
            {filteredOptions.map(opt => {
              const isActive = cleanSelected === opt.id
              return <button key={opt.id} type="button" role="option" aria-selected={isActive} className={`btw-model-pop__item${isActive ? ' is-active' : ''}`} title={opt.id} onClick={() => pick(opt.id)}>
                <span className="btw-model-pop__check" aria-hidden="true">{isActive ? <Icon name="check" size={12} /> : null}</span>
                <span className="btw-model-pop__name">{opt.label}</span>{opt.provider && <span className="btw-model-pop__tag">{opt.provider}</span>}
              </button>
            })}
          </div>
          <div className="btw-model-pop__custom">
            <input type="text" className="btw-model-pop__custom-input" aria-label="Custom side question model ID" placeholder="Custom model ID…" spellCheck={false} value={customDraft} onChange={e => setCustomDraft(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); applyCustom() } else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close() } }} />
            <button type="button" className="btw-model-pop__custom-submit" aria-label="Apply custom side question model" title="Use custom model ID (↵)" disabled={!customDraft.trim()} onClick={applyCustom}><Icon name="enter" size={12} /></button>
          </div>
        </div>
      </PickerLayer>
    )}
  </>
}

export const SIDE_QUESTION_SCROLL_PIN_THRESHOLD = 48

export function isSideQuestionNearBottom(metrics: { readonly scrollTop: number; readonly clientHeight: number; readonly scrollHeight: number }, threshold = SIDE_QUESTION_SCROLL_PIN_THRESHOLD): boolean {
  const maxTop = Math.max(0, metrics.scrollHeight - metrics.clientHeight)
  return maxTop <= 2 || maxTop - Math.min(Math.max(0, metrics.scrollTop), maxTop) <= threshold
}

export function useSideQuestionScrollPin(
  elRef: RefObject<HTMLDivElement | null>,
  turnsCount: number,
  tailDep: unknown,
  threshold = SIDE_QUESTION_SCROLL_PIN_THRESHOLD,
): { readonly pinned: boolean; readonly jumpToLatest: () => void } {
  const pinnedRef = useRef(true), lastScrollTopRef = useRef(0), prevLenRef = useRef(turnsCount)
  const [pinned, setPinned] = useState(true)
  const setPinnedState = (next: boolean) => { if (pinnedRef.current !== next) { pinnedRef.current = next; setPinned(next) } }

  useEffect(() => {
    const el = elRef.current
    if (!el) return
    const onWheel = (e: WheelEvent) => { if (e.deltaY < 0 && el.scrollHeight > el.clientHeight + 2) setPinnedState(false) }
    const onScroll = () => {
      const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
      const clampedTop = Math.min(Math.max(0, el.scrollTop), maxTop), clampedPrev = Math.min(Math.max(0, lastScrollTopRef.current), maxTop)
      lastScrollTopRef.current = clampedTop
      if (maxTop <= 2 || maxTop - clampedTop <= 2) setPinnedState(true)
      else if (clampedTop < clampedPrev - 1) setPinnedState(false)
      else if (clampedTop > clampedPrev && (threshold === SIDE_QUESTION_SCROLL_PIN_THRESHOLD ? isSideQuestionNearBottom(el, SIDE_QUESTION_SCROLL_PIN_THRESHOLD) : isSideQuestionNearBottom(el, threshold))) setPinnedState(true)
    }
    el.addEventListener('wheel', onWheel, { passive: true }); el.addEventListener('scroll', onScroll, { passive: true })
    return () => { el.removeEventListener('wheel', onWheel); el.removeEventListener('scroll', onScroll) }
  }, [elRef, threshold])

  useEffect(() => {
    const el = elRef.current
    if (!el) return
    if (turnsCount === 0 || turnsCount > prevLenRef.current) setPinnedState(true)
    prevLenRef.current = turnsCount
    if (!turnsCount) { el.scrollTop = 0; lastScrollTopRef.current = 0; return }
    if (pinnedRef.current) { el.scrollTop = el.scrollHeight; lastScrollTopRef.current = el.scrollTop }
  }, [elRef, turnsCount, tailDep])

  return {
    pinned,
    jumpToLatest: () => { const el = elRef.current; setPinnedState(true); if (el) { el.scrollTop = el.scrollHeight; lastScrollTopRef.current = el.scrollTop } },
  }
}

export function SideQuestionView({
  turns, online, streaming, turnActive, draft, copied, models, modelsLoading = false, modelsError = null,
  sessionModel = '', selectedModel = '', defaultModelPickerOpen = false, onSelectModel, onRequestModels,
  onChangeDraft, onSubmit, onClear, onCopyAll,
}: SideQuestionViewProps): ReactElement {
  const [confirmClear, setConfirmClear] = useState(false)
  const threadRef = useRef<HTMLDivElement>(null), inputRef = useRef<HTMLTextAreaElement>(null)
  const lastTurn = turns.at(-1)
  const tailKey = lastTurn ? `${lastTurn.requestId}:${lastTurn.status}:${lastTurn.answer.length}:${lastTurn.tools?.length ?? 0}` : ''
  const { pinned, jumpToLatest } = useSideQuestionScrollPin(threadRef, turns.length, tailKey)
  const hasDraft = Boolean(draft.trim())

  const responses = useMemo(() => turns.map(turn => {
    const model = models?.find(o => o.id === turn.model)?.label || (turn.model && bareModelName(turn.model))
    return (
      <article key={turn.requestId} className="side-question__turn" data-status={turn.status}>
        <h3 className="question-title">{turn.question}</h3>
        <div className="side-question__a">
          <SideQuestionActivity turn={turn} />
          {turn.status !== 'streaming' && turn.answer && (
            <div className="question-byline"><T3Icon name="sparkles" size={15} /><span title={turn.model}>{model || 'Answer'}</span><CopyButton icon text={turn.answer} label="Copy answer" /></div>
          )}
          {turn.answer ? <Markdown text={turn.answer} className="md--agent side-question__md" tail={turn.status === 'streaming' ? '▍' : undefined} />
            : turn.status === 'done' ? <p className="side-question__empty-reply">No response was returned.</p> : null}
          {turn.status === 'error' && <p className="side-question__error studio-error" role="alert">{turn.error || 'Side question failed'}</p>}
          {(turn.status === 'error' || (turn.status === 'done' && !turn.answer)) && (
            <button className="btn aside-retry" type="button" disabled={hasDraft} onClick={() => { onChangeDraft(turn.question); inputRef.current?.focus() }}>Edit question</button>
          )}
          {turn.status === 'streaming' && <QuestionProgress turn={turn} model={model} online={online} />}
        </div>
      </article>
    )
  }), [turns, models, hasDraft, onChangeDraft, online])

  return (
    <section className="side-question" aria-label="Side question" data-empty={!turns.length || undefined}>
      {confirmClear && !!turns.length && <ActionDialog title="Clear side questions?" confirmLabel="Clear thread" destructive disabled={streaming} onCancel={() => setConfirmClear(false)} onConfirm={() => { setConfirmClear(false); onClear() }}><p>Remove the questions and answers from this side thread? The main conversation will stay unchanged.</p></ActionDialog>}
      {!turns.length && <div className="aside-intro"><h3>Ask a side question</h3><p>Ask about the code or this conversation without interrupting the main task.</p></div>}
      <div className="side-question__thread" ref={threadRef} role="log" aria-label="Side question responses">{responses}</div>
      {turns.length > 0 && !pinned && <button type="button" className="rsec__text side-question__jump" aria-label="Jump to latest side question output" onClick={jumpToLatest}><Icon name="arrowDown" size={11} /> Latest</button>}
      <form className="side-question__composer" aria-label="Ask a side question" onSubmit={onSubmit}>
        <div className="side-question__composer-box">
          <textarea
            ref={inputRef} rows={turns.length ? 1 : 2} className="side-question__input" aria-label="Side question prompt" aria-describedby="side-question-history-note"
            placeholder={!online ? 'Connect to workspace runtime…' : streaming ? 'Draft a follow-up…' : turns.length ? 'Ask a follow-up…' : 'What would you like to know?'}
            value={draft} onChange={e => onChangeDraft(e.target.value)}
            onKeyDown={(e: KeyboardEvent<HTMLTextAreaElement>) => {
              if (e.nativeEvent.isComposing) return
              if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (online && !streaming && draft.trim()) onSubmit() }
              else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); e.currentTarget.blur() }
            }}
          />
          <div className="side-question__toolbar">
            <SideQuestionModelPicker models={models} modelsLoading={modelsLoading} modelsError={modelsError} sessionModel={sessionModel} selectedModel={selectedModel} online={online} defaultOpen={defaultModelPickerOpen} onSelectModel={onSelectModel} onRequestModels={onRequestModels} />
            {streaming && draft.trim() && <span role="status" className="question-held">Send after reply</span>}
            <button type="submit" className="side-question__send" aria-label="Send side question" title={streaming ? 'Wait for the reply before sending' : 'Send side question (⏎)'} disabled={!online || streaming || !draft.trim()}><Icon name="arrowUp" size={14} /></button>
          </div>
        </div>
        <div className="question-footer">
          <span id="side-question-history-note" title={turnActive ? 'Main task continues while you ask here.' : 'Side questions stay out of chat history.'}><T3Icon name="shieldCheck" size={14} /><span>Read-only</span><span className="question-history">Not added to chat history</span></span>
          {turns.length ? (
            <div className="question-actions">
              <button type="button" className="rsec__icon" aria-label="Copy side question thread" title="Copy thread" onClick={onCopyAll}><T3Icon name={copied === 'copied' ? 'check' : 'copy'} size={14} /></button>
              <button type="button" className="rsec__icon" aria-label="Clear side questions" title="Clear thread" disabled={streaming} onClick={() => setConfirmClear(true)}><T3Icon name="trash" size={14} /></button>
            </div>
          ) : <kbd title="Toggle Side Question panel">{sideQuestionShortcutLabel()}</kbd>}
        </div>
        {copied !== 'idle' && <p className="aside-copy-status" role="status">{copied === 'copied' ? 'Thread copied' : 'Could not copy the thread. Try again.'}</p>}
      </form>
      {!turns.length && <div className="side-question__empty"><h4>Try a question</h4><RailStarters items={sideStarters} draft={draft} choose={p => { onChangeDraft(p); inputRef.current?.focus() }} /></div>}
    </section>
  )
}

export interface SideQuestionPanelProps {
  readonly snap: Snapshot
  readonly initialDraft?: string
  readonly defaultModelPickerOpen?: boolean
  readonly onAsk?: (question: string, model?: string) => Promise<boolean> | boolean
  readonly onClear?: () => void
  readonly onSelectModel?: (model: string) => void
  readonly onLoadModels?: () => void
}

export function SideQuestionPanel({ snap, initialDraft = '', defaultModelPickerOpen = false, onAsk, onClear, onSelectModel, onLoadModels }: SideQuestionPanelProps): ReactElement {
  const { text: draft, write: setDraft, restore } = useSideQuestionDraft(snap, initialDraft)
  const [copied, setCopied] = useState<'idle' | 'copied' | 'failed'>('idle')
  const copiedTimer = useRef<ReturnType<typeof setTimeout>>(undefined)
  useEffect(() => () => clearTimeout(copiedTimer.current), [])
  const turns = snap.sideQuestionTurns ?? [], streaming = Boolean(snap.sideQuestionStreaming)
  const { online, models, effectiveSelectedModel, sessionModel, modelsLoading, modelsError, requestModels } = useSideQuestionModels(snap, onLoadModels)

  const submit = async (e?: FormEvent): Promise<void> => {
    e?.preventDefault()
    const clean = draft.trim()
    if (!clean || !online || streaming) return
    setDraft('')
    const ok = await (onAsk ? onAsk(clean, effectiveSelectedModel.trim() || undefined) : store.askSideQuestion(clean, effectiveSelectedModel.trim() || undefined))
    if (!ok) restore(draft)
  }
  const copyAll = (): void => {
    const formatted = turns.map(t => `Q: ${t.question}\n\n${t.answer || t.error || ''}`.trim()).join('\n\n---\n\n')
    if (!formatted) return
    void copyToClipboard(formatted).then(ok => { setCopied(ok ? 'copied' : 'failed'); clearTimeout(copiedTimer.current); copiedTimer.current = setTimeout(() => setCopied('idle'), 1400) })
  }

  return (
    <SideQuestionView
      key={snap.sessionKey}
      turns={turns} online={online} streaming={streaming} turnActive={snap.turnActive} draft={draft} copied={copied}
      models={models} modelsLoading={modelsLoading} modelsError={modelsError} sessionModel={sessionModel}
      selectedModel={effectiveSelectedModel} defaultModelPickerOpen={defaultModelPickerOpen}
      onSelectModel={m => (onSelectModel ? onSelectModel(m) : store.setSideQuestionModel(m))} onRequestModels={requestModels}
      onChangeDraft={setDraft} onSubmit={e => void submit(e)} onClear={() => (onClear ? onClear() : store.clearSideQuestion())} onCopyAll={copyAll}
    />
  )
}
