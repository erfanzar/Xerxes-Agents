// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { compactObj, trimStr } from '../../client/wireSchema.js'
import { focusComposer } from '../app/composerFocus.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import {
  $sideQuestionStore, applyBtwEvent, askSideQuestion, clearSideQuestions,
  getSideQuestionSliceForSession, parseSideQuestionInput, setSideQuestionModel, type SideQuestionEntry
} from '../app/sideQuestionStore.js'
import { $uiSessionId, $uiState } from '../app/uiStore.js'
import type { GatewayEvent, ModelOptionsResponse } from '../gatewayTypes.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { wrappedLines } from '../lib/virtualHeights.js'
import type { Theme } from '../theme.js'
import { DialogFooter, DialogHeader, InlineSearchRow, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { StreamingMarkdown } from './messageLine.js'
import { applyTextEditKey, clampIndex, consumeKey, decodePasteText, isPlainKey, stepIndex, useAliveRef } from './overlayKit.js'
import { OVERLAY_PANEL_SPECS, overlayPanelSize, windowItems } from './overlayLayout.js'
import { Box, Span, Text } from './primitives.js'

export interface SideQuestionModelOption { readonly id: string; readonly label: string; readonly provider?: string }

export function collectSideQuestionModelOptions(
  response: ModelOptionsResponse | null | undefined,
  sessionModel: string,
  selectedModel: string,
): readonly SideQuestionModelOption[] {
  const seen = new Set<string>()
  const out: SideQuestionModelOption[] = [{ id: '', label: sessionModel ? `Session default (${sessionModel})` : 'Session default' }]
  const add = (value: string | undefined, provider?: string) => {
    const id = trimStr(value)
    if (!id || seen.has(id)) return
    seen.add(id)
    out.push({ id, label: id, ...compactObj({ provider }) })
  }
  add(selectedModel); add(sessionModel); add(response?.model)
  for (const p of response?.providers ?? []) {
    const provider = p.name || p.slug
    add(p.configured_model, provider)
    for (const model of p.models ?? []) add(model, provider)
  }
  return out
}

export function filterSideQuestionModels(options: readonly SideQuestionModelOption[], query: string): readonly SideQuestionModelOption[] {
  const needle = query.trim()
  if (!needle) return options
  const ranked = fuzzyRank(options, needle, item => `${item.label} ${item.provider ?? ''}`)
  if (ranked.length > 0) return ranked.map(e => e.item)
  const lower = needle.toLowerCase()
  return options.filter(i => i.label.toLowerCase().includes(lower) || i.id.toLowerCase().includes(lower) || (i.provider?.toLowerCase().includes(lower) ?? false))
}

const formatSideQuestionError = (raw?: string) =>
  (raw || 'Side question failed.').replace(/^Client\s+custom:\s*/i, '').replace(/\s+/g, ' ').trim() || 'Side question failed.'

const formatSideTools = (tools: NonNullable<SideQuestionEntry['tools']>, settled = false) =>
  tools.map(tool => `[${tool.name}${tool.target ? ` ${tool.target}` : ''} ${settled ? '✓' : tool.status === 'running' ? '…' : tool.status === 'error' ? '!' : '✓'}]`).join(' ')

function estimateSideEntriesHeight(entries: readonly SideQuestionEntry[], innerWidth: number): number {
  const w = Math.max(20, innerWidth), bodyW = Math.max(16, w - 2)
  let rows = 0
  entries.forEach((e, idx) => {
    rows += Math.max(1, wrappedLines(`You  ${e.question}`, w))
    if (e.tools?.length) rows += Math.max(1, wrappedLines(formatSideTools(e.tools, true), bodyW))
    if (e.status === 'streaming' && !e.answer) rows += 1
    else if (e.answer) rows += Math.max(1, wrappedLines(e.answer, bodyW)) + (e.status === 'streaming' ? 1 : 0)
    if (e.status === 'error') rows += Math.max(1, wrappedLines(`! ${formatSideQuestionError(e.error)}`, bodyW))
    if (e.status === 'done' && e.model) rows += 1
    if (idx < entries.length - 1) rows += 1
  })
  return rows
}

function SideQuestionTurnRow({ entry, isLast, t }: { entry: SideQuestionEntry; isLast: boolean; t: Theme }) {
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={isLast ? 0 : 1}>
      <Text wrap="wrap"><Span bold color={t.color.accent}>{'You  '}</Span><Span bold color={t.color.text}>{entry.question}</Span></Text>
      <Box flexDirection="column" minWidth={0} paddingLeft={2}>
        {entry.tools?.length ? <Text color={t.ds.secondary} wrap="wrap">{formatSideTools(entry.tools)}</Text> : null}
        {entry.status === 'streaming' && !entry.answer ? <Text color={t.ds.secondary}>Thinking…</Text>
          : entry.answer ? <Box flexDirection="column" flexShrink={0}><StreamingMarkdown t={t} text={entry.answer} />{entry.status === 'streaming' ? <Text color={t.color.accent}>▍</Text> : null}</Box> : null}
        {entry.status === 'error' ? <Text color={t.color.warn} wrap="wrap">{`! ${formatSideQuestionError(entry.error)}`}</Text> : null}
        {entry.status === 'done' && entry.model ? <Text color={t.ds.meta} wrap="truncate-end">{entry.model}</Text> : null}
      </Box>
    </Box>
  )
}

export function SideQuestionOverlay({ sessionId, t }: { sessionId?: string | null; t: Theme }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const uiSid = useStore($uiSessionId), uiState = useStore($uiState), store = useStore($sideQuestionStore)
  const mainTurnBusy = uiState.busy, sessionModel = uiState.info?.model?.trim() ?? ''
  const sid = sessionId?.trim() || uiSid?.trim() || ''
  const slice = getSideQuestionSliceForSession(store, sid), entries = slice.entries
  const isStreaming = slice.activeRequestId !== null, selectedModel = slice.selectedModel ?? ''

  const size = overlayPanelSize(terminal, { ...OVERLAY_PANEL_SPECS.sideQuestion, maxHeight: 36, minHeight: 14 })
  const compact = size.width < 64 || size.height < 20
  const [composing, setComposing] = useState<boolean>(() => entries.length === 0)
  const [draft, setDraft] = useState(''), draftRef = useRef('')
  const [tailOffset, setTailOffset] = useState(0), [localError, setLocalError] = useState('')
  const [modelPickerOpen, setModelPickerOpen] = useState(false), [modelFilter, setModelFilter] = useState(''), filterRef = useRef('')
  const [modelCursor, setModelCursor] = useState(0), [modelChoices, setModelChoices] = useState<readonly SideQuestionModelOption[] | null>(null)
  const [loadingModels, setLoadingModels] = useState(false), [usingFallback, setUsingFallback] = useState(false)
  const scrollRef = useRef<ScrollBoxRenderable | null>(null), alive = useAliveRef()

  const setDraftVal = (next: string) => { draftRef.current = next; setDraft(next) }
  const setFilterVal = (next: string) => { filterRef.current = next; setModelFilter(next) }
  const editingFollowup = composing && draft.length > 0 && entries.length > 0

  const fallbackChoices = useMemo(() => collectSideQuestionModelOptions(null, sessionModel, selectedModel), [sessionModel, selectedModel])
  const availableModels = modelChoices ?? fallbackChoices
  const filteredModels = useMemo(() => filterSideQuestionModels(availableModels, modelFilter), [availableModels, modelFilter])

  useEffect(() => { if (entries.length === 0 && !composing && !modelPickerOpen) setComposing(true) }, [entries.length, composing, modelPickerOpen])
  useEffect(() => { setModelCursor(c => clampIndex(c, filteredModels.length)) }, [filteredModels.length])

  useEffect(() => {
    const gw = gateway?.gw as unknown as { on?: (e: string, fn: (ev: GatewayEvent) => void) => void; off?: (e: string, fn: (ev: GatewayEvent) => void) => void } | undefined
    if (!gw?.on || !gw?.off) return
    const onBtw = (ev: GatewayEvent) => {
      if (ev.type !== 'btw_event') return
      const eventSid = ev.payload?.session_id || ev.session_id || sid
      if (!sid || !eventSid || eventSid === sid) applyBtwEvent(ev.payload, sid)
    }
    gw.on('btw_event', onBtw)
    return () => { gw.off?.('btw_event', onBtw) }
  }, [gateway?.gw, sid])

  const closeOverlay = () => { patchOverlayState({ sideQuestion: false }); focusComposer() }
  const handleClear = () => { clearSideQuestions(sid); setDraftVal(''); setLocalError(''); setTailOffset(0); setModelPickerOpen(false); setComposing(true) }

  const openModelPicker = () => {
    setModelPickerOpen(true); setFilterVal('')
    setModelCursor(Math.max(0, availableModels.findIndex(item => item.id === selectedModel)))
    if (modelChoices || loadingModels) return
    if (!gateway) { setUsingFallback(true); setModelChoices(fallbackChoices); return }
    setLoadingModels(true)
    void gateway.rpc<ModelOptionsResponse>('model.options', {}, { reportError: false })
      .then(res => {
        if (!alive.current) return
        const choices = collectSideQuestionModelOptions(res, sessionModel, selectedModel)
        setModelChoices(choices); setModelCursor(Math.max(0, choices.findIndex(item => item.id === selectedModel)))
      })
      .catch(() => { if (alive.current) { setUsingFallback(true); setModelChoices(fallbackChoices) } })
      .finally(() => { if (alive.current) setLoadingModels(false) })
  }

  const commitModelSelection = (option: SideQuestionModelOption | undefined) => {
    if (option) setSideQuestionModel(option.id || undefined, sid)
    else if (filterRef.current.trim()) { const custom = filterRef.current.trim(); setSideQuestionModel(custom === 'default' ? undefined : custom, sid) }
    setModelPickerOpen(false); setFilterVal('')
  }

  const submitQuestion = () => {
    if (!gateway) { setLocalError('Connect to a daemon to ask a side question.'); return }
    const raw = draftRef.current.trim()
    if (isStreaming || !raw) return
    const parsed = parseSideQuestionInput(raw)
    setLocalError(''); setDraftVal('')
    if (!parsed.question && parsed.model) { setSideQuestionModel(parsed.model === 'default' ? undefined : parsed.model, sid); return }
    setTailOffset(0); setComposing(false)
    const explicitModel = parsed.model || selectedModel || undefined
    void askSideQuestion(gateway.rpc, { sessionId: sid, question: parsed.question, ...(explicitModel ? { model: explicitModel } : {}) })
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name, seq = event.sequence ?? ''
    if (modelPickerOpen) {
      consumeKey(event)
      if (key === 'escape') { setModelPickerOpen(false); setFilterVal(''); return }
      if (isAcceptKey(event)) { commitModelSelection(filteredModels[modelCursor]); return }
      if (key === 'up' || (key === 'tab' && event.shift)) { setModelCursor(i => stepIndex(i, -1, filteredModels.length, true)); return }
      if (key === 'down' || (key === 'tab' && !event.shift)) { setModelCursor(i => stepIndex(i, 1, filteredModels.length, true)); return }
      if (isPageUpKey(event) || isPageDownKey(event)) { setModelCursor(i => stepIndex(i, isPageUpKey(event) ? -6 : 6, filteredModels.length)); return }
      if (key === 'home' || key === 'end') { setModelCursor(key === 'home' ? 0 : Math.max(0, filteredModels.length - 1)); return }
      const edited = applyTextEditKey(filterRef.current, event)
      if (edited !== null) { setFilterVal(edited); setModelCursor(0) }
      return
    }
    if (key === 'escape') { consumeKey(event); if (editingFollowup) setComposing(false); else closeOverlay(); return }
    if (event.ctrl && key === 'l') { consumeKey(event); handleClear(); return }
    if ((event.meta || event.option) && key === 'm') { consumeKey(event); openModelPicker(); return }
    if (composing) {
      if (key === 'tab' && event.shift) { consumeKey(event); openModelPicker(); return }
      if (key === 'tab' && entries.length > 0 && !draftRef.current) { consumeKey(event); setComposing(false); return }
      if (isStreaming) return
      if (isAcceptKey(event)) { consumeKey(event); submitQuestion(); return }
      const edited = applyTextEditKey(draftRef.current, event)
      if (edited !== null) { consumeKey(event); setDraftVal(edited) }
      return
    }
    if (isPlainKey(event, 'm') || seq === 'm' || (key === 'tab' && event.shift)) { consumeKey(event); openModelPicker(); return }
    if (isPlainKey(event, 'c') || seq === 'c') { consumeKey(event); handleClear(); return }
    if (key === 'i' || isAcceptKey(event) || key === 'tab' || seq === '/') { consumeKey(event); setComposing(true); return }
    if (isPageUpKey(event) || isPageDownKey(event)) {
      consumeKey(event); const up = isPageUpKey(event)
      setTailOffset(p => Math.max(0, p + (up ? 6 : -6))); scrollRef.current?.scrollBy(up ? -6 : 6); return
    }
    if (key === 'home' || key === 'end') {
      consumeKey(event); setTailOffset(key === 'home' ? 999 : 0)
      scrollRef.current?.scrollTo(key === 'home' ? 0 : Number.MAX_SAFE_INTEGER); return
    }
    if (key === 'up' || key === 'down' || seq === 'k' || seq === 'j') {
      consumeKey(event); const up = key === 'up' || seq === 'k'
      setTailOffset(p => Math.max(0, p + (up ? 2 : -2))); scrollRef.current?.scrollBy(up ? -2 : 2)
    }
  })

  usePaste(event => {
    event.preventDefault(); event.stopPropagation()
    const text = decodePasteText(event.bytes, true)
    if (!text) return
    if (modelPickerOpen) { setFilterVal(filterRef.current + text); setModelCursor(0) }
    else if (composing && !isStreaming) setDraftVal(draftRef.current + text)
  })

  const activeModelLabel = selectedModel || (sessionModel ? `session (${sessionModel})` : 'session default')
  const drawerCap = Math.max(7, Math.min(14, terminal.height)), padTop = terminal.height >= 24 ? 1 : 0
  const pickerVisible = Math.max(3, Math.min(6, drawerCap - 6 - padTop))
  const pickerWindow = windowItems(filteredModels, modelCursor, Math.min(pickerVisible, Math.max(1, filteredModels.length)))
  const bodyChrome = (terminal.height >= 28 ? 3 : terminal.height >= 22 ? 2 : 1) + (localError ? 1 : 0) + (compact ? 2 : 4) + padTop
  const scrollBodyHeight = Math.min(Math.max(2, drawerCap - bodyChrome), Math.max(2, entries.length ? estimateSideEntriesHeight(entries, Math.max(24, terminal.width - 4)) : 0))
  const sideKeyboardHints: KeyboardHint[] = modelPickerOpen
    ? [{ key: '↑/↓', label: 'move' }, { key: 'Enter', label: 'select' }, { key: 'Esc', label: 'back' }]
    : composing
      ? [{ key: 'Enter', label: 'ask' }, { key: compact ? '⇧Tab' : 'Shift+Tab', label: 'model' }, { key: 'Ctrl+L', label: 'clear' }, ...(entries.length && !draft ? [{ key: 'Tab', label: 'browse' }] : []), { key: 'Esc', label: editingFollowup ? 'back' : 'close' }]
      : [{ key: 'Enter/i', label: 'ask' }, { key: 'm', label: 'model' }, { key: '↑/↓', label: 'scroll' }, { key: 'c', label: 'clear' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'close' }]

  return (
    <Box flexDirection="column" flexShrink={0} maxHeight={drawerCap} paddingLeft={1} paddingRight={1} paddingTop={padTop} width="100%">
      <DialogHeader
        subtitle={`Answers from the current conversation snapshot without interrupting or saving to chat · model: ${activeModelLabel}`}
        t={t}
        title={<>{'Side Question'}<Span color={t.ds.secondary}>{' · ephemeral · read-only'}</Span>{selectedModel ? <Span color={t.color.accent}>{` · ${selectedModel}`}</Span> : null}{mainTurnBusy ? <Span color={t.color.accent}>{' · main turn running'}</Span> : null}</>}
      />
      {localError ? <Text color={t.color.warn} wrap="truncate-end">{localError}</Text> : null}
      {modelPickerOpen ? (
        <Box flexDirection="column" flexShrink={0} minHeight={0}>
          <Box flexDirection="row" flexShrink={0} justifyContent="space-between" paddingX={1}>
            <Text wrap="truncate-end"><Span bold color={t.color.accent}>{'/ '}</Span><Span color={modelFilter ? t.color.text : t.ds.secondary}>{modelFilter || 'Type to filter models…'}</Span></Text>
            <Text color={t.ds.meta}>{loadingModels ? 'loading…' : `${filteredModels.length}/${availableModels.length}`}</Text>
          </Box>
          <Box flexDirection="column" flexShrink={1} minHeight={0} overflow="hidden">
            {usingFallback ? <Text color={t.color.warn} wrap="wrap">Catalog unavailable · fallback choices</Text> : null}
            {!filteredModels.length ? (
              <Box flexDirection="column" paddingX={1}><Text color={t.ds.secondary} wrap="truncate-end">{modelFilter.trim() ? `No matching catalog model — press Enter to use "${modelFilter.trim()}"` : 'No models available.'}</Text></Box>
            ) : pickerWindow.items.map((option, idx) => {
              const highlighted = pickerWindow.offset + idx === modelCursor, active = option.id === selectedModel
              return (
                <Box flexDirection="row" flexShrink={0} justifyContent="space-between" key={option.id || '__default__'} onClick={() => commitModelSelection(option)} paddingX={1}>
                  <Text bold={highlighted} color={highlighted ? t.color.accent : active ? t.ds.title : t.color.text} wrap="truncate-end">{`${highlighted ? '> ' : '  '}${active ? '✓ ' : '  '}${option.label}`}</Text>
                  {option.provider ? <Text color={t.ds.meta} wrap="truncate-end">{option.provider}</Text> : null}
                </Box>
              )
            })}
          </Box>
        </Box>
      ) : !entries.length ? (
        <Box flexDirection="column" flexShrink={0} paddingX={1}>
          <Text bold color={t.color.text} wrap="truncate-end">{'◇ Ephemeral side thread'}</Text>
          <Text color={t.ds.meta} wrap="truncate-end">Ask a quick question about this task or codebase (--model &lt;id&gt; or Shift+Tab to choose a model).</Text>
        </Box>
      ) : (
        <scrollbox contentOptions={{ flexDirection: 'column' }} height={scrollBodyHeight} ref={scrollRef} stickyScroll={tailOffset === 0} stickyStart="bottom" style={{ flexShrink: 1, minHeight: 1 }}>
          {entries.map((entry, idx) => <SideQuestionTurnRow entry={entry} isLast={idx === entries.length - 1} key={entry.requestId} t={t} />)}
        </scrollbox>
      )}
      {!modelPickerOpen ? (
        <Box flexDirection="column" flexShrink={0} marginTop={compact ? 0 : 1}>
          {composing ? (
            <InlineSearchRow padX={1} placeholder={isStreaming ? 'Answering side question…' : entries.length ? 'Ask a follow-up (or --model <id> <question>)…' : 'Ask a side question (--model <id> optional, never added to chat)…'} prefix="> " t={t} value={draft} width={Math.max(16, terminal.width - 2)} />
          ) : (
            <Box flexShrink={0} onMouseDown={() => setComposing(true)} paddingX={1}>
              <Text color={t.ds.secondary} wrap="truncate-end">{isStreaming ? 'Streaming answer… (Esc close — main turn continues)' : `> Press Enter or i to ask · m choose model (${activeModelLabel})`}</Text>
            </Box>
          )}
        </Box>
      ) : null}
      <DialogFooter t={t}><KeyboardFooter hints={sideKeyboardHints} padX={0} t={t} width={Math.max(12, terminal.width - 2)} /></DialogFooter>
    </Box>
  )
}
