// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import type { Lesson } from '../../memory/lessons.js'
import type { StoredReflectionProposal } from '../../runtime/reflection.js'
import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiTheme, getUiState } from '../app/uiStore.js'
import { applyLearningCounts } from '../app/useLearningSync.js'
import type { LearningListResponse, LearningReviewParams, LearningReviewResponse } from '../gatewayTypes.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import { FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { applyTextEditKey, clampIndex, consumeKey, decodePasteText, isPlainKey, stepIndex } from './overlayKit.js'
import { windowItems } from './overlayLayout.js'
import { Box, Span, Text } from './primitives.js'

type ReviewRow = { target: 'proposal'; item: StoredReflectionProposal } | { target: 'lesson'; item: Lesson }
const rowStatus = (row: ReviewRow) => (row.target === 'proposal' ? row.item.status : row.item.reviewStatus)
const rowLabel = (row: ReviewRow) => (row.target === 'proposal' ? row.item.proposal.target : row.item.cue)

function formatOutcome(outcome: unknown): string {
  if (!outcome || typeof outcome !== 'object') return String(outcome ?? '')
  const entries = Object.entries(outcome as Record<string, unknown>).filter(([, v]) => v !== undefined && v !== null && v !== '')
  if (!entries.length) return 'Recorded'
  return entries.map(([k, v]) => {
    const label = k.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/_/g, ' ')
    const val = typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean' ? String(v)
      : Array.isArray(v) ? v.map(String).join(', ')
      : Object.entries(v as Record<string, unknown>).map(([ik, iv]) => `${ik}=${String(iv)}`).join(', ')
    return `${label}: ${val}`
  }).join('\n')
}

/** Full, plain-text evidence and content, never Markdown-rendered executable instructions. */
export function learningDetail(row: ReviewRow): string {
  if (row.target === 'lesson') {
    const it = row.item
    const ev = it.evidence.kind === 'test' ? `${it.evidence.command} · exit ${it.evidence.exitCode}\n${it.evidence.summary}`
      : it.evidence.kind === 'shared' ? `Shared from ${it.evidence.host} via ${it.evidence.source}\n${it.evidence.summary}`
      : `${it.evidence.toolName}\n${it.evidence.summary}`
    return `Cue: ${it.cue}\nStatus: ${it.reviewStatus}\nConfidence: ${it.confidence}\n\nLESSON\n${it.lesson}\n\nEVIDENCE\n${ev}`
  }
  const it = row.item, p = it.proposal
  const body = p.kind === 'agent_update' ? p.agent.yaml
    : p.kind === 'plugin_idea' ? `Idea only; no code is written.\n${p.plugin.description}`
    : `DESCRIPTION\n${p.skill.description}\n\nINSTRUCTIONS\n${p.skill.instructions}${Object.entries(p.skill.files ?? {}).map(([f, txt]) => `\n\nFile: ${f}\n${txt}`).join('')}`
  return `${p.kind} ${p.target}\nStatus: ${it.status}\n\nRATIONALE\n${p.rationale}\n\nQUOTED EVIDENCE\n${p.evidence.map(l => `> ${l}`).join('\n')}\n\nPROPOSED CONTENT\n${body}`
    + (it.reason ? `\n\nREASON\n${it.reason}` : '') + (it.outcome ? `\n\nOUTCOME\n${formatOutcome(it.outcome)}` : '') + (it.hint ? `\n\n${it.hint}` : '')
}

/** A modal projection over the transcript. Closing never replaces history or the composer. */
export function LearningOverlay() {
  const { rpc } = useGateway(), t = useStore($uiTheme), sid = useStore($uiSessionId), terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(12, Math.floor(terminal.height)), innerWidth = Math.max(16, fullWidth - 4)
  const [data, setData] = useState<Extract<LearningListResponse, { ok: true }> | null>(null)
  const [tab, setTab] = useState<'proposal' | 'lesson'>('proposal'), [selected, setSelected] = useState(0), [detail, setDetail] = useState(false)
  const [reasonAction, setReasonAction] = useState<'reject' | 'rollback' | null>(null), [reason, setReason] = useState('')
  const [message, setMessage] = useState(''), [error, setError] = useState(''), [busy, setBusy] = useState(false)
  const actionLock = useRef(false), epoch = useRef(0), scroll = useRef<ScrollBoxRenderable | null>(null)
  const rows: ReviewRow[] = tab === 'proposal' ? (data?.proposals ?? []).map(item => ({ target: 'proposal', item })) : (data?.lessons ?? []).map(item => ({ target: 'lesson', item }))
  const selectedIndex = clampIndex(selected, rows.length), row = rows[selectedIndex]
  const pending = Boolean(row && rowStatus(row) === 'pending'), canRollback = row?.target === 'lesson' && row.item.reviewStatus === 'approved'

  const refresh = useCallback(async (token: number) => {
    const res = await rpc<LearningListResponse>('learning.list', sid ? { session_key: sid } : {}, { reportError: false })
    if (token !== epoch.current || getUiState().sid !== sid) return
    if (!res?.ok) throw new Error(res?.error || 'No learning list response; retry with Ctrl+R.')
    setData(res); applyLearningCounts(res.workspace, res.counts)
  }, [rpc, sid])

  useEffect(() => {
    const token = ++epoch.current
    actionLock.current = false; setBusy(false); setData(null); setSelected(0); setDetail(false); setReasonAction(null); setError(''); setMessage('')
    void refresh(token).catch(e => { if (token === epoch.current) setError(rpcErrorMessage(e)) })
    return () => { ++epoch.current }
  }, [refresh])

  const review = async (action: LearningReviewParams['action']) => {
    if (!row || actionLock.current || (action === 'rollback' ? !canRollback : !pending)) return
    if (action !== 'approve' && !reason.trim()) { setError('Reason required'); return }
    actionLock.current = true; setBusy(true); setError(''); const token = epoch.current
    try {
      const res = await rpc<LearningReviewResponse>('learning.review', { ...(sid ? { session_key: sid } : {}), target: row.target, id: row.item.id, action, ...(action === 'approve' ? {} : { reason: reason.trim() }) }, { reportError: false })
      if (token !== epoch.current || getUiState().sid !== sid) return
      if (!res) throw new Error('No review response; refresh before retrying.')
      setMessage(res.report || (res.ok ? 'Review saved' : 'Review refused'))
      if (!res.ok) setError(res.error || 'Review refused'); else { setReasonAction(null); setReason('') }
      await refresh(token)
    } catch (e) { if (token === epoch.current) setError(rpcErrorMessage(e)) }
    finally { if (token === epoch.current) { actionLock.current = false; setBusy(false) } }
  }

  useKeyboard(event => {
    const key = event.name
    consumeKey(event)
    if (key === 'escape') { if (reasonAction) { setReasonAction(null); setReason('') } else if (detail) setDetail(false); else patchOverlayState({ learning: false }); return }
    if (busy) return
    if (reasonAction) {
      if (isAcceptKey(event)) { void review(reasonAction); return }
      setReason(prev => applyTextEditKey(prev, event) ?? prev)
      return
    }
    if (key === 'tab') { setTab(tab === 'proposal' ? 'lesson' : 'proposal'); setSelected(0); setDetail(false) }
    else if (event.ctrl && key === 'r') { const token = ++epoch.current; setError(''); void refresh(token).catch(e => { if (token === epoch.current) setError(rpcErrorMessage(e)) }) }
    else if (isAcceptKey(event)) setDetail(!detail)
    else if (isPlainKey(event) && !event.shift && key === 'a' && pending) void review('approve')
    else if (isPlainKey(event) && !event.shift && ((key === 'r' && pending) || (key === 'b' && canRollback))) { setReasonAction(key === 'r' ? 'reject' : 'rollback'); setReason(''); setError('') }
    else if (detail) {
      if (key === 'up' || key === 'down') scroll.current?.scrollBy(key === 'up' ? -1 : 1)
      if (isPageUpKey(event) || isPageDownKey(event)) scroll.current?.scrollBy((isPageUpKey(event) ? -1 : 1) * Math.max(1, fullHeight - 8))
      if (key === 'home' || key === 'end') scroll.current?.scrollTo(key === 'home' ? 0 : 1_000_000)
    } else if (key === 'up' || key === 'down') setSelected(stepIndex(selectedIndex, key === 'up' ? -1 : 1, rows.length))
    else if (key === 'home' || key === 'end') setSelected(key === 'home' ? 0 : Math.max(0, rows.length - 1))
  })
  usePaste(event => {
    if (!reasonAction || busy) return
    event.preventDefault(); event.stopPropagation()
    const pasted = decodePasteText(event.bytes, true)
    if (pasted) setReason(prev => prev + pasted)
  })

  const win = windowItems(rows, selectedIndex, Math.max(1, fullHeight - 11))
  const statusColor = (s: string) => (s === 'applied' || s === 'approved' ? t.color.ok : s === 'pending' ? t.color.brandGold : s === 'rejected' || s === 'failed' || s === 'rolled_back' ? t.color.warn : t.ds.meta)
  const actionHints: KeyboardHint[] = pending ? [{ key: 'a', label: 'approve' }, { key: 'r', label: 'reject' }] : canRollback ? [{ key: 'b', label: 'rollback' }] : []
  const hints: KeyboardHint[] = busy ? [{ key: 'Saving…', label: '' }, { key: 'Esc', label: 'back' }]
    : [...(reasonAction ? [{ key: 'Enter', label: 'save' }] : detail ? [{ key: '↑↓', label: 'scroll' }, { key: '⌃b/⌃f', label: 'page' }, ...actionHints] : [{ key: 'Tab', label: 'section' }, { key: '↑↓', label: 'move' }, { key: 'Enter', label: 'details' }, ...actionHints]), { key: 'Esc', label: detail || reasonAction ? 'back' : 'close' }]
  return (
    <FullScreenCanvasShell footer={<Box flexDirection="column" flexShrink={0} paddingBottom={fullHeight >= 24 && fullHeight < 26 ? 1 : 0} width="100%"><KeyboardFooter hints={hints} padX={0} t={t} width={innerWidth} /></Box>} t={t} title="What Xerxes learned" {...(innerWidth >= 56 ? { titleMeta: `Proposals ${data?.proposals.length ?? 0} · Lessons ${data?.lessons.length ?? 0}` } : {})}>
      <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden" width="100%">
        {(['proposal', 'lesson'] as const).map(id => <Box backgroundColor={tab === id ? t.ds.selected : undefined} flexShrink={0} key={id} onClick={() => { setTab(id); setSelected(0); setDetail(false) }} paddingX={1}><Text bold={tab === id} color={tab === id ? t.color.accent : t.ds.meta} wrap="truncate-end">{`${tab === id ? '> ' : ''}${id === 'proposal' ? `Proposals ${data?.proposals.length ?? 0}` : `Lessons ${data?.lessons.length ?? 0}`}`}</Text></Box>)}
      </Box>
      {fullWidth >= 60 ? <Text color={t.ds.meta}>Nothing applies without your approval. /xerxes help: typed subcommands.</Text> : null}
      {detail && (row || message || error) ? (
        <scrollbox contentOptions={{ flexDirection: 'column' }} key={row ? `${row.target}:${row.item.id}` : 'review-report'} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, marginTop: fullHeight >= 24 ? 1 : 0 }}>
          <Text color={t.color.text} wrap="wrap">{[row ? learningDetail(row) : '', message ? `REVIEW REPORT\n${message}` : '', error ? `ERROR\n${error}` : ''].filter(Boolean).join('\n\n')}</Text>
        </scrollbox>
      ) : (
        <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingTop={fullHeight >= 24 ? 1 : 0}>
          {!data ? <Text color={t.ds.meta}>{error ? 'List unavailable · Ctrl+R retry' : 'Loading…'}</Text> : !rows.length ? <Text color={t.ds.meta}>Nothing here to review.</Text>
            : win.items.map((item, i) => { const sel = selectedIndex === win.offset + i, st = rowStatus(item); return <Box backgroundColor={sel ? t.ds.selected : undefined} flexShrink={0} key={item.item.id} onClick={() => setSelected(win.offset + i)} paddingX={1}><Text wrap="truncate-end"><Span bold={sel} color={sel ? t.color.accent : t.color.text}>{`${sel ? '> ' : '  '}${rowLabel(item)}`}</Span><Span color={t.ds.separator}>{' · '}</Span><Span color={statusColor(st)}>{st}</Span></Text></Box> })}
        </Box>
      )}
      {reasonAction ? <Box flexDirection="column" flexShrink={0} marginTop={fullHeight >= 24 ? 1 : 0}><Text color={t.color.warn}>{reasonAction === 'reject' ? 'Reject reason (required)' : 'Rollback reason (required)'}</Text><Box backgroundColor={t.ds.selected} flexShrink={0} paddingX={1} width="100%"><Text wrap="truncate-end">{reason ? <><Span color={t.color.text}>{reason}</Span>{!busy ? <Span color={t.color.accent}>▎</Span> : null}</> : <Span color={t.ds.meta}>Reason required</Span>}</Text></Box></Box> : null}
      {!detail && (message || error) ? <scrollbox contentOptions={{ flexDirection: 'column' }} style={{ maxHeight: Math.max(2, Math.floor(fullHeight / 4)), flexShrink: 0, marginTop: fullHeight >= 24 ? 1 : 0 }}>{message ? <Text color={t.ds.secondary} wrap="wrap">{message}</Text> : null}{error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}</scrollbox> : null}
    </FullScreenCanvasShell>
  )
}
