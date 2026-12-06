// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import type { Lesson } from '../../memory/lessons.js'
import type { StoredReflectionProposal } from '../../runtime/reflection.js'
import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiState, $uiTheme, getUiState } from '../app/uiStore.js'
import { applyLearningCounts } from '../app/useLearningSync.js'
import { shortCwd } from '../domain/paths.js'
import type { LearningListResponse, LearningReviewParams, LearningReviewResponse } from '../gatewayTypes.js'
import { rpcErrorMessage } from '../lib/rpc.js'
import { TopIdentityBar } from './appChrome.js'
import { KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { windowItems } from './overlayLayout.js'
import { Box, Span, Text } from './primitives.js'

type ReviewRow = { target: 'proposal'; item: StoredReflectionProposal } | { target: 'lesson'; item: Lesson }
const rowStatus = (row: ReviewRow) => row.target === 'proposal' ? row.item.status : row.item.reviewStatus
const rowLabel = (row: ReviewRow) => row.target === 'proposal' ? row.item.proposal.target : row.item.cue

function formatOutcome(outcome: unknown): string {
  if (!outcome || typeof outcome !== 'object') return String(outcome ?? '')
  const entries = Object.entries(outcome as Record<string, unknown>).filter(([, value]) => value !== undefined && value !== null && value !== '')
  if (!entries.length) return 'Recorded'
  return entries
    .map(([key, value]) => {
      const label = key.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/_/g, ' ')
      const formatted = typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean'
        ? String(value)
        : Array.isArray(value)
          ? value.map(item => String(item)).join(', ')
          : Object.entries(value as Record<string, unknown>).map(([k, v]) => `${k}=${String(v)}`).join(', ')
      return `${label}: ${formatted}`
    })
    .join('\n')
}

/** Full, plain-text evidence and content, never Markdown-rendered executable instructions. */
export function learningDetail(row: ReviewRow): string {
  if (row.target === 'lesson') {
    const item = row.item
    const evidence = item.evidence.kind === 'test'
      ? `${item.evidence.command} · exit ${item.evidence.exitCode}\n${item.evidence.summary}`
      : item.evidence.kind === 'shared'
        ? `Shared from ${item.evidence.host} via ${item.evidence.source}\n${item.evidence.summary}`
        : `${item.evidence.toolName}\n${item.evidence.summary}`
    return `Cue: ${item.cue}\nStatus: ${item.reviewStatus}\nConfidence: ${item.confidence}\n\nLESSON\n${item.lesson}\n\nEVIDENCE\n${evidence}`
  }
  const item = row.item
  const proposal = item.proposal
  const content = proposal.kind === 'agent_update' ? proposal.agent.yaml
    : proposal.kind === 'plugin_idea' ? `Idea only; no code is written.\n${proposal.plugin.description}`
    : `DESCRIPTION\n${proposal.skill.description}\n\nINSTRUCTIONS\n${proposal.skill.instructions}`
      + Object.entries(proposal.skill.files ?? {}).map(([path, text]) => `\n\nFile: ${path}\n${text}`).join('')
  return `${proposal.kind} ${proposal.target}\nStatus: ${item.status}\n\nRATIONALE\n${proposal.rationale}\n\nQUOTED EVIDENCE\n${proposal.evidence.map(line => `> ${line}`).join('\n')}\n\nPROPOSED CONTENT\n${content}`
    + (item.reason ? `\n\nREASON\n${item.reason}` : '')
    + (item.outcome ? `\n\nOUTCOME\n${formatOutcome(item.outcome)}` : '')
    + (item.hint ? `\n\n${item.hint}` : '')
}

/** A modal projection over the transcript. Closing never replaces history or the composer. */
export function LearningOverlay() {
  const { rpc } = useGateway()
  const t = useStore($uiTheme)
  const sid = useStore($uiSessionId)
  const uiState = useStore($uiState)
  const terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))
  const [data, setData] = useState<Extract<LearningListResponse, { ok: true }> | null>(null)
  const [tab, setTab] = useState<'proposal' | 'lesson'>('proposal')
  const [selected, setSelected] = useState(0)
  const [detail, setDetail] = useState(false)
  const [reasonAction, setReasonAction] = useState<'reject' | 'rollback' | null>(null)
  const [reason, setReason] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const actionLock = useRef(false)
  const epoch = useRef(0)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const rows: ReviewRow[] = tab === 'proposal'
    ? (data?.proposals ?? []).map(item => ({ target: 'proposal', item }))
    : (data?.lessons ?? []).map(item => ({ target: 'lesson', item }))
  const selectedIndex = Math.min(selected, Math.max(0, rows.length - 1))
  const row = rows[selectedIndex]
  const pending = row && rowStatus(row) === 'pending'
  const canRollback = row?.target === 'lesson' && row.item.reviewStatus === 'approved'

  const refresh = useCallback(async (token: number) => {
    const result = await rpc<LearningListResponse>('learning.list', sid ? { session_key: sid } : {}, { reportError: false })
    if (token !== epoch.current || getUiState().sid !== sid) return
    if (!result?.ok) throw new Error(result?.error || 'No learning list response; retry with Ctrl+R.')
    setData(result)
    applyLearningCounts(result.workspace, result.counts)
  }, [rpc, sid])

  useEffect(() => {
    const token = ++epoch.current
    actionLock.current = false
    setBusy(false); setData(null); setSelected(0); setDetail(false); setReasonAction(null); setError(''); setMessage('')
    void refresh(token).catch(cause => { if (token === epoch.current) setError(rpcErrorMessage(cause)) })
    return () => { ++epoch.current }
  }, [refresh])

  const review = async (action: LearningReviewParams['action']) => {
    if (!row || actionLock.current || (action === 'rollback' ? !canRollback : !pending)) return
    if (action !== 'approve' && !reason.trim()) { setError('Reason required'); return }
    actionLock.current = true
    setBusy(true); setError('')
    const token = epoch.current
    try {
      const result = await rpc<LearningReviewResponse>('learning.review', {
        ...(sid ? { session_key: sid } : {}), target: row.target, id: row.item.id, action,
        ...(action === 'approve' ? {} : { reason: reason.trim() })
      }, { reportError: false })
      if (token !== epoch.current || getUiState().sid !== sid) return
      if (!result) throw new Error('No review response; refresh before retrying.')
      setMessage(result.report || (result.ok ? 'Review saved' : 'Review refused'))
      if (!result.ok) setError(result.error || 'Review refused')
      else { setReasonAction(null); setReason('') }
      // Refresh even a failed application: the proposal may now have a failed
      // outcome. Preserve the report if that second request itself fails.
      await refresh(token)
    } catch (cause) {
      if (token === epoch.current) setError(rpcErrorMessage(cause))
    } finally {
      if (token === epoch.current) { actionLock.current = false; setBusy(false) }
    }
  }

  useKeyboard(event => {
    const key = event.name
    if (key === 'escape') {
      event.preventDefault(); event.stopPropagation()
      if (reasonAction) { setReasonAction(null); setReason('') }
      else if (detail) setDetail(false)
      else patchOverlayState({ learning: false })
      return
    }
    if (busy) { event.preventDefault(); event.stopPropagation(); return }
    if (reasonAction) {
      event.preventDefault(); event.stopPropagation()
      const seq = event.sequence ?? ''
      if (isAcceptKey(event)) { void review(reasonAction); return }
      if (key === 'backspace') { setReason(prev => prev.slice(0, -1)); return }
      if (event.ctrl && key === 'u') { setReason(''); return }
      if (!event.ctrl && !event.meta && !event.super && !event.option && seq.length > 0 && !/[\x00-\x1f\x7f]/.test(seq)) {
        setReason(prev => prev + seq)
      }
      return
    }
    event.preventDefault(); event.stopPropagation()
    if (key === 'tab') { setTab(tab === 'proposal' ? 'lesson' : 'proposal'); setSelected(0); setDetail(false); return }
    if (event.ctrl && key === 'r') {
      const token = ++epoch.current
      setError('')
      void refresh(token).catch(cause => { if (token === epoch.current) setError(rpcErrorMessage(cause)) })
      return
    }
    if (isAcceptKey(event)) { setDetail(!detail); return }
    const plain = !event.ctrl && !event.meta && !event.option && !event.super && !event.shift
    if (plain && key === 'a' && pending) { void review('approve'); return }
    if (plain && ((key === 'r' && pending) || (key === 'b' && canRollback))) {
      setReasonAction(key === 'r' ? 'reject' : 'rollback'); setReason(''); setError(''); return
    }
    if (detail) {
      if (key === 'up' || key === 'down') scroll.current?.scrollBy(key === 'up' ? -1 : 1)
      if (isPageUpKey(event) || isPageDownKey(event)) scroll.current?.scrollBy((isPageUpKey(event) ? -1 : 1) * Math.max(1, fullHeight - 8))
      if (key === 'home') scroll.current?.scrollTo(0)
      if (key === 'end') scroll.current?.scrollTo(1_000_000)
    } else {
      if (key === 'up' || key === 'down') setSelected(Math.max(0, Math.min(rows.length - 1, selectedIndex + (key === 'up' ? -1 : 1))))
      if (key === 'home' || key === 'end') setSelected(key === 'home' ? 0 : Math.max(0, rows.length - 1))
    }
  })

  usePaste(event => {
    if (!reasonAction || busy) return
    event.preventDefault()
    event.stopPropagation()
    const pasted = new TextDecoder().decode(event.bytes).replace(/[\r\n]+/g, ' ')
    if (pasted) setReason(prev => prev + pasted)
  })

  const window = windowItems(rows, selectedIndex, Math.max(1, fullHeight - 11))
  const compact = fullWidth < 60
  const statusColor = (status: string): string =>
    status === 'applied' || status === 'approved' ? t.color.ok
      : status === 'pending' ? t.color.brandGold
        : status === 'rejected' || status === 'failed' || status === 'rolled_back' ? t.color.warn
          : t.ds.meta
  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      position="absolute"
      top={0}
      width="100%"
      zIndex={180}
    >
      {fullHeight >= 20 ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box
        flexDirection="column"
        flexGrow={1}
        flexShrink={1}
        minHeight={0}
        overflow="hidden"
        paddingBottom={fullHeight >= 24 ? 1 : 0}
        paddingX={2}
        paddingTop={fullHeight >= 24 ? 1 : 0}
        width="100%"
      >
        <SectionRuleHeader
          label="What Xerxes learned"
          {...(innerWidth >= 56 ? { meta: `Proposals ${data?.proposals.length ?? 0} · Lessons ${data?.lessons.length ?? 0}` } : {})}
          t={t}
          width={innerWidth}
        />
        <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden" width="100%">
          <Box
            backgroundColor={tab === 'proposal' ? t.ds.selected : undefined}
            flexShrink={0}
            onClick={() => { setTab('proposal'); setSelected(0); setDetail(false) }}
            paddingX={1}
          >
            <Text bold={tab === 'proposal'} color={tab === 'proposal' ? t.color.accent : t.ds.meta} wrap="truncate-end">
              {`${tab === 'proposal' ? '> ' : ''}Proposals ${data?.proposals.length ?? 0}`}
            </Text>
          </Box>
          <Box
            backgroundColor={tab === 'lesson' ? t.ds.selected : undefined}
            flexShrink={0}
            onClick={() => { setTab('lesson'); setSelected(0); setDetail(false) }}
            paddingX={1}
          >
            <Text bold={tab === 'lesson'} color={tab === 'lesson' ? t.color.accent : t.ds.meta} wrap="truncate-end">
              {`${tab === 'lesson' ? '> ' : ''}Lessons ${data?.lessons.length ?? 0}`}
            </Text>
          </Box>
        </Box>
        {!compact ? <Text color={t.ds.meta}>Nothing applies without your approval. /xerxes help: typed subcommands.</Text> : null}
        {detail && (row || message || error) ? <scrollbox key={row ? `${row.target}:${row.item.id}` : 'review-report'} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, marginTop: fullHeight >= 24 ? 1 : 0 }} contentOptions={{ flexDirection: 'column' }}>
          <Text color={t.color.text} wrap="wrap">{[row ? learningDetail(row) : '', message ? `REVIEW REPORT\n${message}` : '', error ? `ERROR\n${error}` : ''].filter(Boolean).join('\n\n')}</Text>
        </scrollbox> : <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingTop={fullHeight >= 24 ? 1 : 0}>
          {!data ? <Text color={t.ds.meta}>{error ? 'List unavailable · Ctrl+R retry' : 'Loading…'}</Text> : !rows.length ? <Text color={t.ds.meta}>Nothing here to review.</Text> : window.items.map((item, index) => {
            const isSelected = selectedIndex === window.offset + index
            const status = rowStatus(item)
            return (
              <Box key={item.item.id} backgroundColor={isSelected ? t.ds.selected : undefined} flexShrink={0} onClick={() => setSelected(window.offset + index)} paddingX={1}>
                <Text wrap="truncate-end">
                  <Span bold={isSelected} color={isSelected ? t.color.accent : t.color.text}>
                    {`${isSelected ? '> ' : '  '}${rowLabel(item)}`}
                  </Span>
                  <Span color={t.ds.separator}>{' · '}</Span>
                  <Span color={statusColor(status)}>{status}</Span>
                </Text>
              </Box>
            )
          })}
        </Box>}
        {reasonAction ? <Box flexDirection="column" flexShrink={0} marginTop={fullHeight >= 24 ? 1 : 0}>
          <Text color={t.color.warn}>{reasonAction === 'reject' ? 'Reject reason (required)' : 'Rollback reason (required)'}</Text>
          <Box backgroundColor={t.ds.selected} flexShrink={0} paddingX={1} width="100%">
            <Text wrap="truncate-end">
              {reason ? (
                <>
                  <Span color={t.color.text}>{reason}</Span>
                  {!busy ? <Span color={t.color.accent}>▎</Span> : null}
                </>
              ) : (
                <Span color={t.ds.meta}>Reason required</Span>
              )}
            </Text>
          </Box>
        </Box> : null}
        {!detail && (message || error) ? <scrollbox style={{ maxHeight: Math.max(2, Math.floor(fullHeight / 4)), flexShrink: 0, marginTop: fullHeight >= 24 ? 1 : 0 }} contentOptions={{ flexDirection: 'column' }}>
          {message ? <Text color={t.ds.secondary} wrap="wrap">{message}</Text> : null}
          {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
        </scrollbox> : null}
        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          marginTop={fullHeight >= 24 ? 1 : 0}
          width="100%"
        >
          {busy ? (
            <KeyboardHintFooter optional={[{ key: 'Saving…', action: '' }]} pinned={[{ key: 'Esc', action: 'back' }]} t={t} width={innerWidth} />
          ) : (
            <KeyboardHintFooter
              optional={
                reasonAction
                  ? [{ key: 'Enter', action: 'save' }]
                  : detail
                    ? [
                        { key: '↑↓', action: 'scroll' },
                        { key: '⌃b/⌃f', action: 'page' },
                        ...(pending ? [{ key: 'a', action: 'approve' }, { key: 'r', action: 'reject' }] : canRollback ? [{ key: 'b', action: 'rollback' }] : [])
                      ]
                    : [
                        { key: 'Tab', action: 'section' },
                        { key: '↑↓', action: 'move' },
                        { key: 'Enter', action: 'details' },
                        ...(pending ? [{ key: 'a', action: 'approve' }, { key: 'r', action: 'reject' }] : canRollback ? [{ key: 'b', action: 'rollback' }] : [])
                      ]
              }
              pinned={[{ key: 'Esc', action: detail || reasonAction ? 'back' : 'close' }]}
              t={t}
              width={innerWidth}
            />
          )}
        </Box>
      </Box>
    </box>
  )
}
