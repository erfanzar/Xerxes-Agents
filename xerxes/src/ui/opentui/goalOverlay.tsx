// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { KeyBinding, ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { useTurnSelector } from '../app/turnStore.js'
import { $uiState } from '../app/uiStore.js'
import { parseGoalInspection, type GoalContinuation, type GoalInspection, type GoalTokenUsage, type InspectedGoal } from '../lib/goalInspection.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { clampIndex, consumeKey, stepIndex } from './overlayKit.js'
import { Box, Text } from './primitives.js'
import { openSessionFollowups, SessionFollowups } from './sessionFollowups.js'

export interface GoalOverlayProps { t: Theme }
type DecisionCtx = { sessionId: string; goalId: string; revision: number; criterionId: string; description: string; generation: number }
type DecisionState = { idx: number | null; draft: string; msg: string; busy: boolean }

const EMPTY_DECISION: DecisionState = { idx: null, draft: '', msg: '', busy: false }
const DECISION_KEYS: KeyBinding[] = ['return', 'enter', 'kpenter', 'linefeed'].map(name => ({ name, action: 'submit' }))
const shortRefId = (id?: string) => (!id ? '' : id.length > 20 ? `${id.slice(0, 12)}…` : id)
const formatDuration = (ms: number): string => {
  const s = Math.max(0, Math.floor(ms / 1_000)), d = Math.floor(s / 86_400), h = Math.floor((s % 86_400) / 3_600), m = Math.floor((s % 3_600) / 60)
  return d ? `${d}d ${h}h` : h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s % 60}s`
}

function continuationDisplay(c: GoalContinuation | null, compact: boolean): string | null {
  if (!c) return null
  const round = c.round === undefined ? '' : ` round ${c.round}`, why = c.reason ? ` · ${c.reason}` : ''
  if (c.state === 'queued') return `CONTINUATION · queued${compact ? '' : ' · waiting'}${why}`
  if (c.state === 'running') return compact ? `CONTINUATION ·${round || ' running'}` : `CONTINUATION · running${round}`
  if (c.state === 'interrupted') return compact ? 'CONTINUATION · interrupted · resume required' : `CONTINUATION · interrupted · last round not rerun automatically${why}`
  return `CONTINUATION · ${c.state}${compact ? '' : why}`
}

function tokenUsageDisplay(goal: InspectedGoal | null | undefined, usage: GoalTokenUsage | null, compact: boolean): { readonly text: string; readonly warning: boolean } {
  const cap = goal?.maxTotalTokens
  if (usage === null) {
    const base = cap === undefined ? 'No usage recorded' : `No usage recorded · cap ${cap}`
    return { text: compact ? base : `${cap === undefined ? 'TOKEN USAGE' : 'TOKEN BUDGET'} · ${base}`, warning: true }
  }
  const total = usage.inputTokens + usage.outputTokens, ok = usage.complete && usage.pendingCalls === 0
  const text = compact
    ? (cap === undefined ? `${total} tokens · ${usage.pendingCalls} pending · ${ok ? 'complete' : 'unknown usage'}` : `${total}/${cap} · ${usage.pendingCalls} pending · ${ok ? 'complete' : 'unknown'}`)
    : `${cap === undefined ? `TOKEN USAGE · ${total} tokens` : `TOKEN BUDGET · ${total} / ${cap} tokens`} · ${usage.pendingCalls} pending calls · ${ok ? 'usage complete' : 'usage unknown'}`
  return { text, warning: !ok }
}

/** A bounded goal inspector; long checklists scroll without hiding close controls. */
export function GoalOverlay({ t }: GoalOverlayProps) {
  const { info, sid } = useStore($uiState), gateway = useOptionalGateway(), todos = useTurnSelector(s => s.todos), terminal = useTerminalDimensions()
  const scroll = useRef<ScrollBoxRenderable | null>(null), decisionInput = useRef<TextareaRenderable | null>(null)
  const [inspection, setInspection] = useState<GoalInspection | null>(null), [inspectionError, setInspectionError] = useState('')
  const [inspectionLoading, setInspectionLoading] = useState(false), [refresh, setRefresh] = useState(0), [selectedCriterion, setSelectedCriterion] = useState(0)
  const [dec, setDec] = useState<DecisionState>(EMPTY_DECISION)
  const submitting = useRef(false), epochRef = useRef(0), decisionCtx = useRef<DecisionCtx | null>(null)
  const liveSid = useRef<string | null>(sid), sessionGen = useRef(0), preserveDraft = useRef(false), inspectedSid = useRef<string | null>(null)
  liveSid.current = sid

  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - (fullWidth >= 60 ? 4 : 2)), tall = fullHeight >= 24, padY = tall ? 1 : 0, ruleW = Math.max(10, innerWidth - 2)
  useEffect(() => () => { sessionGen.current += 1 }, [])
  useEffect(() => {
    let current = true, inFlight = false
    const resetAll = (clearDraft: boolean) => {
      setInspection(null); setSelectedCriterion(0); decisionCtx.current = null; submitting.current = false
      setDec(d => (clearDraft ? EMPTY_DECISION : { ...d, idx: null, busy: false }))
    }
    if (!gateway || !sid) { inspectedSid.current = null; resetAll(false); setInspectionError(''); setInspectionLoading(false); return () => { current = false } }
    if (inspectedSid.current !== sid) { inspectedSid.current = sid; sessionGen.current += 1; resetAll(true); preserveDraft.current = false }
    const inspect = () => {
      if (!current || inFlight || submitting.current) return
      const epoch = epochRef.current
      inFlight = true; setInspectionLoading(true)
      void gateway.rpc<Record<string, unknown>>('goal.inspect', {})
        .then(v => { if (current && epoch === epochRef.current) { setInspection(parseGoalInspection(v, sid)); setInspectionError('') } })
        .catch(e => { if (current && epoch === epochRef.current) setInspectionError(e instanceof Error ? e.message : String(e)) })
        .finally(() => { inFlight = false; if (current) setInspectionLoading(false) })
    }
    inspect()
    const timer = setInterval(inspect, 3_000); timer.unref?.()
    return () => { current = false; clearInterval(timer) }
  }, [gateway, sid, refresh])

  const beginDecision = (idx: number) => {
    const goal = inspection?.goal, c = goal?.criteria[idx]
    if (!c || !goal || !sid || dec.busy) return
    decisionCtx.current = { sessionId: sid, goalId: goal.id, revision: goal.revision, criterionId: c.id, description: c.description, generation: sessionGen.current }
    const keep = preserveDraft.current; preserveDraft.current = false
    setDec(d => ({ idx, draft: keep ? d.draft : '', msg: '', busy: false }))
  }
  const submitDecision = async () => {
    if (submitting.current) return
    const ctx = decisionCtx.current, raw = decisionInput.current?.plainText ?? dec.draft, summary = raw.trim()
    if (!gateway || !ctx || !summary) { setDec(d => ({ ...d, msg: 'Enter a note before accepting the criterion.' })); return }
    submitting.current = true; epochRef.current += 1; setDec(d => ({ ...d, draft: raw, busy: true, msg: 'Submitting human decision…' }))
    try {
      const res = await gateway.rpc<Record<string, unknown>>('goal.decision', { session_id: ctx.sessionId, goal_id: ctx.goalId, revision: ctx.revision, criterion_id: ctx.criterionId, summary })
      const next = parseGoalInspection(res, ctx.sessionId)
      if (liveSid.current !== ctx.sessionId || sessionGen.current !== ctx.generation) return
      setInspection(next); decisionCtx.current = null; setDec({ ...EMPTY_DECISION, msg: 'Criterion accepted by you.' }); setRefresh(v => v + 1)
    } catch (e) {
      if (liveSid.current === ctx.sessionId && sessionGen.current === ctx.generation) setDec(d => ({ ...d, msg: `${e instanceof Error ? e.message : String(e)} · Draft kept.` }))
    } finally {
      if (liveSid.current === ctx.sessionId && sessionGen.current === ctx.generation) { submitting.current = false; setDec(d => ({ ...d, busy: false })) }
    }
  }

  const inspected = inspection?.goal, criteria = inspected?.criteria ?? []
  useEffect(() => { setSelectedCriterion(v => clampIndex(v, criteria.length)) }, [criteria.length])

  useKeyboard(key => {
    if (key.eventType === 'release') return
    if (dec.idx !== null) {
      if (key.name === 'escape' || key.name === 'esc') { consumeKey(key); if (!dec.busy) { decisionCtx.current = null; preserveDraft.current = false; setDec(EMPTY_DECISION) } }
      else if (key.name === 'r' && key.ctrl && !dec.busy) { consumeKey(key); preserveDraft.current = true; decisionCtx.current = null; setDec(d => ({ ...d, idx: null, msg: 'Draft kept. Refreshing goal details…' })); setRefresh(v => v + 1) }
      else if (isAcceptKey(key)) { consumeKey(key); void submitDecision() }
      return
    }
    if (key.name === 'l') { consumeKey(key); openSessionFollowups(); return }
    if (key.name === 'escape') { consumeKey(key); patchOverlayState({ goal: false }); return }
    if (key.name === 'r') { consumeKey(key); if (!inspectionLoading) setRefresh(v => v + 1); return }
    if (key.name === 'tab' && criteria.length) {
      consumeKey(key); const next = stepIndex(selectedCriterion, key.shift ? -1 : 1, criteria.length, true)
      scroll.current?.scrollChildIntoView(`goal-criterion-${next}`); setSelectedCriterion(next); return
    }
    if ((key.name === 'a' || isAcceptKey(key)) && criteria.length && inspected?.phase !== 'complete') { consumeKey(key); beginDecision(selectedCriterion); return }
    const rows = Math.max(1, fullHeight - 6), delta = key.name === 'down' ? 1 : key.name === 'up' ? -1 : isPageDownKey(key) ? rows : isPageUpKey(key) ? -rows : 0
    if (delta || key.name === 'home' || key.name === 'end') {
      consumeKey(key)
      if (key.name === 'home' || key.name === 'end') scroll.current?.scrollTo(key.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
      else scroll.current?.scrollBy(delta)
    }
  })

  const done = todos.filter(x => x.status === 'completed').length, active = todos.filter(x => x.status === 'in_progress').length, now = Date.now()
  const timeLimit = inspected?.maxDurationMs !== undefined && inspected.createdAt !== undefined
    ? { elapsedMs: Math.min(inspected.maxDurationMs, Math.max(0, now - inspected.createdAt)), remainingMs: Math.max(0, inspected.createdAt + inspected.maxDurationMs - now), expired: now >= inspected.createdAt + inspected.maxDurationMs } : null
  const tokenLine = inspection ? tokenUsageDisplay(inspected, inspection.tokenUsage ?? null, terminal.width < 60) : null
  const contLine = continuationDisplay(inspection?.continuation ?? null, terminal.width < 60)
  const rounds = inspected ? ` · rounds ${inspected.roundsStarted}/${inspected.maxGoalRounds === Number.MAX_SAFE_INTEGER ? 'unlimited' : inspected.maxGoalRounds}` : ''
  const phase = (inspection ? inspected?.phase : info?.goal_phase) ?? 'No active goal'
  const headerMeta = inspected && innerWidth < 48 ? `${phase}${rounds}` : `${phase}${rounds} · ${done}/${todos.length} done · ${active} active`
  const sec = (label: string, meta?: string, color = t.ds.secondary) => tall ? <SectionRuleHeader label={label} {...(meta ? { meta } : {})} t={t} width={ruleW} /> : <Text bold color={color}>{meta && label === 'FOLLOW-UPS' ? `${label} · ${meta}` : label}</Text>
  const keyboardHints: KeyboardHint[] = dec.idx !== null
    ? [{ key: 'Enter', label: 'accept' }, { key: 'Ctrl+R', label: 'review' }, { key: 'Esc', label: 'back' }]
    : [...(fullWidth < 60 ? (criteria.length && inspected?.phase !== 'complete' ? [{ key: 'Tab', label: 'select' }, { key: 'A', label: 'accept' }] : [{ key: '↑↓', label: 'scroll' }])
        : [{ key: 'Tab', label: 'select' }, { key: 'A/Enter', label: 'accept' }, { key: '↑↓', label: 'scroll' }, { key: 'R', label: 'refresh' }, { key: '⌃b/⌃f', label: 'page' }, { key: 'L', label: 'follow-ups' }]),
      { key: 'Esc', label: 'close' }]

  return (
    <FullScreenCanvasShell keyboardHints={keyboardHints} t={t}>
      {tall ? <SectionRuleHeader label="Goal & Todos" meta={headerMeta} t={t} width={innerWidth} /> : <><Text bold color={t.color.text}>Goal & Todos</Text><Text color={t.ds.secondary} wrap="wrap">{headerMeta}</Text></>}
      {timeLimit ? <Text color={timeLimit.expired ? t.color.warn : t.ds.secondary}>TIME LIMIT · elapsed {formatDuration(timeLimit.elapsedMs)} · remaining {formatDuration(timeLimit.remainingMs)}{timeLimit.expired ? ' · EXPIRED' : ''}</Text> : null}
      {tokenLine ? <Text color={tokenLine.warning ? t.color.warn : t.ds.secondary}>{tokenLine.text}</Text> : null}
      {contLine ? <Text color={inspection?.continuation?.state === 'interrupted' ? t.color.warn : t.ds.secondary} wrap="wrap">{contLine}{inspection?.continuation?.state === 'queued' && inspected?.activation === 'disarmed' ? ' · /goal resume required' : ''}</Text> : null}
      {inspectionLoading ? <Text color={t.ds.secondary}>Refreshing goal details…</Text> : null}
      {inspectionError && fullWidth >= 60 ? <Text color={t.color.error} wrap="wrap">Goal details unavailable: {inspectionError}</Text> : null}
      <scrollbox contentOptions={{ flexDirection: 'column', paddingRight: 1 }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
        <Box flexDirection="column" flexShrink={0}>
          <Box flexDirection="column" flexShrink={0} paddingY={padY}>{sec('OBJECTIVE', undefined, t.color.accent)}<Text color={t.color.text} wrap="wrap">{(inspection ? inspected?.objective : info?.goal) || 'No goal set. Use /goal to create one.'}</Text></Box>
          {inspected?.currentMilestone ? <Box flexDirection="column" flexShrink={0} paddingY={padY}><Text bold color={t.ds.secondary}>{inspected.phase === 'complete' ? 'LAST MILESTONE' : 'CURRENT MILESTONE'}</Text><Text color={t.color.text} wrap="wrap">{inspected.currentMilestone}</Text></Box> : null}
          {inspected?.blockedReason ? <Box flexDirection="column" paddingY={padY}><Text bold color={t.color.warn}>BLOCKER · {inspected.blockedReason.code}</Text><Text color={t.color.warn} wrap="wrap">{inspected.blockedReason.message}</Text></Box> : null}
          {inspection ? <Box flexDirection="column" flexShrink={0} paddingY={padY}>
            {sec('ACCEPTANCE CRITERIA', `${criteria.length}`)}
            {criteria.length ? criteria.map((c, idx) => (
              <Box flexDirection="column" flexShrink={0} id={`goal-criterion-${idx}`} key={c.id} marginTop={1}>
                <Text color={c.evidence ? t.color.ok : selectedCriterion === idx ? t.color.accent : t.color.text} wrap="wrap">{selectedCriterion === idx ? '> ' : '  '}{c.evidence ? '✓' : '◇'} {c.description}</Text>
                {c.evidence ? <Text color={c.evidence.kind === 'user-decision' ? t.color.ok : t.ds.secondary} wrap="wrap">{c.evidence.kind === 'user-decision' ? `Human decision (user confirmed): ${c.evidence.summary}${c.evidence.decisionId ? ` · decision ${shortRefId(c.evidence.decisionId)}` : ''}` : `Evidence (model-assessed relevance): ${c.evidence.summary}${c.evidence.toolCallId ? ` · tool ${shortRefId(c.evidence.toolCallId)}` : ''}`}</Text> : <Text color={t.ds.secondary}>Pending evidence</Text>}
              </Box>
            )) : <Text color={t.ds.secondary}>No declared criteria.</Text>}
          </Box> : null}
          {gateway && sid ? <Box flexDirection="column" flexShrink={0} paddingY={padY}>{sec('FOLLOW-UPS', 'L manage')}<SessionFollowups expanded sessionId={sid} t={t} /></Box> : null}
          <Box paddingTop={padY}>{sec('TASK PLAN', `${done}/${todos.length}`)}</Box>
          {todos.length ? todos.map(td => (
            <Box {...(td.status === 'in_progress' ? { backgroundColor: t.ds.selected } : {})} flexDirection="row" flexShrink={0} gap={1} key={td.id} marginTop={1} paddingX={1} paddingY={padY}>
              <Text color={td.status === 'completed' ? t.color.ok : td.status === 'in_progress' ? t.color.accent : t.color.muted}>{td.status === 'completed' ? '✓' : td.status === 'in_progress' ? '◌' : '◇'}</Text>
              <Box flexDirection="column" flexGrow={1} minWidth={0}>
                <Text color={td.status === 'completed' ? t.ds.secondary : t.color.text} wrap="wrap">{td.content}</Text>
                <Text color={t.ds.secondary}>{td.status === 'in_progress' ? 'In progress' : td.status === 'completed' ? 'Completed' : td.status === 'cancelled' ? 'Cancelled' : 'Planned'}</Text>
              </Box>
            </Box>
          )) : <Text color={t.ds.secondary}>No todos yet.</Text>}
          {inspectionError && fullWidth < 60 ? <Box flexDirection="column" flexShrink={0} marginTop={1}><Text color={t.color.error} wrap="wrap">Goal details unavailable: {inspectionError}</Text></Box> : null}
        </Box>
      </scrollbox>
      {dec.idx !== null && decisionCtx.current ? <Box borderColor={t.ds.hairline} borderSides={['top']} flexDirection="column" flexShrink={0} marginTop={1} paddingY={padY}>
        <Text bold color={t.color.accent}>ACCEPT CRITERION · HUMAN DECISION</Text>
        <Text wrap="wrap">{decisionCtx.current.description}</Text>
        <textarea focused={!dec.busy} focusedBackgroundColor={t.ds.selected} focusedTextColor={t.color.text} initialValue={dec.draft} key={`${decisionCtx.current.sessionId}:${decisionCtx.current.goalId}:${decisionCtx.current.revision}:${decisionCtx.current.criterionId}`} keyBindings={DECISION_KEYS} maxHeight={3} minHeight={2} onContentChange={() => setDec(d => ({ ...d, draft: decisionInput.current?.plainText ?? '' }))} onSubmit={() => { void submitDecision() }} placeholder="Explain why you accept this criterion…" placeholderColor={t.color.muted} ref={decisionInput} />
        {dec.msg ? <Text color={dec.msg.includes('kept') || dec.msg.startsWith('Enter') ? t.color.error : dec.msg.startsWith('Criterion accepted') ? t.color.ok : t.ds.secondary} wrap="wrap">{dec.msg}</Text> : null}
      </Box> : null}
    </FullScreenCanvasShell>
  )
}
