// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'

import type { KeyBinding, ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { patchOverlayState } from '../app/overlayStore.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { useTurnSelector } from '../app/turnStore.js'
import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import { parseGoalInspection, type GoalInspection, type GoalContinuation, type GoalTokenUsage, type InspectedGoal } from '../lib/goalInspection.js'
import type { Theme } from '../theme.js'
import { TopIdentityBar } from './appChrome.js'
import { KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { Box, Text } from './primitives.js'
import { SessionFollowups, openSessionFollowups } from './sessionFollowups.js'

export interface GoalOverlayProps { t: Theme }

const DECISION_KEY_BINDINGS: KeyBinding[] = [
  { name: 'return', action: 'submit' },
  { name: 'enter', action: 'submit' },
  { name: 'kpenter', action: 'submit' },
  { name: 'linefeed', action: 'submit' },
]

function shortRefId(id: string | undefined): string {
  if (!id) return ''
  return id.length > 20 ? `${id.slice(0, 12)}…` : id
}

function formatDuration(durationMs: number): string {
  const totalSeconds = Math.max(0, Math.floor(durationMs / 1_000))
  const days = Math.floor(totalSeconds / 86_400)
  const hours = Math.floor((totalSeconds % 86_400) / 3_600)
  const minutes = Math.floor((totalSeconds % 3_600) / 60)
  const seconds = totalSeconds % 60
  if (days) return `${days}d ${hours}h`
  if (hours) return `${hours}h ${minutes}m`
  if (minutes) return `${minutes}m ${seconds}s`
  return `${seconds}s`
}

function continuationDisplay(continuation: GoalContinuation | null, compact: boolean): string | null {
  if (!continuation) return null
  const round = continuation.round === undefined ? '' : ` round ${continuation.round}`
  if (compact) {
    if (continuation.state === 'queued') return `CONTINUATION · queued${continuation.reason ? ` · ${continuation.reason}` : ''}`
    if (continuation.state === 'running') return `CONTINUATION ·${round || ' running'}`
    if (continuation.state === 'interrupted') return 'CONTINUATION · interrupted · resume required'
    return `CONTINUATION · ${continuation.state}`
  }
  if (continuation.state === 'queued') return `CONTINUATION · queued · waiting${continuation.reason ? ` · ${continuation.reason}` : ''}`
  if (continuation.state === 'running') return `CONTINUATION · running${round}`
  if (continuation.state === 'interrupted') return `CONTINUATION · interrupted · last round not rerun automatically${continuation.reason ? ` · ${continuation.reason}` : ''}`
  return `CONTINUATION · ${continuation.state}${continuation.reason ? ` · ${continuation.reason}` : ''}`
}

function tokenUsageDisplay(
  goal: InspectedGoal | null | undefined,
  usage: GoalTokenUsage | null,
  compact: boolean,
): { readonly text: string; readonly warning: boolean } {
  if (usage === null) {
    return {
      text: compact
        ? goal?.maxTotalTokens === undefined ? 'No usage recorded' : `No usage recorded · cap ${goal.maxTotalTokens}`
        : goal?.maxTotalTokens === undefined ? 'TOKEN USAGE · No usage recorded' : `TOKEN BUDGET · No usage recorded · cap ${goal.maxTotalTokens}`,
      warning: true,
    }
  }
  const total = usage.inputTokens + usage.outputTokens
  const complete = usage.complete && usage.pendingCalls === 0
  const status = complete ? 'usage complete' : 'usage unknown'
  return {
    text: compact
      ? goal?.maxTotalTokens === undefined
        ? `${total} tokens · ${usage.pendingCalls} pending · ${complete ? 'complete' : 'unknown usage'}`
        : `${total}/${goal.maxTotalTokens} · ${usage.pendingCalls} pending · ${complete ? 'complete' : 'unknown'}`
      : goal?.maxTotalTokens === undefined
        ? `TOKEN USAGE · ${total} tokens · ${usage.pendingCalls} pending calls · ${status}`
        : `TOKEN BUDGET · ${total} / ${goal.maxTotalTokens} tokens · ${usage.pendingCalls} pending calls · ${status}`,
    warning: !complete,
  }
}

/** A bounded goal inspector; long checklists scroll without hiding close controls. */
export function GoalOverlay({ t }: GoalOverlayProps) {
  const { info, sid } = useStore($uiState)
  const gateway = useOptionalGateway()
  const todos = useTurnSelector(state => state.todos)
  const terminal = useTerminalDimensions()
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const [inspection, setInspection] = useState<GoalInspection | null>(null)
  const [inspectionError, setInspectionError] = useState('')
  const [inspectionLoading, setInspectionLoading] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const [selectedCriterion, setSelectedCriterion] = useState(0)
  const [decisionCriterion, setDecisionCriterion] = useState<number | null>(null)
  const [decisionDraft, setDecisionDraft] = useState('')
  const [decisionMessage, setDecisionMessage] = useState('')
  const [decisionBusy, setDecisionBusy] = useState(false)
  const submittingDecision = useRef(false)
  const inspectionEpoch = useRef(0)
  const decisionInput = useRef<TextareaRenderable | null>(null)
  const decisionContext = useRef<{ sessionId: string; goalId: string; revision: number; criterionId: string; description: string; generation: number } | null>(null)
  const liveSession = useRef<string | null>(sid)
  const sessionGeneration = useRef(0)
  const preserveDraft = useRef(false)
  const inspectedSession = useRef<string | null>(null)
  liveSession.current = sid
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))

  useEffect(() => () => { sessionGeneration.current += 1 }, [])

  useEffect(() => {
    let current = true
    let requestInFlight = false
    let timer: ReturnType<typeof setInterval> | undefined
    if (!gateway || !sid) {
      inspectedSession.current = null
      setInspection(null)
      setInspectionError('')
      setInspectionLoading(false)
      setDecisionCriterion(null)
      setSelectedCriterion(0)
      decisionContext.current = null
      submittingDecision.current = false
      setDecisionBusy(false)
      return () => { current = false }
    }
    if (inspectedSession.current !== sid) {
      inspectedSession.current = sid
      sessionGeneration.current += 1
      setInspection(null)
      setDecisionCriterion(null)
      setSelectedCriterion(0)
      decisionContext.current = null
      setDecisionDraft('')
      setDecisionMessage('')
      submittingDecision.current = false
      setDecisionBusy(false)
      preserveDraft.current = false
    }
    const inspect = (): void => {
      if (!current || requestInFlight || submittingDecision.current) return
      const epoch = inspectionEpoch.current
      requestInFlight = true
      setInspectionLoading(true)
      void gateway.rpc<Record<string, unknown>>('goal.inspect', {})
        .then(value => {
          if (!current || epoch !== inspectionEpoch.current) return
          const next = parseGoalInspection(value, sid)
          setInspection(next)
          setInspectionError('')
        })
        .catch(error => {
          if (current && epoch === inspectionEpoch.current) setInspectionError(error instanceof Error ? error.message : String(error))
        })
        .finally(() => {
          requestInFlight = false
          if (current) setInspectionLoading(false)
        })
    }
    inspect()
    timer = setInterval(inspect, 3_000)
    timer.unref?.()
    return () => {
      current = false
      if (timer !== undefined) clearInterval(timer)
    }
  }, [gateway, sid, refresh])

  const cancelDecision = () => {
    if (decisionBusy) return
    setDecisionCriterion(null)
    decisionContext.current = null
    setDecisionDraft('')
    setDecisionMessage('')
    preserveDraft.current = false
  }

  const beginDecision = (index: number) => {
    const criterion = inspection?.goal?.criteria[index]
    const goal = inspection?.goal
    if (!criterion || !goal || !sid || decisionBusy) return
    decisionContext.current = { sessionId: sid, goalId: goal.id, revision: goal.revision, criterionId: criterion.id, description: criterion.description, generation: sessionGeneration.current }
    setDecisionCriterion(index)
    if (!preserveDraft.current) setDecisionDraft('')
    preserveDraft.current = false
    setDecisionMessage('')
  }

  useEffect(() => {
    if (decisionCriterion !== null && decisionInput.current && decisionDraft) decisionInput.current.setText(decisionDraft)
  }, [decisionCriterion])

  const submitDecision = async () => {
    if (submittingDecision.current) return
    const context = decisionContext.current
    const summary = decisionInput.current?.plainText.trim() ?? decisionDraft.trim()
    if (!gateway || !context || !summary) {
      setDecisionMessage('Enter a note before accepting the criterion.')
      return
    }
    setDecisionDraft(decisionInput.current?.plainText ?? decisionDraft)
    submittingDecision.current = true
    inspectionEpoch.current += 1
    setDecisionBusy(true)
    setDecisionMessage('Submitting human decision…')
    try {
      const result = await gateway.rpc<Record<string, unknown>>('goal.decision', {
        session_id: context.sessionId, goal_id: context.goalId, revision: context.revision,
        criterion_id: context.criterionId, summary,
      })
      const next = parseGoalInspection(result, context.sessionId)
      if (liveSession.current !== context.sessionId || sessionGeneration.current !== context.generation) return
      setInspection(next)
      setDecisionCriterion(null)
      decisionContext.current = null
      setDecisionDraft('')
      setDecisionMessage('Criterion accepted by you.')
      setRefresh(value => value + 1)
    } catch (error) {
      if (liveSession.current !== context.sessionId || sessionGeneration.current !== context.generation) return
      setDecisionMessage(`${error instanceof Error ? error.message : String(error)} · Draft kept.`)
    } finally {
      if (liveSession.current === context.sessionId && sessionGeneration.current === context.generation) {
        submittingDecision.current = false
        setDecisionBusy(false)
      }
    }
  }

  useKeyboard(key => {
    if (key.eventType === 'release') return
    if (decisionCriterion !== null) {
      if (key.name === 'escape' || key.name === 'esc') { key.preventDefault(); key.stopPropagation(); cancelDecision() }
      else if (key.name === 'r' && key.ctrl && !decisionBusy) {
        key.preventDefault(); key.stopPropagation(); preserveDraft.current = true
        setDecisionCriterion(null); decisionContext.current = null; setDecisionMessage('Draft kept. Refreshing goal details…'); setRefresh(value => value + 1)
      }
      else if (isAcceptKey(key)) { key.preventDefault(); key.stopPropagation(); void submitDecision() }
      return
    }
    if (key.name === 'l') {
      key.preventDefault(); key.stopPropagation(); openSessionFollowups(); return
    }
    if (key.name === 'escape') {
      key.preventDefault()
      key.stopPropagation()
      patchOverlayState({ goal: false })
      return
    }
    if (key.name === 'r') {
      key.preventDefault(); key.stopPropagation()
      if (!inspectionLoading) setRefresh(value => value + 1)
      return
    }
    if (key.name === 'tab' && criteria.length) {
      key.preventDefault(); key.stopPropagation()
      const next = (selectedCriterion + (key.shift ? criteria.length - 1 : 1)) % criteria.length
      scroll.current?.scrollChildIntoView(`goal-criterion-${next}`)
      setSelectedCriterion(next)
      return
    }
    if ((key.name === 'a' || isAcceptKey(key)) && criteria.length && inspected?.phase !== 'complete') {
      key.preventDefault(); key.stopPropagation(); beginDecision(selectedCriterion); return
    }
    const rows = Math.max(1, fullHeight - 6)
    const delta = key.name === 'down' ? 1 : key.name === 'up' ? -1
      : isPageDownKey(key) ? rows : isPageUpKey(key) ? -rows : 0
    if (delta || key.name === 'home' || key.name === 'end') {
      key.preventDefault()
      key.stopPropagation()
      if (key.name === 'home') scroll.current?.scrollTo(0)
      else if (key.name === 'end') scroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      else scroll.current?.scrollBy(delta)
    }
  })

  const done = todos.filter(todo => todo.status === 'completed').length
  const active = todos.filter(todo => todo.status === 'in_progress').length
  const inspected = inspection?.goal
  const goalObjective = inspection ? inspected?.objective : info?.goal
  const goalPhase = inspection ? inspected?.phase : info?.goal_phase
  const criteria = inspected?.criteria ?? []
  useEffect(() => {
    setSelectedCriterion(value => criteria.length ? Math.min(value, criteria.length - 1) : 0)
  }, [criteria.length])
  const now = Date.now()
  const timeLimit = inspected?.maxDurationMs !== undefined && inspected.createdAt !== undefined
    ? {
        elapsedMs: Math.min(inspected.maxDurationMs, Math.max(0, now - inspected.createdAt)),
        remainingMs: Math.max(0, inspected.createdAt + inspected.maxDurationMs - now),
        expired: now >= inspected.createdAt + inspected.maxDurationMs,
      }
    : null
  const tokenUsage = inspection?.tokenUsage ?? null
  const tokenUsageLine = inspection ? tokenUsageDisplay(inspected, tokenUsage, terminal.width < 60) : null
  const continuationLine = continuationDisplay(inspection?.continuation ?? null, terminal.width < 60)
  const roundsPart = inspected
    ? ` · rounds ${inspected.roundsStarted}/${inspected.maxGoalRounds === Number.MAX_SAFE_INTEGER ? 'unlimited' : inspected.maxGoalRounds}`
    : ''
  const todosPart = ` · ${done}/${todos.length} done · ${active} active`
  const headerMeta =
    inspected && innerWidth < 48
      ? `${goalPhase ?? 'No active goal'}${roundsPart}`
      : `${goalPhase ?? 'No active goal'}${roundsPart}${todosPart}`
  const scrollRuleWidth = Math.max(10, innerWidth - 2)
  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      position="absolute"
      top={0}
      width="100%"
      zIndex={150}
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
        {fullHeight >= 24
          ? <SectionRuleHeader label="Goal & Todos" meta={headerMeta} t={t} width={innerWidth} />
          : <Text bold color={t.color.text}>Goal & Todos</Text>}
        {fullHeight < 24 ? <Text color={t.ds.secondary} wrap="wrap">{headerMeta}</Text> : null}
        {timeLimit ? <Text color={timeLimit.expired ? t.color.warn : t.ds.secondary}>TIME LIMIT · elapsed {formatDuration(timeLimit.elapsedMs)} · remaining {formatDuration(timeLimit.remainingMs)}{timeLimit.expired ? ' · EXPIRED' : ''}</Text> : null}
        {tokenUsageLine ? <Text color={tokenUsageLine.warning ? t.color.warn : t.ds.secondary}>{tokenUsageLine.text}</Text> : null}
        {continuationLine ? <Text color={inspection?.continuation?.state === 'interrupted' ? t.color.warn : t.ds.secondary} wrap="wrap">{continuationLine}{inspection?.continuation?.state === 'queued' && inspected?.activation === 'disarmed' ? ' · /goal resume required' : ''}</Text> : null}
        {inspectionLoading ? <Text color={t.ds.secondary}>Refreshing goal details…</Text> : null}
        {inspectionError && fullWidth >= 60 ? <Text color={t.color.error} wrap="wrap">Goal details unavailable: {inspectionError}</Text> : null}
        <scrollbox ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
          contentOptions={{ flexDirection: 'column', paddingRight: 1 }}>
          <Box flexDirection="column" flexShrink={0}>
            <Box flexDirection="column" flexShrink={0} paddingY={fullHeight < 24 ? 0 : 1}>
              {fullHeight >= 24 ? <SectionRuleHeader label="OBJECTIVE" t={t} width={scrollRuleWidth} /> : <Text bold color={t.color.accent}>OBJECTIVE</Text>}
              <Text color={t.color.text} wrap="wrap">{goalObjective || 'No goal set. Use /goal to create one.'}</Text>
            </Box>
            {inspected?.currentMilestone ? <Box flexDirection="column" flexShrink={0} paddingY={fullHeight < 24 ? 0 : 1}>
              <Text bold color={t.ds.secondary}>{inspected.phase === 'complete' ? 'LAST MILESTONE' : 'CURRENT MILESTONE'}</Text>
              <Text color={t.color.text} wrap="wrap">{inspected.currentMilestone}</Text>
            </Box> : null}
            {inspected?.blockedReason ? <Box flexDirection="column" paddingY={fullHeight < 24 ? 0 : 1}>
              <Text bold color={t.color.warn}>BLOCKER · {inspected.blockedReason.code}</Text>
              <Text color={t.color.warn} wrap="wrap">{inspected.blockedReason.message}</Text>
            </Box> : null}
            {inspection ? <Box flexDirection="column" flexShrink={0} paddingY={fullHeight < 24 ? 0 : 1}>
              {fullHeight >= 24 ? <SectionRuleHeader label="ACCEPTANCE CRITERIA" meta={`${criteria.length}`} t={t} width={scrollRuleWidth} /> : <Text bold color={t.ds.secondary}>ACCEPTANCE CRITERIA</Text>}
              {criteria.length ? criteria.map((criterion, idx) => (
                <Box id={`goal-criterion-${idx}`} key={criterion.id} flexDirection="column" flexShrink={0} marginTop={1}>
                  <Text color={criterion.evidence ? t.color.ok : selectedCriterion === idx ? t.color.accent : t.color.text} wrap="wrap">{selectedCriterion === idx ? '> ' : '  '}{criterion.evidence ? '✓' : '◇'} {criterion.description}</Text>
                  {criterion.evidence ? <Text color={criterion.evidence.kind === 'user-decision' ? t.color.ok : t.ds.secondary} wrap="wrap">{criterion.evidence.kind === 'user-decision' ? `Human decision (user confirmed): ${criterion.evidence.summary}${criterion.evidence.decisionId ? ` · decision ${shortRefId(criterion.evidence.decisionId)}` : ''}` : `Evidence (model-assessed relevance): ${criterion.evidence.summary}${criterion.evidence.toolCallId ? ` · tool ${shortRefId(criterion.evidence.toolCallId)}` : ''}`}</Text> : <Text color={t.ds.secondary}>Pending evidence</Text>}
                </Box>
              )) : <Text color={t.ds.secondary}>No declared criteria.</Text>}
            </Box> : null}
            {gateway && sid ? <Box flexDirection="column" flexShrink={0} paddingY={fullHeight < 24 ? 0 : 1}>
              {fullHeight >= 24 ? <SectionRuleHeader label="FOLLOW-UPS" meta="L manage" t={t} width={scrollRuleWidth} /> : <Text bold color={t.ds.secondary}>FOLLOW-UPS · L manage</Text>}
              <SessionFollowups t={t} sessionId={sid} expanded />
            </Box> : null}
            <Box paddingTop={fullHeight < 24 ? 0 : 1}>
              {fullHeight >= 24 ? <SectionRuleHeader label="TASK PLAN" meta={`${done}/${todos.length}`} t={t} width={scrollRuleWidth} /> : <Text bold color={t.ds.secondary}>TASK PLAN</Text>}
            </Box>
            {todos.length ? todos.map(todo => (
              <Box key={todo.id} flexDirection="row" flexShrink={0} marginTop={1} gap={1} paddingX={1} paddingY={fullHeight < 24 ? 0 : 1} backgroundColor={todo.status === 'in_progress' ? t.ds.selected : undefined}>
                <Text color={todo.status === 'completed' ? t.color.ok : todo.status === 'in_progress' ? t.color.accent : t.color.muted}>
                  {todo.status === 'completed' ? '✓' : todo.status === 'in_progress' ? '◌' : '◇'}
                </Text>
                <Box flexDirection="column" flexGrow={1} minWidth={0}>
                  <Text color={todo.status === 'completed' ? t.ds.secondary : t.color.text} wrap="wrap">{todo.content}</Text>
                  <Text color={t.ds.secondary}>{todo.status === 'in_progress' ? 'In progress' : todo.status === 'completed' ? 'Completed' : todo.status === 'cancelled' ? 'Cancelled' : 'Planned'}</Text>
                </Box>
              </Box>
            )) : <Text color={t.ds.secondary}>No todos yet.</Text>}
            {inspectionError && fullWidth < 60 ? <Box flexDirection="column" flexShrink={0} marginTop={1}><Text color={t.color.error} wrap="wrap">Goal details unavailable: {inspectionError}</Text></Box> : null}
          </Box>
        </scrollbox>
        {decisionCriterion !== null && decisionContext.current ? <Box flexDirection="column" flexShrink={0} marginTop={1} paddingY={fullHeight < 24 ? 0 : 1} borderSides={['top']} borderColor={t.ds.hairline}>
          <Text bold color={t.color.accent}>ACCEPT CRITERION · HUMAN DECISION</Text>
          <Text wrap="wrap">{decisionContext.current.description}</Text>
          <textarea key={`${decisionContext.current.sessionId}:${decisionContext.current.goalId}:${decisionContext.current.revision}:${decisionContext.current.criterionId}`} ref={decisionInput} focused={!decisionBusy} keyBindings={DECISION_KEY_BINDINGS} minHeight={2} maxHeight={3} focusedBackgroundColor={t.ds.selected} focusedTextColor={t.color.text} placeholder="Explain why you accept this criterion…" placeholderColor={t.color.muted} onContentChange={() => setDecisionDraft(decisionInput.current?.plainText ?? '')} onSubmit={() => { void submitDecision() }} />
          {decisionMessage ? <Text color={decisionMessage.includes('kept') || decisionMessage.startsWith('Enter') ? t.color.error : decisionMessage.startsWith('Criterion accepted') ? t.color.ok : t.ds.secondary} wrap="wrap">{decisionMessage}</Text> : null}
        </Box> : null}
        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          marginTop={fullHeight >= 24 ? 1 : 0}
          width="100%"
        >
          <KeyboardHintFooter
            optional={
              decisionCriterion !== null
                ? [{ key: 'Enter', action: 'accept' }, { key: 'Ctrl+R', action: 'review' }]
                : fullWidth < 60
                  ? criteria.length && inspected?.phase !== 'complete'
                    ? [{ key: 'Tab', action: 'select' }, { key: 'A', action: 'accept' }]
                    : [{ key: '↑↓', action: 'scroll' }]
                  : [
                      { key: 'Tab', action: 'select' },
                      { key: 'A/Enter', action: 'accept' },
                      { key: '↑↓', action: 'scroll' },
                      { key: 'R', action: 'refresh' },
                      { key: '⌃b/⌃f', action: 'page' },
                      { key: 'L', action: 'follow-ups' }
                    ]
            }
            pinned={[{ key: 'Esc', action: decisionCriterion !== null ? 'back' : 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
      </Box>
    </box>
  )
}
