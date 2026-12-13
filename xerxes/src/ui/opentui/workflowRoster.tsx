// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useStore } from '@nanostores/react'
import { useMemo } from 'react'
import { patchOverlayState } from '../app/overlayStore.js'
import { $spawnHistory, spawnHistoryForSession } from '../app/spawnHistoryStore.js'
import { useTurnSelector } from '../app/turnStore.js'
import { $uiState } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { fmtDuration, subagentElapsedSeconds } from '../lib/subagentElapsed.js'
import { fmtK } from '../lib/text.js'
import { summarizeWorkflowRoster } from '../lib/workflowRoster.js'
import type { Theme } from '../theme.js'
import type { SubagentProgress } from '../types.js'
import { Box, Span, Text } from './primitives.js'

const MAX_RUNNING = 6, MAX_FAILED = 4

export function WorkflowRoster({ archived = [], label, t }: { archived?: readonly SubagentProgress[]; label: string; t: Theme }) {
  const live = useTurnSelector(state => state.subagents), history = useStore($spawnHistory), sessionId = useStore($uiState).sid
  const summary = useMemo(() => {
    const past = [...spawnHistoryForSession(history, sessionId)].reverse().flatMap(s => s.subagents)
    return summarizeWorkflowRoster([...past, ...archived, ...live], label)
  }, [archived, history, label, live, sessionId])
  if (!summary.total) return null
  const omitted = Math.max(0, summary.running.length - MAX_RUNNING) + Math.max(0, summary.failures.length - MAX_FAILED)
  const agentIndent = summary.phases.length > 0 ? '    ' : '  '
  const visible = [...summary.running.slice(0, MAX_RUNNING).map(agent => ({ agent, color: t.color.accent })), ...summary.failures.slice(0, MAX_FAILED).map(agent => ({ agent, color: t.color.error }))]
  return (
    <Box flexDirection="column" flexShrink={0}>
      {summary.phases.map(p => (
        <Text key={p.name || 'batch'} wrap="truncate-end">
          <Span color={p.working ? t.color.accent : p.failed ? t.color.error : t.color.ok}>{`  ${GLYPH.tool} `}</Span>
          <Span bold color={t.ds.title}>{p.name || 'agents'}</Span>
          <Span color={t.color.muted}>{` · ${p.total} agent${p.total === 1 ? '' : 's'}${p.working ? ` · ${p.working} running` : ''}${p.done ? ` · ${p.done} done` : ''}${p.failed ? ` · ${p.failed} failed` : ''}`}</Span>
        </Text>
      ))}
      {visible.map(({ agent, color }) => {
        const elapsed = subagentElapsedSeconds(agent)
        const tokens = agent.inputTokens !== undefined ? ` · ${fmtK(agent.inputTokens + (agent.outputTokens ?? 0))} tok` : ''
        const model = agent.model ? ` · ${agent.model.split('/').pop()}` : ''
        const detail = agent.status === 'running' ? agent.notes.at(-1) ?? '' : agent.summary ?? agent.status
        return (
          <Box key={agent.id} onClick={() => patchOverlayState({ agents: true, agentsInspectId: agent.id })}>
            <Text wrap="truncate-end">
              <Span color={color}>{`${agentIndent}${GLYPH.tool} `}</Span>
              <Span color={t.color.text}>{agent.title || agent.name || agent.id}</Span>
              <Span color={t.color.muted}>{`${model}${elapsed === null ? '' : ` [${fmtDuration(elapsed)}]`}${tokens}${detail ? ` · ${detail.split('\n')[0]}` : ''}`}</Span>
            </Text>
          </Box>
        )
      })}
      {omitted > 0 ? <Text color={t.color.muted} wrap="truncate-end">{`${agentIndent}… +${omitted} more · F6 agents`}</Text> : null}
    </Box>
  )
}
