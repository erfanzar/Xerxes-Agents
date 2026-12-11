// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { hostname } from 'node:os'

import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { SupervisorConfirmation, SupervisorMessage } from '../../client/hubParsers.js'
import type { TaskSummary, WorkspaceView } from '../../client/hubTypes.js'
import { liveSteps, stepPhrase } from '../../client/supervisorSteps.js'
import { focusComposer } from '../app/composerFocus.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState, releaseStartupSuperagent } from '../app/overlayStore.js'
import { STARTUP_SUPERAGENT_QUERY } from '../config/env.js'
import { GLYPH } from '../domain/nocturne.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { compactPreview } from '../lib/text.js'
import {
  $superagent,
  cancelSuperagentTurn,
  cleanLocalHostname,
  compactSuperagentLiveSteps,
  controlSuperagentDot,
  controlSuperagentWatch,
  detectLocalMachineId,
  filterSuperagentSlashCommands,
  formatSuperagentModelLabel,
  hasSupervisorModelFailure,
  loadSuperagentDots,
  loadSuperagentInbox,
  loadSuperagentJobs,
  loadSuperagentMemoryAndSchedules,
  markSuperagentInboxRead,
  openSuperagent,
  respondToSuperagentCard,
  retrySuperagent,
  runSuperagentSlashCommand,
  saveSuperagentConfig,
  selectSuperagentDot,
  selectSuperagentSessionRoster,
  sendToSuperagent,
  setSuperagentNotice,
  setSuperagentPane,
  setSuperagentPicker,
  type LocalMachineDetectContext,
  type SuperagentPane,
  type SuperagentRosterSession,
  type SuperagentTaskRelation,
  type SuperagentView
} from '../superagent/superagentSession.js'
import {
  jobStatusLabel,
  type SuperagentDotEntry,
  type SuperagentInboxEntry,
  type SuperagentJob,
  type SuperagentMemoryEntry,
  type SuperagentScheduleEntry,
  type SuperagentWatchEntry
} from '../superagent/jobs.js'
import type { Theme } from '../theme.js'

import { InlineSearchRow, truncateEnd, type KeyboardHint } from './dialogChrome.js'
import { StreamingMarkdown } from './messageLine.js'
import { ModelPicker } from './modelPicker.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner, ShimmerText, useShimmerTick } from './shimmerText.js'
import { SuperagentModelPicker } from './superagentModelPicker.js'

/** The launch message is sent once per process, however often the overlay remounts. */
let startupQuerySent = false

const PANE_LABELS: Readonly<Record<SuperagentPane, string>> = {
  chat: 'Chat',
  agents: 'Agents',
  jobs: 'Jobs',
  memory: 'Memory & Watches',
  inbox: 'Inbox',
  fleet: 'Fleet'
}

const SLASH_MENU_LIMIT = 6

/** One line for the header: where the link is and what XERXES is doing. */
export function superagentStatusLine(view: SuperagentView): string {
  if (view.phase === 'idle' || view.phase === 'opening') {
    return view.mode === 'local' ? 'connecting local Superagent…' : 'connecting to the Hub…'
  }
  if (view.phase === 'failed') return 'not connected'
  const connection = view.hub.connection
  switch (connection.state) {
    case 'connecting':
    case 'replaying':
      return 'connecting to the Hub…'
    case 'reconnecting':
      return `reconnecting (attempt ${connection.attempt})${view.offlineReason ? ` · ${view.offlineReason}` : ''}`
    case 'revoked':
      return `signed out · ${connection.reason}`
    case 'closed':
      return 'closed'
    case 'live': {
      const sup = view.hub.supervisor
      if (sup.phase === 'unsupported') return 'this Hub has no superagent'
      if (sup.phase === 'error') return sup.error ?? 'the thread could not be opened'
      if (sup.phase !== 'ready') return 'opening the thread…'
      if (sup.working) return stepPhrase(liveSteps(sup.steps, sup.messages)) ?? 'working…'
      return 'ready'
    }
  }
}

/** Rich header subtitle combining connection/turn status, deduped model/effort, machine, Autopilot, and pause/kill badges. */
export function superagentHeaderSummary(view: SuperagentView, detectCtx?: LocalMachineDetectContext): string {
  const parts: string[] = [superagentStatusLine(view)]
  const cfgState = view.hub.supervisorConfig
  const isLocal = view.mode === 'local'

  if (cfgState.config) {
    const effortPart = cfgState.config.effort ? ` (${cfgState.config.effort})` : ''
    if (isLocal) {
      const modelDisplay = formatSuperagentModelLabel(cfgState.config.profile, cfgState.config.model)
      parts.push(`${modelDisplay}${effortPart}`)
    } else {
      const localMachineId = detectLocalMachineId(view.hub.machines.list, view.hub.workspaces, detectCtx)
      const machineLabel = cfgState.config.machineLabel || cfgState.config.machineId
      const locality =
        view.hub.machines.list.length > 1 && localMachineId
          ? cfgState.config.machineId === localMachineId
            ? ' (this machine)'
            : ' (remote)'
          : ''
      parts.push(`${cfgState.config.model}${effortPart}`)
      if (machineLabel) {
        parts.push(`@${machineLabel}${locality}`)
      }
    }
  } else if (cfgState.status === 'unconfigured') {
    parts.push('no model · type /model')
  }

  const ap = view.hub.autopilot
  if (ap.all?.active) {
    parts.push(`Autopilot ${ap.all.mode}`)
  } else {
    const activeCount = ap.rows.filter(row => row.active).length
    if (activeCount > 0) {
      parts.push(`Autopilot (${activeCount})`)
    }
  }

  if (view.control?.data?.killed) {
    parts.push('KILLED')
  } else if (view.control?.data?.paused) {
    parts.push('PAUSED')
  }

  if (view.mode === 'hub' && view.phase === 'open') {
    parts.push('/local to run on this machine')
  }

  return parts.join(' · ')
}

/** Cards still waiting on the owner, oldest first. */
export function pendingCards(view: SuperagentView): readonly SupervisorConfirmation[] {
  return view.hub.supervisor.confirmations.filter(card => card.state === 'pending' && card.auto !== true)
}

function isActiveTask(task: TaskSummary): boolean {
  return task.status === 'working' || task.status === 'needs_you'
}

function needsModelChoiceHint(view: SuperagentView): boolean {
  if (view.hub.supervisorConfig.status === 'unconfigured') return true
  const err = view.hub.supervisor.error ?? ''
  return /choose .*model|model settings|no model/i.test(err)
}

function formatRunTime(value: number | string | null | undefined): string {
  if (value === null || value === undefined || value === '') return ''
  if (typeof value === 'number' && Number.isFinite(value)) {
    return new Date(value).toISOString().replace('T', ' ').slice(0, 16) + 'Z'
  }
  return String(value)
}

/** Format live turn elapsed seconds as `3s` or `1m 12s`. */
export function formatElapsedSeconds(totalSeconds: number): string {
  const secs = Math.max(0, Math.floor(totalSeconds))
  if (secs < 60) return `${secs}s`
  const mins = Math.floor(secs / 60)
  return `${mins}m ${secs % 60}s`
}

function measureHintsWidth(list: readonly KeyboardHint[]): number {
  let total = 0
  for (let i = 0; i < list.length; i += 1) {
    const h = list[i]!
    if (i > 0) total += 5 // '  ·  '
    total += stringWidth(h.key)
    if (h.label) total += 1 + stringWidth(h.label)
  }
  return total
}

function fitSuperagentHints(list: readonly KeyboardHint[], maxWidth: number): readonly KeyboardHint[] {
  if (list.length <= 1 || measureHintsWidth(list) <= maxWidth) return list
  const first = list[0]!
  const last = list[list.length - 1]!
  const middle = list.slice(1, -1)
  // Progressively shed optional middle hints from right to left, keeping first + Esc pinned.
  for (let keep = middle.length; keep >= 0; keep -= 1) {
    const candidate = [first, ...middle.slice(0, keep), last]
    if (measureHintsWidth(candidate) <= maxWidth) return candidate
  }
  return [last]
}

function formatMessageClock(at: string | number | undefined): string {
  if (at === undefined || at === '') return ''
  const ms = typeof at === 'number' ? at : Date.parse(at)
  if (!Number.isFinite(ms)) return ''
  const d = new Date(ms)
  const hh = String(d.getHours()).padStart(2, '0')
  const mm = String(d.getMinutes()).padStart(2, '0')
  return `${hh}:${mm}`
}

function MessageRow({ message, prevRole, t }: { message: SupervisorMessage; prevRole?: SupervisorMessage['role']; t: Theme }) {
  if (message.role === 'system') {
    const text = message.text.trim()
    if (!text) return null
    const isWarn = /\b(failed|failure|unknown|stopped|error|could not|cannot|unable|rejected|expired|needs you)\b/i.test(text)
    return (
      <Box flexShrink={0} marginBottom={1} paddingLeft={1}>
        <Text color={isWarn ? t.color.warn : t.ds.meta} wrap="wrap">
          {`· ${text}`}
        </Text>
      </Box>
    )
  }
  if (message.role === 'user') {
    const text = message.text.trimStart()
    if (!text) return null
    return (
      <Box flexDirection="row" flexShrink={0} marginBottom={1} marginTop={1}>
        <Box
          backgroundColor={t.color.userBandBg}
          flexDirection="row"
          flexGrow={1}
          paddingLeft={1}
          paddingRight={1}
          paddingY={0}
        >
          <Box flexShrink={0}>
            <Text bold color={t.color.accent}>{`${GLYPH.prompt} `}</Text>
          </Box>
          <Box flexDirection="column" flexGrow={1} minWidth={0}>
            <Text color={t.color.accent} wrap="wrap">
              {text}
            </Text>
          </Box>
        </Box>
      </Box>
    )
  }
  const consecutiveReply = prevRole === 'xerxes'
  const clock = consecutiveReply ? formatMessageClock(message.at) : ''
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} minWidth={0}>
      {consecutiveReply ? (
        <Box flexShrink={0} marginTop={1}>
          <Text color={t.ds.meta}>
            {clock ? `· update · ${clock}` : '· update'}
          </Text>
        </Box>
      ) : null}
      <StreamingMarkdown t={t} text={message.text.trimStart()} />
    </Box>
  )
}

function CardRow({ card, first, t }: { card: SupervisorConfirmation; first: boolean; t: Theme }) {
  const open = card.state === 'pending' && card.auto !== true
  if (!open) {
    const glyph = card.state === 'confirmed' ? '✓' : card.state === 'failed' ? '✗' : '·'
    const glyphColor = card.state === 'confirmed' ? t.color.ok : card.state === 'failed' ? t.color.warn : t.ds.meta
    const preview = card.summary ? ` · ${compactPreview(card.summary, 48)}` : ''
    return (
      <Box flexShrink={0} paddingLeft={1}>
        <Text color={t.ds.meta} wrap="truncate-end">
          <Span color={glyphColor}>{`${glyph} `}</Span>
          <Span color={t.ds.meta}>{`${card.state} · ${card.tool}${preview}`}</Span>
        </Text>
      </Box>
    )
  }
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1} paddingLeft={1}>
      <Text wrap="wrap">
        <Span bold color={t.color.warn}>{'◆ Needs your OK  '}</Span>
        <Span color={t.color.text}>{`${card.tool} · ${card.summary}`}</Span>
      </Text>
      {card.targets.length > 0 ? (
        <Text color={t.ds.secondary} wrap="wrap">{`  targets: ${card.targets.join(', ')}`}</Text>
      ) : null}
      {card.message ? <Text color={t.ds.meta} wrap="wrap">{`  ${card.message}`}</Text> : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={2}>
        <Box flexShrink={0} onMouseDown={() => void respondToSuperagentCard(card.id, 'confirm')}>
          <Text bold color={t.color.ok}>{'[Confirm]'}</Text>
        </Box>
        <Box flexShrink={0} onMouseDown={() => void respondToSuperagentCard(card.id, 'cancel')}>
          <Text color={t.color.warn}>{'[Cancel]'}</Text>
        </Box>
        {first ? <Text color={t.ds.meta}>{'Tab then y confirm · n reject'}</Text> : null}
      </Box>
    </Box>
  )
}

interface LocalEffortChoice {
  readonly effort: string | null
  readonly label: string
  readonly description: string
}

function LocalSuperagentEffortPicker({
  activeEffort,
  model,
  onClose,
  onSwitchModel,
  profile,
  t
}: {
  activeEffort: string | null
  model: string
  onClose: () => void
  onSwitchModel: () => void
  profile: string
  t: Theme
}) {
  const gateway = useOptionalGateway()
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [note, setNote] = useState('')
  const [choices, setChoices] = useState<readonly LocalEffortChoice[]>([])
  const [cursor, setCursor] = useState(0)

  useEffect(() => {
    let cancelled = false
    if (!profile || !model) {
      setChoices([])
      setLoading(false)
      return
    }
    setLoading(true)
    setError('')
    setNote('')

    const load = async () => {
      let rawLevels: Array<{ effort: string; description?: string }> = []
      let defaultEffort: string | null = null
      let levelNote = ''

      const gw = gateway?.gw
      if (gw) {
        let resolvedFromHubOptions = false
        try {
          const opts = (await gw.request('hub.models.options', { profile, model })) as {
            ok?: boolean
            efforts?: Array<{ effort?: string; description?: string }>
            default_effort?: string | null
          } | null
          if (opts && opts.ok !== false && Array.isArray(opts.efforts)) {
            rawLevels = opts.efforts
              .map(item => ({
                effort: String(item?.effort ?? '').trim(),
                ...(item?.description ? { description: String(item.description) } : {})
              }))
              .filter(item => Boolean(item.effort))
            defaultEffort = typeof opts.default_effort === 'string' && opts.default_effort.trim() ? opts.default_effort.trim() : null
            resolvedFromHubOptions = true
          }
        } catch {
          // Fall through to daemon reasoning_levels RPC.
        }

        if (!resolvedFromHubOptions) {
          try {
            const raw = (await gw.request('reasoning_levels', { profile, model })) as {
              levels?: Array<{ effort?: string; description?: string }>
              default?: string | null
              note?: string
            } | null
            if (raw && Array.isArray(raw.levels)) {
              rawLevels = raw.levels
                .map(item => ({
                  effort: String(item?.effort ?? '').trim(),
                  ...(item?.description ? { description: String(item.description) } : {})
                }))
                .filter(item => Boolean(item.effort))
            }
            if (raw && typeof raw.default === 'string' && raw.default.trim()) {
              defaultEffort = raw.default.trim()
            }
            if (raw && typeof raw.note === 'string' && raw.note.trim()) {
              levelNote = raw.note.trim()
            }
          } catch (cause) {
            if (!cancelled) {
              setError(cause instanceof Error ? cause.message : String(cause))
            }
          }
        }
      }

      if (cancelled) return

      const seen = new Set<string>()
      const next: LocalEffortChoice[] = [
        {
          effort: null,
          label: 'default',
          description: defaultEffort ? `Provider default (${defaultEffort})` : 'Let the provider decide'
        }
      ]
      for (const item of rawLevels) {
        const key = item.effort.toLowerCase()
        if (key === 'default' || seen.has(key)) continue
        seen.add(key)
        next.push({
          effort: item.effort,
          label: item.effort,
          description: item.description ?? ''
        })
      }
      setChoices(next)
      setNote(levelNote)
      const activeIdx = next.findIndex(choice => (choice.effort ?? null) === (activeEffort ?? null))
      setCursor(activeIdx >= 0 ? activeIdx : 0)
      setLoading(false)
    }

    void load()
    return () => {
      cancelled = true
    }
  }, [activeEffort, gateway, model, profile])

  const commit = (choice: LocalEffortChoice | undefined) => {
    if (!choice || saving || !profile || !model) return
    setSaving(true)
    setError('')
    void saveSuperagentConfig({
      machineId: 'local',
      profile,
      model,
      effort: choice.effort
    })
      .then(ok => {
        setSaving(false)
        if (ok) {
          setSuperagentNotice(`XERXES effort set to ${choice.effort ?? 'default'}.`)
          onClose()
        } else {
          setError('Could not save local Superagent effort.')
        }
      })
      .catch((cause: unknown) => {
        setSaving(false)
        setError(cause instanceof Error ? cause.message : String(cause))
      })
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    const key = event.name
    event.preventDefault()
    event.stopPropagation()

    if (key === 'escape') {
      onClose()
      return
    }
    if (event.ctrl && key === 'm') {
      onSwitchModel()
      return
    }
    if (loading || saving || choices.length === 0) return

    if (key === 'up' || (event.ctrl && key === 'p')) {
      setCursor(idx => (idx - 1 + choices.length) % choices.length)
      return
    }
    if (key === 'down' || (event.ctrl && key === 'n')) {
      setCursor(idx => (idx + 1) % choices.length)
      return
    }
    if (isAcceptKey(event)) {
      commit(choices[cursor])
    }
  })

  const modelLabel = profile && model ? formatSuperagentModelLabel(profile, model) : 'unconfigured'

  return (
    <Box
      borderColor={t.ds.divider}
      borderSides={['top']}
      flexDirection="column"
      flexShrink={0}
      marginTop={1}
      paddingTop={1}
      width="100%"
    >
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Text wrap="truncate-end">
          <Span bold color={t.ds.strong}>{'Thinking Effort (Local)'}</Span>
          <Span color={t.ds.secondary}>{`  · ${modelLabel}`}</Span>
        </Text>
        <Text color={t.ds.meta}>{'Ctrl+M model · Esc close'}</Text>
      </Box>

      {!profile || !model ? (
        <Box flexShrink={0} marginTop={1}>
          <Text color={t.color.warn} wrap="wrap">{'No model configured yet — press Ctrl+M or type /model first.'}</Text>
        </Box>
      ) : loading ? (
        <Box flexShrink={0} marginTop={1}>
          <Text color={t.ds.meta}>{'Loading reasoning levels…'}</Text>
        </Box>
      ) : (
        <Box flexDirection="column" flexShrink={0} marginTop={1}>
          {note ? <Text color={t.ds.secondary} wrap="wrap">{note}</Text> : null}
          {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
          {choices.map((choice, idx) => {
            const selected = idx === cursor
            const isCurrent = (choice.effort ?? null) === (activeEffort ?? null)
            return (
              <Box
                flexShrink={0}
                key={choice.label}
                onMouseDown={() => {
                  setCursor(idx)
                  commit(choice)
                }}
              >
                <Text wrap="truncate-end">
                  <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                  <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{choice.label}</Span>
                  {isCurrent ? <Span color={t.color.ok}>{' ●'}</Span> : null}
                  {choice.description ? <Span color={t.ds.meta}>{`  ${choice.description}`}</Span> : null}
                </Text>
              </Box>
            )
          })}
        </Box>
      )}

      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginTop={1} width="100%">
        <Text color={t.ds.meta} wrap="truncate-end">
          <Span color={t.ds.secondary}>{'↑/↓'}</Span>
          <Span color={t.ds.meta}>{' select  ·  '}</Span>
          <Span color={t.ds.secondary}>{'Enter'}</Span>
          <Span color={t.ds.meta}>{saving ? ' saving…' : ' apply'}</Span>
          <Span color={t.ds.meta}>{'  ·  '}</Span>
          <Span color={t.ds.secondary}>{'Ctrl+M'}</Span>
          <Span color={t.ds.meta}>{' model  ·  '}</Span>
          <Span color={t.ds.secondary}>{'Esc'}</Span>
          <Span color={t.ds.meta}>{' back'}</Span>
        </Text>
      </Box>
    </Box>
  )
}

function JobRow({ job, t }: { job: SuperagentJob; t: Theme }) {
  const last = job.evidence.at(-1)
  const blocked = Boolean(job.blockedBy && job.blockedBy.length > 0)
  const color =
    job.status === 'done'
      ? t.ds.secondary
      : job.status === 'escalated' || blocked
        ? t.color.warn
        : t.color.accent
  const runtimeLabel = job.runtime
    ? job.model
      ? `${job.runtime} (${job.model})`
      : job.runtime
    : job.model
      ? job.model
      : ''
  const artifactCount = job.artifacts?.length ?? 0

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span bold color={color}>{`${jobStatusLabel(job)}  `}</Span>
        <Span color={t.color.text}>{job.objective}</Span>
        {runtimeLabel ? <Span color={t.ds.secondary}>{`  [${runtimeLabel}]`}</Span> : null}
      </Text>
      <Text color={t.ds.meta} wrap="truncate-end">
        {`  ${job.workspaceId} · next: ${job.strategy}${job.taskId ? ` · task ${job.taskId}` : ''}${job.verifierTaskId ? ` · verifier ${job.verifierTaskId}` : ''}`}
      </Text>
      {job.blockedBy && job.blockedBy.length > 0 ? (
        <Text color={t.color.warn} wrap="wrap">
          {`  blocked by ${job.blockedBy.join(', ')}`}
        </Text>
      ) : job.dependsOn && job.dependsOn.length > 0 ? (
        <Text color={t.ds.meta} wrap="wrap">
          {`  depends on ${job.dependsOn.join(', ')}`}
        </Text>
      ) : null}
      {job.criteria.map((criterion, index) => (
        <Text color={t.ds.secondary} key={`${job.id}-c${index}`} wrap="wrap">{`  ${index + 1}. ${criterion}`}</Text>
      ))}
      {artifactCount > 0 && job.artifacts ? (
        <Box flexDirection="column" flexShrink={0}>
          <Text color={t.ds.secondary} wrap="wrap">
            {`  artifacts (${artifactCount}): ${job.artifacts
              .map(a => (a.path ? `${a.label} (${a.path})` : a.label))
              .join(' · ')}`}
          </Text>
          {job.artifacts[0]?.summary ? (
            <Text color={t.ds.meta} wrap="wrap">
              {`    ${compactPreview(job.artifacts[0].summary, 96)}`}
            </Text>
          ) : null}
        </Box>
      ) : null}
      {last ? <Text color={t.ds.meta} wrap="wrap">{`  last verdict (attempt ${last.attempt}): ${last.verdict} · ${last.summary}`}</Text> : null}
    </Box>
  )
}

function MemoryRow({ entry, t }: { entry: SuperagentMemoryEntry; t: Theme }) {
  const kindColor =
    entry.kind === 'preference' || entry.kind === 'playbook'
      ? t.color.accent
      : entry.kind === 'incident'
        ? t.color.warn
        : t.ds.secondary
  const metaParts = [
    ...(entry.workspaceHint ? [entry.workspaceHint] : []),
    ...(entry.tags.length > 0 ? [entry.tags.map(tag => `#${tag}`).join(' ')] : []),
    ...(entry.source ? [entry.source] : [])
  ]

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span bold color={kindColor}>{`[${entry.kind}] `}</Span>
        <Span bold color={t.color.text}>{entry.key}</Span>
        {metaParts.length > 0 ? <Span color={t.ds.meta}>{`  · ${metaParts.join(' · ')}`}</Span> : null}
      </Text>
      <Text color={t.ds.secondary} wrap="wrap">{`  ${entry.text}`}</Text>
    </Box>
  )
}

function ScheduleRow({ schedule, t }: { schedule: SuperagentScheduleEntry; t: Theme }) {
  const dotColor = schedule.enabled ? t.color.ok : t.ds.meta
  const nextAt = formatRunTime(schedule.nextRunAt)
  const metaParts = [
    schedule.cronExpr,
    ...(schedule.timezone ? [schedule.timezone] : []),
    ...(schedule.workspace ? [schedule.workspace] : []),
    schedule.enabled ? 'enabled' : 'paused',
    ...(nextAt ? [`next ${nextAt}`] : []),
    ...(schedule.lastStatus ? [`last ${schedule.lastStatus}`] : [])
  ]

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span color={dotColor}>{schedule.enabled ? '● ' : '○ '}</Span>
        <Span bold color={schedule.enabled ? t.color.text : t.ds.secondary}>{schedule.name}</Span>
        <Span color={t.ds.meta}>{`  · ${metaParts.join(' · ')}`}</Span>
      </Text>
      {schedule.reason ? (
        <Text color={t.ds.secondary} wrap="wrap">{`  ${schedule.reason}`}</Text>
      ) : null}
    </Box>
  )
}

function DotRow({
  activeThread,
  dot,
  onChat,
  selected,
  t
}: {
  activeThread: boolean
  dot: SuperagentDotEntry
  onChat: () => void
  selected: boolean
  t: Theme
}) {
  const dotGlyph = dot.status === 'active' ? '● ' : dot.status === 'paused' ? '○ ' : '· '
  const dotColor = dot.status === 'active' ? t.color.ok : t.ds.meta
  const nextWake = dot.nextWakeAt ? formatRunTime(dot.nextWakeAt) : ''
  const metaParts = [
    dot.status,
    ...(dot.cadenceCron ? [dot.cadenceCron] : []),
    ...(nextWake ? [`next ${nextWake}`] : []),
    `${dot.silentTicks} quiet · ${dot.wakeCount} ${dot.wakeCount === 1 ? 'wake' : 'wakes'}`,
    ...(dot.memoryCount > 0 ? [`${dot.memoryCount} mem`] : [])
  ]
  const paused = dot.status === 'paused'
  const retired = dot.status === 'retired'

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
      <Text wrap="wrap">
        <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
        <Span color={dotColor}>{dotGlyph}</Span>
        <Span bold color={activeThread ? t.color.accent : t.color.text}>{dot.name}</Span>
        {activeThread ? <Span color={t.color.accent}>{' (active thread)'}</Span> : null}
        <Span color={t.ds.meta}>{`  · ${metaParts.join(' · ')}`}</Span>
      </Text>
      {dot.charter ? (
        <Text color={t.ds.secondary} wrap="wrap">{`    ${compactPreview(dot.charter, 108)}`}</Text>
      ) : null}
      {dot.lastSummary ? (
        <Text color={t.ds.meta} wrap="wrap">
          {`    last${dot.lastOutcome ? ` (${dot.lastOutcome})` : ''}: ${compactPreview(dot.lastSummary, 96)}`}
        </Text>
      ) : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
        <Box flexShrink={0} onMouseDown={onChat}>
          <Text bold color={t.color.accent}>{'[Chat]'}</Text>
        </Box>
        {!retired ? (
          <Box flexShrink={0} onMouseDown={() => void controlSuperagentDot(dot.id, paused ? 'resume' : 'pause')}>
            <Text color={t.ds.secondary}>{paused ? '[Resume]' : '[Pause]'}</Text>
          </Box>
        ) : null}
        {!retired ? (
          <Box flexShrink={0} onMouseDown={() => void controlSuperagentDot(dot.id, 'wake_now')}>
            <Text color={t.color.ok}>{'[Wake]'}</Text>
          </Box>
        ) : null}
      </Box>
    </Box>
  )
}

function WatchRow({ watch, t }: { watch: SuperagentWatchEntry; t: Theme }) {
  const dotGlyph = watch.lastError ? '◆ ' : watch.enabled ? '● ' : '○ '
  const dotColor = watch.lastError ? t.color.warn : watch.enabled ? t.color.ok : t.ds.meta
  const targetLabel = watch.view ? `${watch.target} (${watch.view})` : watch.target
  const metaParts = [
    `${watch.changeCount} ${watch.changeCount === 1 ? 'change' : 'changes'}`,
    watch.enabled ? `every ${Math.round(watch.intervalSeconds / 60)}m` : 'paused'
  ]

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span color={dotColor}>{dotGlyph}</Span>
        <Span bold color={watch.enabled ? t.color.text : t.ds.secondary}>{`${watch.kind} · ${targetLabel}`}</Span>
        <Span color={t.ds.meta}>{`  · ${metaParts.join(' · ')}`}</Span>
      </Text>
      {watch.lastError ? (
        <Text color={t.color.warn} wrap="wrap">{`  error: ${compactPreview(watch.lastError, 96)}`}</Text>
      ) : watch.lastPreview ? (
        <Text color={t.ds.secondary} wrap="wrap">{`  ${compactPreview(watch.lastPreview, 96)}`}</Text>
      ) : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={2}>
        <Box flexShrink={0} onMouseDown={() => void controlSuperagentWatch(watch.id, 'check_now')}>
          <Text color={t.color.accent}>{'[Check]'}</Text>
        </Box>
        <Box flexShrink={0} onMouseDown={() => void controlSuperagentWatch(watch.id, 'toggle', !watch.enabled)}>
          <Text color={t.ds.secondary}>{watch.enabled ? '[Pause]' : '[Resume]'}</Text>
        </Box>
      </Box>
    </Box>
  )
}

function InboxRow({
  item,
  onOpen,
  selected,
  t
}: {
  item: SuperagentInboxEntry
  onOpen: () => void
  selected: boolean
  t: Theme
}) {
  const kindColor =
    item.kind === 'alert' || item.kind === 'decision'
      ? t.color.warn
      : item.kind === 'briefing'
        ? t.color.accent
        : t.color.ok
  const when = item.createdAt > 0 ? formatRunTime(item.createdAt) : ''

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
      <Box flexDirection="column" flexShrink={0} onMouseDown={onOpen}>
        <Text wrap="wrap">
          <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
          <Span color={item.read ? t.ds.meta : t.color.accent}>{item.read ? '○ ' : '● '}</Span>
          <Span bold color={kindColor}>{`[${item.kind}] `}</Span>
          <Span bold={selected || !item.read} color={selected ? t.color.accent : item.read ? t.ds.secondary : t.ds.strong}>
            {item.title}
          </Span>
          <Span color={t.ds.meta}>{`  · ${item.dotName}${when ? ` · ${when}` : ''}`}</Span>
        </Text>
        {item.body ? (
          <Text color={item.read ? t.ds.meta : t.ds.secondary} wrap="wrap">
            {`    ${compactPreview(item.body, 140)}`}
          </Text>
        ) : null}
      </Box>
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
        <Box flexShrink={0} onMouseDown={onOpen}>
          <Text bold={selected} color={t.color.accent}>{'[Open]'}</Text>
        </Box>
        {!item.read ? (
          <Box flexShrink={0} onMouseDown={() => void markSuperagentInboxRead(item.id)}>
            <Text color={t.ds.secondary}>{'[Mark read]'}</Text>
          </Box>
        ) : null}
      </Box>
    </Box>
  )
}

function InboxDetailView({
  item,
  onBack,
  t
}: {
  item: SuperagentInboxEntry
  onBack: () => void
  t: Theme
}) {
  const kindColor =
    item.kind === 'alert' || item.kind === 'decision'
      ? t.color.warn
      : item.kind === 'briefing'
        ? t.color.accent
        : t.color.ok
  const when = item.createdAt > 0 ? formatRunTime(item.createdAt) : ''

  return (
    <Box flexDirection="column" flexShrink={0} gap={1}>
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexShrink={0} onMouseDown={onBack}>
          <Text bold color={t.color.accent}>{'← Back to Inbox'}</Text>
        </Box>
        {!item.read ? (
          <Box flexShrink={0} onMouseDown={() => void markSuperagentInboxRead(item.id)}>
            <Text color={t.color.accent}>{'[Mark read]'}</Text>
          </Box>
        ) : null}
      </Box>
      <Text wrap="wrap">
        <Span bold color={kindColor}>{`[${item.kind}] `}</Span>
        <Span bold color={t.ds.strong}>{item.title}</Span>
      </Text>
      <Text color={t.ds.meta} wrap="wrap">
        {`${item.dotName}${when ? ` · ${when}` : ''}`}
      </Text>
      {item.body ? (
        <Box flexDirection="column" flexShrink={0} paddingTop={1}>
          <StreamingMarkdown t={t} text={item.body.trimStart()} />
        </Box>
      ) : (
        <Text color={t.ds.meta}>{'(No body content)'}</Text>
      )}
    </Box>
  )
}

const ROSTER_VISIBLE_LIMIT = 4

function shortRosterModel(model: string): string {
  const clean = model.trim()
  if (!clean) return ''
  const parts = clean.split('/').filter(Boolean)
  return parts.length > 1 ? (parts[parts.length - 1] ?? clean) : clean
}

function fitRosterRowText(
  session: SuperagentRosterSession,
  maxCols: number
): { readonly title: string; readonly meta: string } {
  const available = Math.max(12, maxCols - 4) // '  ' indent + 2-col glyph/spinner
  const shortModel = shortRosterModel(session.model)
  const agentsPart =
    session.activeSubagents > 0
      ? `${session.activeSubagents} ${session.activeSubagents === 1 ? 'agent' : 'agents'}`
      : ''
  const rel = session.relation ?? ''
  const core =
    session.status === 'working'
      ? (session.activity || 'working')
      : session.status === 'waiting'
        ? 'needs approval'
        : session.status === 'blocked'
          ? 'blocked'
          : session.status === 'failed'
            ? 'failed'
            : 'done'

  const candidates: readonly (readonly string[])[] =
    session.status === 'working'
      ? [
          [session.shortId, rel, core, shortModel, agentsPart].filter(Boolean),
          [session.shortId, rel, core, shortModel].filter(Boolean),
          [session.shortId, rel, core].filter(Boolean),
          [session.shortId, core].filter(Boolean),
          [core]
        ]
      : [
          [session.shortId, rel, core].filter(Boolean),
          [session.shortId, core].filter(Boolean),
          [core]
        ]

  const cleanTitle = session.title.replace(/\s+/g, ' ').trim() || session.shortId
  const minTitleCols = Math.min(stringWidth(cleanTitle), Math.min(22, Math.floor(available * 0.45)))

  let chosenMeta = ''
  for (const parts of candidates) {
    const suffix = parts.length > 0 ? ` · ${parts.join(' · ')}` : ''
    if (stringWidth(cleanTitle) + stringWidth(suffix) <= available) {
      return { title: cleanTitle, meta: suffix }
    }
    if (!chosenMeta && minTitleCols + stringWidth(suffix) <= available) {
      chosenMeta = suffix
    }
  }

  if (!chosenMeta) {
    const fallback = ` · ${core}`
    if (minTitleCols + stringWidth(fallback) <= available) {
      chosenMeta = fallback
    }
  }

  const titleBudget = Math.max(6, available - stringWidth(chosenMeta))
  return {
    title: truncateEnd(cleanTitle, titleBudget),
    meta: chosenMeta
  }
}

export function SuperagentSessionRoster({
  innerWidth,
  onSelectFleet,
  roster,
  shimmerTick,
  t
}: {
  innerWidth: number
  onSelectFleet: () => void
  roster: ReturnType<typeof selectSuperagentSessionRoster>
  shimmerTick: number
  t: Theme
}) {
  if (roster.sessions.length === 0) return null

  const summaryParts: string[] = []
  if (roster.workingCount > 0) summaryParts.push(`${roster.workingCount} working`)
  if (roster.waitingCount > 0) summaryParts.push(`${roster.waitingCount} waiting`)
  if (summaryParts.length === 0) {
    summaryParts.push(`${roster.sessions.length} ${roster.sessions.length === 1 ? 'recent' : 'recent'}`)
  }
  const summaryText = summaryParts.join(' · ')
  const leftCaptionText = `Sessions  ${summaryText}`
  const rightHintText = '6 · Fleet'
  const showRightHint = stringWidth(leftCaptionText) + 2 + stringWidth(rightHintText) <= innerWidth

  const visible = roster.sessions.slice(0, ROSTER_VISIBLE_LIMIT)
  const hiddenCount = Math.max(0, roster.sessions.length - visible.length)

  return (
    <Box
      borderColor={t.ds.divider}
      borderSides={['top']}
      flexDirection="column"
      flexShrink={0}
      paddingTop={1}
      width="100%"
    >
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexShrink={1} minWidth={0}>
          <Text wrap="truncate-end">
            <Span bold color={t.ds.strong}>{'Sessions'}</Span>
            <Span color={roster.waitingCount > 0 ? t.color.warn : roster.workingCount > 0 ? t.color.accent : t.ds.secondary}>
              {`  ${summaryText}`}
            </Span>
          </Text>
        </Box>
        {showRightHint ? (
          <Box flexShrink={0} onMouseDown={onSelectFleet} paddingLeft={2}>
            <Text color={t.ds.meta}>{rightHintText}</Text>
          </Box>
        ) : null}
      </Box>

      {visible.map(session => {
        const { title, meta } = fitRosterRowText(session, innerWidth)
        const dotColor =
          session.status === 'waiting' || session.status === 'blocked'
            ? t.color.warn
            : session.status === 'failed'
              ? t.color.error
              : t.color.ok
        const dotGlyph =
          session.status === 'waiting' || session.status === 'blocked'
            ? '◆ '
            : session.status === 'failed'
              ? '✗ '
              : '● '
        const metaColor =
          session.status === 'waiting' || session.status === 'blocked'
            ? t.color.warn
            : t.color.muted

        return (
          <Box flexShrink={0} key={session.key} onMouseDown={onSelectFleet}>
            <Text wrap="truncate-end">
              {session.status === 'working' ? (
                <>
                  <Span color={t.ds.caption}>{'  '}</Span>
                  <BrailleSpinner active t={t} tick={shimmerTick} />
                  <ShimmerText active bold t={t} text={title} tick={shimmerTick} />
                </>
              ) : (
                <>
                  <Span color={dotColor}>{`  ${dotGlyph}`}</Span>
                  <Span bold color={t.ds.strong}>{title}</Span>
                </>
              )}
              {meta ? <Span color={metaColor}>{meta}</Span> : null}
            </Text>
          </Box>
        )
      })}

      {hiddenCount > 0 ? (
        <Box flexShrink={0} onMouseDown={onSelectFleet}>
          <Text color={t.ds.meta} wrap="truncate-end">
            {`  +${hiddenCount} more · press 6 for Fleet`}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

function FleetWorkspaceRow({
  taskRelations,
  tasks,
  t,
  workspace
}: {
  taskRelations?: Readonly<Record<string, SuperagentTaskRelation>>
  tasks: readonly TaskSummary[]
  t: Theme
  workspace: WorkspaceView
}) {
  const activeTasks = tasks.filter(isActiveTask)
  const visibleTasks = tasks.filter(task => isActiveTask(task) || Boolean(taskRelations?.[`${workspace.id}:${task.id}`]))
  const isWarn = workspace.health === 'stale' || workspace.health === 'needs_operator' || workspace.health === 'connecting'
  const healthColor =
    workspace.health === 'online'
      ? t.color.ok
      : isWarn
        ? t.color.warn
        : t.ds.meta
  const dot = workspace.health === 'online' ? '●' : isWarn ? '◐' : '○'
  const metaParts = [
    workspace.health,
    ...(workspace.readOnly ? ['read-only'] : []),
    ...(workspace.models.length > 0 ? [`${workspace.models.length} models`] : []),
    `${activeTasks.length} active / ${tasks.length} tasks`
  ]

  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="truncate-end">
        <Span color={healthColor}>{`${dot} `}</Span>
        <Span bold color={t.color.text}>{workspace.label || workspace.id}</Span>
        {workspace.label && workspace.label !== workspace.id ? (
          <Span color={t.ds.meta}>{` (${workspace.id})`}</Span>
        ) : null}
        <Span color={t.ds.secondary}>{`  · ${metaParts.join(' · ')}`}</Span>
      </Text>
      {visibleTasks.slice(0, 5).map(task => {
        const rel = taskRelations?.[`${workspace.id}:${task.id}`]
        const relTag = rel ? ` [${rel.kind}]` : ''
        return (
          <Text color={t.ds.secondary} key={`${workspace.id}:${task.id}`} wrap="truncate-end">
            {`  ↳ ${task.status}${relTag} · ${compactPreview(task.title || task.id, 44)}${task.model ? ` · ${task.model}` : ''}${task.pendingCount > 0 ? ` · ${task.pendingCount} waiting` : ''}`}
          </Text>
        )
      })}
    </Box>
  )
}

export function SuperagentOverlay({ t }: { t: Theme }) {
  const view = useStore($superagent)
  const terminal = useTerminalDimensions()
  const pane: SuperagentPane = view.pane ?? 'chat'
  const activePicker = view.picker ?? null
  const [draft, setDraft] = useState('')
  const draftRef = useRef('')
  const [composing, setComposing] = useState(pane === 'chat')
  const [slashIdx, setSlashIdx] = useState(0)
  const [agentIdx, setAgentIdx] = useState(0)
  const [inboxIdx, setInboxIdx] = useState(0)
  const [openInboxId, setOpenInboxId] = useState<string | null>(null)
  const scrollRef = useRef<ScrollBoxRenderable | null>(null)
  const scrollAcceleration = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])

  const slashSuggestions = useMemo(
    () => (composing && !activePicker ? filterSuperagentSlashCommands(draft) : []),
    [activePicker, composing, draft]
  )

  useEffect(() => {
    setSlashIdx(idx => Math.max(0, Math.min(idx, Math.max(0, slashSuggestions.length - 1))))
  }, [slashSuggestions.length])

  const updateDraft = (update: string | ((prev: string) => string)) => {
    const next = typeof update === 'function' ? update(draftRef.current) : update
    draftRef.current = next
    setDraft(next)
    setSlashIdx(0)
  }

  useEffect(() => {
    if (pane !== 'chat') setComposing(false)
  }, [pane])

  useEffect(() => {
    void openSuperagent().then(() => {
      if (pane === 'agents') void loadSuperagentDots()
      else if (pane === 'jobs') void loadSuperagentJobs()
      else if (pane === 'memory') void loadSuperagentMemoryAndSchedules()
      else if (pane === 'inbox') void loadSuperagentInbox()
      if (startupQuerySent || !STARTUP_SUPERAGENT_QUERY) return
      startupQuerySent = true
      void sendToSuperagent(STARTUP_SUPERAGENT_QUERY)
    })
  }, [])

  const sup = view.hub.supervisor
  const isWorking = sup.working || sup.busy
  const roster = useMemo(() => selectSuperagentSessionRoster(view), [view])
  const shimmerTick = useShimmerTick(isWorking || roster.workingCount > 0)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)

  useEffect(() => {
    if (!isWorking) {
      setElapsedSeconds(0)
      return
    }
    const startedAt = Date.now()
    setElapsedSeconds(0)
    const timer = setInterval(() => {
      setElapsedSeconds(Math.max(1, Math.floor((Date.now() - startedAt) / 1000)))
    }, 1000)
    timer.unref?.()
    return () => clearInterval(timer)
  }, [isWorking])

  const live = view.phase === 'open' && view.hub.connection.state === 'live' && sup.phase === 'ready'
  const cards = pendingCards(view)
  const settledCards = sup.confirmations.filter(card => !(card.state === 'pending' && card.auto !== true)).slice(-2)

  const workspaceIds = view.hub.workspaceOrder.length > 0
    ? view.hub.workspaceOrder.filter(id => id in view.hub.workspaces)
    : Object.keys(view.hub.workspaces)
  const workspaces = workspaceIds
    .map(id => view.hub.workspaces[id])
    .filter((ws): ws is WorkspaceView => ws !== undefined)
  const allTasks = Object.values(view.hub.tasks)
  const activeTaskCount = allTasks.filter(isActiveTask).length

  const dotsList = view.dots?.list ?? []
  const activeDotsCount = dotsList.filter(dot => dot.status !== 'retired').length
  const inboxList = view.inbox?.list ?? []
  const inboxUnreadCount = view.inbox?.unreadCount ?? view.inboxUnread ?? 0
  const openInboxItem = openInboxId ? inboxList.find(item => item.id === openInboxId) ?? null : null

  useEffect(() => {
    const maxIdx = dotsList.length // 0 = main Superagent, 1..N = child Dots
    setAgentIdx(idx => Math.max(0, Math.min(idx, maxIdx)))
  }, [dotsList.length])

  useEffect(() => {
    const maxInbox = Math.max(0, inboxList.length - 1)
    setInboxIdx(idx => Math.max(0, Math.min(idx, maxInbox)))
  }, [inboxList.length])

  const openInboxEntry = (item: SuperagentInboxEntry) => {
    setOpenInboxId(item.id)
    scrollRef.current?.scrollTo(0)
    if (!item.read) {
      void markSuperagentInboxRead(item.id)
    }
  }

  const switchPane = (next: SuperagentPane) => {
    setSuperagentPicker(null)
    setSuperagentPane(next)
    setOpenInboxId(null)
    setComposing(false)
    if (next === 'agents') void loadSuperagentDots()
    else if (next === 'jobs') void loadSuperagentJobs()
    else if (next === 'memory') void loadSuperagentMemoryAndSchedules()
    else if (next === 'inbox') void loadSuperagentInbox()
  }

  const close = () => {
    setSuperagentPicker(null)
    releaseStartupSuperagent()
    patchOverlayState({ superagent: false })
    focusComposer()
  }

  const submit = () => {
    const text = draftRef.current.trim()
    if (!text) return
    // Intercept Superagent slash commands locally — never forward `/model`, `/effort`, etc. as chat prompts!
    if (text.startsWith('/')) {
      const selectedCmd = !/\s/.test(text) ? slashSuggestions[slashIdx] : undefined
      const exactMatch = !/\s/.test(text) && slashSuggestions.some(cmd => `/${cmd.name}` === text.toLowerCase())
      const commandText = !exactMatch && selectedCmd ? `/${selectedCmd.name}` : text
      updateDraft('')
      void runSuperagentSlashCommand(commandText)
      return
    }
    if (!live || sup.busy) return
    setSuperagentNotice(undefined)
    updateDraft('')
    void sendToSuperagent(text)
  }

  useKeyboard(event => {
    if (event.eventType === 'release') return
    // When the inline Model/Effort picker is active, it owns all keyboard input.
    if (activePicker !== null) return

    const key = event.name
    const seq = event.sequence ?? ''
    event.preventDefault()
    event.stopPropagation()

    if (key === 'escape') {
      if (composing && draftRef.current.startsWith('/')) {
        updateDraft('')
        return
      }
      if (sup.working) {
        void cancelSuperagentTurn()
        return
      }
      if (!composing) {
        if (pane === 'inbox' && openInboxItem !== null) {
          setOpenInboxId(null)
          scrollRef.current?.scrollTo(0)
          return
        }
        if (pane !== 'chat') {
          setSuperagentPane('chat')
        }
        setComposing(true)
        return
      }
      close()
      return
    }
    if (key === 'tab') {
      if (composing && slashSuggestions.length > 0) {
        const chosen = slashSuggestions[slashIdx]
        if (chosen) {
          updateDraft(`/${chosen.name}`)
        }
        return
      }
      if (pane !== 'chat') {
        const order: readonly SuperagentPane[] = ['chat', 'agents', 'jobs', 'memory', 'inbox', 'fleet']
        const next = order[(order.indexOf(pane) + 1) % order.length] ?? 'chat'
        switchPane(next)
        return
      }
      setComposing(value => !value)
      return
    }
    if (isPageUpKey(event)) {
      scrollRef.current?.scrollBy(-8)
      return
    }
    if (isPageDownKey(event)) {
      scrollRef.current?.scrollBy(8)
      return
    }

    if (composing) {
      if (slashSuggestions.length > 0 && (key === 'up' || key === 'down')) {
        const delta = key === 'up' ? -1 : 1
        setSlashIdx(idx => (idx + delta + slashSuggestions.length) % slashSuggestions.length)
        return
      }
      if (isAcceptKey(event)) {
        submit()
        return
      }
      if (key === 'backspace' || key === 'delete') {
        updateDraft(prev => Array.from(prev).slice(0, -1).join(''))
        return
      }
      if (event.ctrl && key === 'u') {
        updateDraft('')
        return
      }
      if (!event.ctrl && !event.meta && !event.super && seq && !/[\x00-\x1f\x7f]/u.test(seq)) {
        updateDraft(prev => prev + seq)
      }
      return
    }

    // Browse mode: switch tabs, act on cards/agents/inbox, control the turn and scroll.
    if (seq === '1') {
      switchPane('chat')
      return
    }
    if (seq === '2' || seq === 'a') {
      switchPane('agents')
      return
    }
    if (seq === '3') {
      switchPane('jobs')
      return
    }
    if (seq === '4' || seq === 'w' || seq === 's') {
      switchPane('memory')
      return
    }
    if (seq === '5') {
      switchPane('inbox')
      return
    }
    if (seq === '6' || seq === 'f') {
      switchPane('fleet')
      return
    }
    if (seq === 'm') {
      if (pane === 'inbox') {
        void markSuperagentInboxRead()
      } else {
        switchPane('memory')
      }
      return
    }
    if (seq === 'o') {
      switchPane(pane === 'jobs' ? 'chat' : 'jobs')
      return
    }
    if (seq === 'r') {
      if (pane === 'agents') void loadSuperagentDots()
      else if (pane === 'jobs') void loadSuperagentJobs()
      else if (pane === 'memory') void loadSuperagentMemoryAndSchedules()
      else if (pane === 'inbox') void loadSuperagentInbox()
      else void retrySuperagent()
      return
    }
    const first = cards[0]
    if (seq === 'y' && first) {
      void respondToSuperagentCard(first.id, 'confirm')
      return
    }
    if (seq === 'n' && first) {
      void respondToSuperagentCard(first.id, 'cancel')
      return
    }
    if (seq === 'x' && sup.working) {
      void cancelSuperagentTurn()
      return
    }
    if (pane === 'agents' && isAcceptKey(event)) {
      const targetDot = agentIdx === 0 ? null : dotsList[agentIdx - 1]?.id ?? null
      void selectSuperagentDot(targetDot)
      setComposing(true)
      return
    }
    if (pane === 'inbox' && openInboxItem !== null && (key === 'backspace' || key === 'left')) {
      setOpenInboxId(null)
      scrollRef.current?.scrollTo(0)
      return
    }
    if (pane === 'inbox' && openInboxItem === null && isAcceptKey(event)) {
      const targetItem = inboxList[inboxIdx]
      if (targetItem) {
        openInboxEntry(targetItem)
      }
      return
    }
    if (seq === 'i' || (pane === 'chat' && isAcceptKey(event))) {
      setOpenInboxId(null)
      setSuperagentPane('chat')
      setComposing(true)
      return
    }
    if (pane === 'agents' && (key === 'up' || seq === 'k')) {
      setAgentIdx(idx => Math.max(0, idx - 1))
      return
    }
    if (pane === 'agents' && (key === 'down' || seq === 'j')) {
      setAgentIdx(idx => Math.min(dotsList.length, idx + 1))
      return
    }
    if (pane === 'inbox' && openInboxItem === null && inboxList.length > 0 && (key === 'up' || seq === 'k')) {
      setInboxIdx(idx => Math.max(0, idx - 1))
      return
    }
    if (pane === 'inbox' && openInboxItem === null && inboxList.length > 0 && (key === 'down' || seq === 'j')) {
      setInboxIdx(idx => Math.min(inboxList.length - 1, idx + 1))
      return
    }
    if (key === 'up' || seq === 'k') scrollRef.current?.scrollBy(-2)
    else if (key === 'down' || seq === 'j') scrollRef.current?.scrollBy(2)
    else if (key === 'home') scrollRef.current?.scrollTo(0)
    else if (key === 'end') scrollRef.current?.scrollTo(Number.MAX_SAFE_INTEGER)
  })

  usePaste(event => {
    event.preventDefault()
    event.stopPropagation()
    if (!composing || activePicker !== null) return
    const text = new TextDecoder().decode(event.bytes).replace(/\r\n?/g, '\n')
    if (text) updateDraft(prev => prev + text)
  })

  const hints: KeyboardHint[] = composing
    ? slashSuggestions.length > 0
      ? [
          { key: '↑/↓', label: 'select' },
          { key: 'Tab', label: 'complete' },
          { key: 'Enter', label: 'run' },
          { key: 'Esc', label: 'clear' }
        ]
      : [
          { key: 'Enter', label: 'send' },
          { key: '/', label: 'commands' },
          { key: 'Tab', label: cards.length > 0 ? 'cards / tabs' : 'tabs' },
          { key: 'Esc', label: sup.working ? 'stop' : 'close' }
        ]
    : [
        { key: '1-6', label: 'tabs' },
        ...(pane === 'agents' ? [{ key: 'Enter', label: 'chat' }] : []),
        ...(pane === 'inbox' && openInboxItem === null && inboxList.length > 0 ? [{ key: 'Enter', label: 'open' }] : []),
        ...(pane === 'inbox' && openInboxItem !== null ? [{ key: 'Esc', label: 'list' }] : []),
        ...(pane === 'inbox' && inboxUnreadCount > 0 ? [{ key: 'm', label: 'mark all read' }] : []),
        ...(cards.length > 0 ? [{ key: 'y/n', label: 'confirm/reject' }] : []),
        { key: '↑/↓', label: pane === 'agents' || (pane === 'inbox' && openInboxItem === null && inboxList.length > 0) ? 'select' : 'scroll' },
        { key: 'r', label: pane === 'chat' ? 'reconnect' : 'refresh' },
        { key: 'i', label: 'write' },
        ...(pane === 'inbox' && openInboxItem !== null ? [] : [{ key: 'Esc', label: sup.working ? 'stop' : 'back' }])
      ]

  const localMachineId = useMemo(
    () => detectLocalMachineId(view.hub.machines.list, view.hub.workspaces),
    [view.hub.machines.list, view.hub.workspaces]
  )
  const modelFailed = hasSupervisorModelFailure(view)
  const isLocalMode = view.mode === 'local'
  const localHostLabel = cleanLocalHostname(view.localHostname) || cleanLocalHostname(hostname()) || 'this-machine'
  const statusText = superagentStatusLine(view)
  const cfg = view.hub.supervisorConfig.config
  const modelDisplay = cfg
    ? isLocalMode
      ? formatSuperagentModelLabel(cfg.profile, cfg.model)
      : cfg.model
    : ''
  const effortLabel = cfg?.effort ? cfg.effort : ''
  const remoteMachineLabel = !isLocalMode && cfg ? (cfg.machineLabel || cfg.machineId) : ''
  const remoteLocality =
    !isLocalMode && cfg && view.hub.machines.list.length > 1 && localMachineId
      ? cfg.machineId === localMachineId
        ? ' (this machine)'
        : ' (remote)'
      : ''

  const innerWidth = Math.max(20, terminal.width - 4)
  const activeDotName = view.activeDot?.name || (view.activeDotId ? dotsList.find(d => d.id === view.activeDotId)?.name || view.activeDotId : '')
  const showDotBackHint = Boolean(activeDotName) && innerWidth >= 68
  const leftHeaderSuffix = activeDotName
    ? ` › ${activeDotName}${showDotBackHint ? ' (/agent main)' : ''}`
    : isLocalMode
      ? ` · ${localHostLabel}`
      : ' · Hub'
  const leftHeaderWidth = stringWidth(`Superagent${leftHeaderSuffix}`)
  const statusPrefixWidth = stringWidth(isWorking ? '● working' : `${live ? '●' : '○'} ${statusText}`)
  const rightHeaderBudget = Math.max(statusPrefixWidth, innerWidth - leftHeaderWidth - 2)

  const autopilotPart = view.hub.autopilot.all?.active
    ? `Autopilot ${view.hub.autopilot.all.mode}`
    : (() => {
        const activeApCount = view.hub.autopilot.rows.filter(row => row.active).length
        return activeApCount > 0 ? `Autopilot (${activeApCount})` : ''
      })()
  const safetyPart = view.control?.data?.killed ? 'KILLED' : view.control?.data?.paused ? 'PAUSED' : ''
  const modelWithEffortPart = cfg ? (effortLabel ? `${modelDisplay} · ${effortLabel}` : modelDisplay) : ''
  const remoteMachinePart = remoteMachineLabel ? `@${remoteMachineLabel}${remoteLocality}` : ''
  const unconfiguredPart = !cfg && view.hub.supervisorConfig.status === 'unconfigured' ? 'no model · type /model' : ''

  const headerCandidates: readonly (readonly string[])[] = [
    [modelWithEffortPart || unconfiguredPart, remoteMachinePart, autopilotPart, safetyPart].filter(Boolean),
    [modelWithEffortPart || unconfiguredPart, remoteMachinePart, safetyPart].filter(Boolean),
    [modelDisplay || unconfiguredPart, remoteMachinePart, safetyPart].filter(Boolean),
    [modelDisplay, safetyPart].filter(Boolean),
    [safetyPart].filter(Boolean),
    []
  ]
  const rightHeaderMetaParts =
    headerCandidates.find(parts => {
      const metaWidth = parts.length > 0 ? stringWidth(`  · ${parts.join(' · ')}`) : 0
      return statusPrefixWidth + metaWidth <= rightHeaderBudget
    }) ?? []

  const footerRightText = isLocalMode
    ? `local${modelDisplay ? ` · ${modelDisplay}` : ''}${effortLabel ? ` · ${effortLabel}` : ''}`
    : `hub${remoteMachineLabel ? ` · @${remoteMachineLabel}` : ''}${view.phase === 'open' ? ' · /local' : ''}`
  const fullHintsWidth = measureHintsWidth(hints)
  const rightFooterWidth = stringWidth(footerRightText)
  const showFooterRight = Boolean(footerRightText) && fullHintsWidth + 2 + rightFooterWidth <= innerWidth
  const visibleHints = showFooterRight ? hints : fitSuperagentHints(hints, innerWidth)

  const showModelHint = (needsModelChoiceHint(view) || modelFailed) && activePicker === null
  const placeholder = !live
    ? isLocalMode
      ? 'Starting local Superagent… (or / for commands)'
      : 'Waiting for the Hub… (or / for commands)'
    : sup.busy
      ? 'Sending…'
      : 'Ask anything, or / for commands'

  const fullTabs: readonly { id: SuperagentPane; keyNum: string; label: string; shortLabel: string; badge?: string; urgent?: boolean }[] = [
    { id: 'chat', keyNum: '1', label: 'Chat', shortLabel: 'Chat', ...(cards.length > 0 ? { badge: `${cards.length}` } : {}) },
    { id: 'agents', keyNum: '2', label: 'Satraps', shortLabel: 'Satraps', ...(activeDotsCount > 0 ? { badge: `${activeDotsCount}` } : {}) },
    { id: 'jobs', keyNum: '3', label: 'Jobs', shortLabel: 'Jobs', ...(view.jobs?.list.length ? { badge: `${view.jobs.list.length}` } : {}) },
    { id: 'memory', keyNum: '4', label: 'Memory & Watches', shortLabel: 'Memory' },
    { id: 'inbox', keyNum: '5', label: 'Inbox', shortLabel: 'Inbox', ...(inboxUnreadCount > 0 ? { badge: `${inboxUnreadCount}`, urgent: true } : {}) },
    { id: 'fleet', keyNum: '6', label: 'Fleet', shortLabel: 'Fleet', ...(workspaces.length > 0 ? { badge: `${workspaces.length}` } : {}) }
  ]
  const measureTabRow = (useShort: boolean, showAllBadges: boolean, gap: number): number =>
    fullTabs.reduce((sum, tab, i) => {
      const label = useShort ? tab.shortLabel : tab.label
      const badge = tab.badge && (showAllBadges || tab.urgent) ? ` (${tab.badge})` : ''
      return sum + (i > 0 ? gap : 0) + stringWidth(`${tab.keyNum} ${label}${badge}`)
    }, 0)
  let tabUseShort = false
  let tabShowAllBadges = true
  let tabGap = 3
  if (measureTabRow(false, true, 3) <= innerWidth) {
    tabUseShort = false
    tabShowAllBadges = true
    tabGap = 3
  } else if (measureTabRow(false, true, 2) <= innerWidth) {
    tabUseShort = false
    tabShowAllBadges = true
    tabGap = 2
  } else if (measureTabRow(true, true, 2) <= innerWidth) {
    tabUseShort = true
    tabShowAllBadges = true
    tabGap = 2
  } else if (measureTabRow(true, true, 1) <= innerWidth) {
    tabUseShort = true
    tabShowAllBadges = true
    tabGap = 1
  } else {
    tabUseShort = true
    tabShowAllBadges = false
    tabGap = 1
  }
  const tabs = fullTabs.map(tab => ({
    id: tab.id,
    keyNum: tab.keyNum,
    label: tabUseShort ? tab.shortLabel : tab.label,
    ...(tab.badge && (tabShowAllBadges || tab.urgent) ? { badge: tab.badge } : {}),
    ...(tab.urgent ? { urgent: true } : {})
  }))

  const visibleSlashStart = Math.max(0, Math.min(slashIdx - Math.floor(SLASH_MENU_LIMIT / 2), Math.max(0, slashSuggestions.length - SLASH_MENU_LIMIT)))
  const visibleSlash = slashSuggestions.slice(visibleSlashStart, visibleSlashStart + SLASH_MENU_LIMIT)
  const activeTurnSteps = isWorking ? liveSteps(sup.steps, sup.messages) : []
  const compactSteps = isWorking ? compactSuperagentLiveSteps(activeTurnSteps) : { items: [] }
  const liveStepText = compactSteps.activeText
  const elapsedLabel = elapsedSeconds > 0 ? formatElapsedSeconds(elapsedSeconds) : ''

  return (
    <Box flexDirection="column" flexGrow={1} height="100%" minHeight={0} paddingX={2} paddingY={1} width="100%">
      {/* Clean 1-row top bar: understated left identity, right animated status + model/effort */}
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexShrink={0} {...(activeDotName ? { onMouseDown: () => void selectSuperagentDot(null) } : {})}>
          <Text wrap="truncate-end">
            <Span bold color={t.ds.strong}>{'Superagent'}</Span>
            {activeDotName ? (
              <>
                <Span bold color={t.color.accent}>{` › ${activeDotName}`}</Span>
                {showDotBackHint ? <Span color={t.ds.meta}>{' (/agent main)'}</Span> : null}
              </>
            ) : (
              <Span color={t.ds.secondary}>{leftHeaderSuffix}</Span>
            )}
          </Text>
        </Box>
        <Box flexShrink={1} justifyContent="flex-end" minWidth={0} paddingLeft={2}>
          <Text wrap="truncate-end">
            {isWorking ? (
              <>
                <BrailleSpinner active t={t} tick={shimmerTick} />
                <ShimmerText active t={t} text="working" tick={shimmerTick} />
              </>
            ) : live ? (
              <>
                <Span color={t.color.ok}>{'● '}</Span>
                <Span color={t.ds.secondary}>{statusText}</Span>
              </>
            ) : (
              <Span color={view.phase === 'failed' ? t.color.warn : t.ds.meta}>{`○ ${statusText}`}</Span>
            )}
            {rightHeaderMetaParts.length > 0 ? (
              <Span color={t.ds.meta}>{`  · ${rightHeaderMetaParts.join(' · ')}`}</Span>
            ) : null}
          </Text>
        </Box>
      </Box>

      {/* Clean tab bar with generous spacing & full-width bottom hairline */}
      <Box
        borderColor={t.ds.divider}
        borderSides={['bottom']}
        flexDirection="row"
        flexShrink={0}
        gap={tabGap}
        marginTop={1}
        paddingBottom={1}
        width="100%"
      >
        {tabs.map(tab => {
          const active = pane === tab.id
          return (
            <Box
              flexShrink={0}
              key={tab.id}
              onMouseDown={() => switchPane(tab.id)}
            >
              <Text wrap="truncate-end">
                {active ? (
                  <Span bold color={t.color.accent}>{'● '}</Span>
                ) : (
                  <Span color={t.ds.meta}>{`${tab.keyNum} `}</Span>
                )}
                <Span bold={active} color={active ? t.ds.strong : t.ds.secondary}>{tab.label}</Span>
                {tab.badge ? (
                  <Span bold={tab.urgent === true} color={tab.urgent ? t.color.accent : active ? t.color.accent : t.ds.meta}>
                    {` (${tab.badge})`}
                  </Span>
                ) : null}
              </Text>
            </Box>
          )
        })}
      </Box>

      {view.phase === 'failed' ? (
        <Box flexDirection="column" flexGrow={1} paddingTop={1} paddingX={1}>
          <Text color={t.color.warn} wrap="wrap">{view.error ?? 'The Hub could not be reached.'}</Text>
          <Text color={t.ds.meta} wrap="wrap">{'Press Tab then r to try again, or Esc to close.'}</Text>
        </Box>
      ) : pane === 'agents' ? (
        <scrollbox
          contentOptions={{ flexDirection: 'column', gap: 1, paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
        >
          <Text bold color={t.ds.strong}>{'Satraps (Persistent Agents)'}</Text>
          {/* Main Superagent row (index 0) */}
          <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
            <Text wrap="wrap">
              <Span bold={agentIdx === 0} color={t.color.accent}>{agentIdx === 0 ? '> ' : '  '}</Span>
              <Span color={t.color.ok}>{'● '}</Span>
              <Span bold color={!view.activeDotId ? t.color.accent : t.color.text}>{'Superagent'}</Span>
              {!view.activeDotId ? <Span color={t.color.accent}>{' (active thread)'}</Span> : null}
              <Span color={t.ds.meta}>{'  · primary supervisor'}</Span>
            </Text>
            <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
              <Box flexShrink={0} onMouseDown={() => { void selectSuperagentDot(null); setComposing(true) }}>
                <Text bold color={t.color.accent}>{'[Chat]'}</Text>
              </Box>
            </Box>
          </Box>
          {view.dots?.phase === 'loading' && dotsList.length === 0 ? (
            <Text color={t.ds.meta}>{'  Loading persistent agents…'}</Text>
          ) : view.dots?.phase === 'unsupported' ? (
            <Text color={t.ds.meta} wrap="wrap">{'  Persistent Satraps are not supported by this Hub version.'}</Text>
          ) : view.dots?.error ? (
            <Text color={t.color.warn} wrap="wrap">{`  ${view.dots.error}`}</Text>
          ) : dotsList.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">{'  No Satraps commissioned yet. Ask XERXES to spawn a dedicated watcher or specialist Satrap.'}</Text>
          ) : (
            dotsList.map((dot, idx) => (
              <DotRow
                activeThread={view.activeDotId === dot.id}
                dot={dot}
                key={dot.id}
                onChat={() => {
                  void selectSuperagentDot(dot.id)
                  setComposing(true)
                }}
                selected={agentIdx === idx + 1}
                t={t}
              />
            ))
          )}
        </scrollbox>
      ) : pane === 'jobs' ? (
        <scrollbox
          contentOptions={{ flexDirection: 'column', gap: 1, paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
        >
          {view.jobs?.phase === 'loading' && view.jobs.list.length === 0 ? <Text color={t.ds.meta}>{'Loading jobs…'}</Text> : null}
          {view.jobs?.error ? <Text color={t.color.warn} wrap="wrap">{view.jobs.error}</Text> : null}
          {view.jobs?.phase === 'ready' && view.jobs.list.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">{'No jobs yet. Ask XERXES to take on something and it will track it here until it is verified done or needs you.'}</Text>
          ) : null}
          {(view.jobs?.list ?? []).map(job => <JobRow job={job} key={job.id} t={t} />)}
        </scrollbox>
      ) : pane === 'memory' ? (
        <scrollbox
          contentOptions={{ flexDirection: 'column', gap: 1, paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
        >
          <Text bold color={t.ds.strong}>{'Operator Memory'}</Text>
          {view.memory?.phase === 'loading' && view.memory.list.length === 0 ? (
            <Text color={t.ds.meta}>{'  Loading operator memory…'}</Text>
          ) : view.memory?.phase === 'unsupported' ? (
            <Text color={t.ds.meta} wrap="wrap">{'  Operator memory is not supported by this Hub version.'}</Text>
          ) : view.memory?.error ? (
            <Text color={t.color.warn} wrap="wrap">{`  ${view.memory.error}`}</Text>
          ) : view.memory?.phase === 'ready' && view.memory.list.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">{'  No operator memory entries yet. Preferences, playbooks, and facts XERXES remembers across workspaces appear here.'}</Text>
          ) : (
            (view.memory?.list ?? []).map(entry => <MemoryRow entry={entry} key={`${entry.kind}:${entry.key}`} t={t} />)
          )}

          <Box flexDirection="column" flexShrink={0} marginTop={1}>
            <Text bold color={t.ds.strong}>{'Recurring Schedules'}</Text>
          </Box>
          {view.schedules?.phase === 'loading' && view.schedules.list.length === 0 ? (
            <Text color={t.ds.meta}>{'  Loading recurring schedules…'}</Text>
          ) : view.schedules?.phase === 'unsupported' ? (
            <Text color={t.ds.meta} wrap="wrap">{'  Recurring schedules are not supported by this Hub version.'}</Text>
          ) : view.schedules?.error ? (
            <Text color={t.color.warn} wrap="wrap">{`  ${view.schedules.error}`}</Text>
          ) : view.schedules?.phase === 'ready' && view.schedules.list.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">{'  No recurring schedules configured yet.'}</Text>
          ) : (
            (view.schedules?.list ?? []).map(schedule => <ScheduleRow key={schedule.id} schedule={schedule} t={t} />)
          )}

          <Box flexDirection="column" flexShrink={0} marginTop={1}>
            <Text bold color={t.ds.strong}>{'World Watchers'}</Text>
          </Box>
          {view.watches?.phase === 'loading' && view.watches.list.length === 0 ? (
            <Text color={t.ds.meta}>{'  Loading world watchers…'}</Text>
          ) : view.watches?.phase === 'unsupported' ? (
            <Text color={t.ds.meta} wrap="wrap">{'  World watchers are not supported by this Hub version.'}</Text>
          ) : view.watches?.error ? (
            <Text color={t.color.warn} wrap="wrap">{`  ${view.watches.error}`}</Text>
          ) : view.watches?.phase === 'ready' && view.watches.list.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">{'  No world watchers configured yet. Ask Superagent to watch a GitHub repo or web page at $0 idle cost.'}</Text>
          ) : (
            (view.watches?.list ?? []).map(watch => <WatchRow key={watch.id} t={t} watch={watch} />)
          )}
        </scrollbox>
      ) : pane === 'inbox' ? (
        <scrollbox
          contentOptions={{ flexDirection: 'column', gap: 1, paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
        >
          {openInboxItem ? (
            <InboxDetailView
              item={openInboxItem}
              onBack={() => {
                setOpenInboxId(null)
                scrollRef.current?.scrollTo(0)
              }}
              t={t}
            />
          ) : (
            <>
              <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
                <Text wrap="truncate-end">
                  <Span bold color={t.ds.strong}>{'Proactive Inbox'}</Span>
                  <Span color={inboxUnreadCount > 0 ? t.color.accent : t.ds.meta}>
                    {`  · ${inboxUnreadCount} unread`}
                  </Span>
                </Text>
                {inboxUnreadCount > 0 ? (
                  <Box flexShrink={0} onMouseDown={() => void markSuperagentInboxRead()}>
                    <Text color={t.color.accent}>{'[Mark all read]'}</Text>
                  </Box>
                ) : null}
              </Box>
              {view.inbox?.phase === 'loading' && inboxList.length === 0 ? (
                <Text color={t.ds.meta}>{'  Loading inbox…'}</Text>
              ) : view.inbox?.phase === 'unsupported' ? (
                <Text color={t.ds.meta} wrap="wrap">{'  Proactive inbox is not supported by this Hub version.'}</Text>
              ) : view.inbox?.error ? (
                <Text color={t.color.warn} wrap="wrap">{`  ${view.inbox.error}`}</Text>
              ) : view.inbox?.phase === 'ready' && inboxList.length === 0 ? (
                <Text color={t.ds.meta} wrap="wrap">{'  Inbox is clear. Briefings, alerts, decisions, and completed Satrap results appear here.'}</Text>
              ) : (
                inboxList.map((item, idx) => (
                  <InboxRow
                    item={item}
                    key={item.id}
                    onOpen={() => {
                      setInboxIdx(idx)
                      openInboxEntry(item)
                    }}
                    selected={idx === inboxIdx}
                    t={t}
                  />
                ))
              )}
            </>
          )}
        </scrollbox>
      ) : pane === 'fleet' ? (
        <scrollbox
          contentOptions={{ flexDirection: 'column', gap: 1, paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
        >
          <Text bold color={t.ds.strong} wrap="truncate-end">
            {`${workspaces.length} ${workspaces.length === 1 ? 'workspace' : 'workspaces'} · ${activeTaskCount} active / ${allTasks.length} ${allTasks.length === 1 ? 'task' : 'tasks'}`}
          </Text>
          {workspaces.length === 0 ? (
            <Text color={t.ds.meta} wrap="wrap">
              {'  No workspaces connected yet. Connect a local or remote daemon to see fleet health and active sessions here.'}
            </Text>
          ) : (
            workspaces.map(workspace => (
              <FleetWorkspaceRow
                key={workspace.id}
                t={t}
                {...(view.taskRelations ? { taskRelations: view.taskRelations } : {})}
                tasks={allTasks.filter(task => task.workspaceId === workspace.id)}
                workspace={workspace}
              />
            ))
          )}
        </scrollbox>
      ) : (
        <scrollbox
          contentOptions={{ flexDirection: 'column', paddingTop: 1 }}
          ref={scrollRef}
          scrollAcceleration={scrollAcceleration}
          stickyScroll
          stickyStart="bottom"
          style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
          verticalScrollbarOptions={{ visible: false }}
        >
          {sup.messages.length === 0 && live ? (
            <Text color={t.ds.meta} wrap="wrap">
              {isLocalMode
                ? 'No messages yet. Superagent runs locally on this machine with access to your workspaces, tasks, memory, and schedules.'
                : 'No messages yet. Superagent watches every workspace on your Hub and can start, steer and stop tasks for you.'}
            </Text>
          ) : null}
          {sup.messages.map((message, index) => (
            <MessageRow
              key={message.id}
              message={message}
              {...(index > 0 && sup.messages[index - 1] ? { prevRole: sup.messages[index - 1]!.role } : {})}
              t={t}
            />
          ))}
          {settledCards.map(card => (
            <CardRow card={card} first={false} key={card.id} t={t} />
          ))}
          {cards.map((card, index) => (
            <CardRow card={card} first={index === 0} key={card.id} t={t} />
          ))}
          {isWorking ? (
            <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1}>
              {compactSteps.items.map((item, idx) => {
                const prev = idx > 0 ? compactSteps.items[idx - 1] : undefined
                if (item.kind === 'say') {
                  const needsGap = prev?.kind === 'tool_group' || prev?.kind === 'tool_single'
                  return (
                    <Box flexShrink={0} key={item.id} marginTop={needsGap ? 1 : 0}>
                      <Text color={t.ds.secondary} wrap="wrap">{item.text}</Text>
                    </Box>
                  )
                }
                if (item.kind === 'tool_single') {
                  const failed = item.state === 'error'
                  const label = failed && !/\(failed\)$/i.test(item.text) ? `${item.text} (failed)` : item.text
                  return (
                    <Text color={failed ? t.color.warn : t.ds.secondary} key={item.id} wrap="wrap">
                      <Span color={failed ? t.color.warn : t.color.ok}>{'● '}</Span>
                      {label}
                    </Text>
                  )
                }
                const hasFailures = item.failedCount > 0
                return (
                  <Text color={t.ds.secondary} key={item.id} wrap="wrap">
                    <Span color={hasFailures ? t.color.warn : t.color.ok}>{'● '}</Span>
                    <Span color={t.ds.secondary}>{item.summary}</Span>
                    {hasFailures ? <Span color={t.color.warn}>{` · ${item.failedCount} failed`}</Span> : null}
                  </Text>
                )
              })}
              <Text wrap="truncate-end">
                <BrailleSpinner active t={t} tick={shimmerTick} />
                <ShimmerText active t={t} text={liveStepText || 'Thinking…'} tick={shimmerTick} />
                {elapsedLabel ? <Span color={t.ds.meta}>{`  ${elapsedLabel}`}</Span> : null}
              </Text>
            </Box>
          ) : null}
        </scrollbox>
      )}

      {sup.error && view.phase !== 'failed' ? (
        <Text color={t.color.warn} wrap="wrap">{sup.error}</Text>
      ) : null}
      {showModelHint && view.phase !== 'failed' ? (
        <Text color={t.color.accent} wrap="wrap">
          {"Type /model to pick XERXES's model right here."}
        </Text>
      ) : null}
      {view.notice ? (
        <Text color={t.ds.secondary} wrap="wrap">{`· ${view.notice}`}</Text>
      ) : null}

      {pane === 'chat' && activePicker === null && view.phase !== 'failed' ? (
        <SuperagentSessionRoster
          innerWidth={innerWidth}
          onSelectFleet={() => switchPane('fleet')}
          roster={roster}
          shimmerTick={shimmerTick}
          t={t}
        />
      ) : null}

      {activePicker === 'model' && isLocalMode ? (
        <ModelPicker
          initialFilter={view.pickerFilter ?? ''}
          onCancel={() => {
            setSuperagentPicker(null)
            setComposing(true)
          }}
          onSelect={() => {}}
          t={t}
          target={{
            title: 'XERXES Model (Local)',
            scopeLabel: 'superagent',
            ...(view.hub.supervisorConfig.config?.profile
              ? { activeProfile: view.hub.supervisorConfig.config.profile }
              : {}),
            ...(view.hub.supervisorConfig.config?.model
              ? { activeModel: view.hub.supervisorConfig.config.model }
              : {}),
            hideAcp: true,
            onEffort: () => setSuperagentPicker('effort'),
            onPick: async ({ profile, model }) => {
              const saved = view.hub.supervisorConfig.config
              const same = saved?.profile === profile && saved?.model === model
              const ok = await saveSuperagentConfig({
                machineId: 'local',
                profile,
                model,
                effort: same ? (saved?.effort ?? null) : null
              })
              if (ok) {
                setSuperagentNotice(`XERXES model set to ${formatSuperagentModelLabel(profile, model)}.`)
                setSuperagentPicker(null)
                setComposing(true)
              }
            }
          }}
        />
      ) : activePicker === 'effort' && isLocalMode ? (
        <LocalSuperagentEffortPicker
          activeEffort={view.hub.supervisorConfig.config?.effort ?? null}
          model={view.hub.supervisorConfig.config?.model ?? ''}
          onClose={() => {
            setSuperagentPicker(null)
            setComposing(true)
          }}
          onSwitchModel={() => setSuperagentPicker('model')}
          profile={view.hub.supervisorConfig.config?.profile ?? ''}
          t={t}
        />
      ) : activePicker !== null ? (
        <SuperagentModelPicker
          config={view.hub.supervisorConfig}
          initialFilter={view.pickerFilter ?? ''}
          {...(localMachineId ? { localMachineId } : {})}
          machines={view.hub.machines}
          mode={activePicker}
          onClose={() => {
            setSuperagentPicker(null)
            setComposing(true)
          }}
          onSwitchMode={nextMode => setSuperagentPicker(nextMode)}
          preferLocalMachine={modelFailed}
          t={t}
          workspaces={view.hub.workspaces}
        />
      ) : (
        <Box
          borderColor={t.ds.divider}
          borderSides={['top']}
          flexDirection="column"
          flexShrink={0}
          marginTop={1}
          paddingTop={1}
          width="100%"
        >
          {composing ? (
            <Box flexDirection="row" flexShrink={0} width="100%">
              <Text bold color={t.color.accent}>{'> '}</Text>
              <InlineSearchRow placeholder={placeholder} prefix="" t={t} value={draft} width={Math.max(14, terminal.width - 6)} />
            </Box>
          ) : (
            <Text color={t.ds.secondary} wrap="truncate-end">{`Browsing ${PANE_LABELS[pane]} · press 1-6 for tabs · i to write`}</Text>
          )}
          {visibleSlash.length > 0 ? (
            <Box flexDirection="column" flexShrink={0} marginTop={1} paddingLeft={1}>
              {visibleSlash.map((item, localIdx) => {
                const absIdx = visibleSlashStart + localIdx
                const selected = absIdx === slashIdx
                return (
                  <Box
                    flexShrink={0}
                    key={item.name}
                    onMouseDown={() => {
                      updateDraft('')
                      void runSuperagentSlashCommand(`/${item.name}`)
                    }}
                  >
                    <Text wrap="truncate-end">
                      <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
                      <Span bold={selected} color={selected ? t.ds.strong : t.color.text}>{`/${item.name}`}</Span>
                      <Span color={t.ds.meta}>{`  ${item.description}`}</Span>
                    </Text>
                  </Box>
                )
              })}
            </Box>
          ) : null}
          {/* Clean main-CLI-style bottom footer bar: left quiet hints, right local/hub model summary */}
          <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginTop={1} width="100%">
            <Box flexGrow={1} flexShrink={1} minWidth={0}>
              <Text color={t.ds.meta} wrap="truncate-end">
                {visibleHints.map((h, i) => (
                  <Span key={`${h.key}:${h.label}:${i}`}>
                    {i > 0 ? <Span color={t.ds.separator}>{'  ·  '}</Span> : null}
                    <Span color={t.ds.secondary}>{h.key}</Span>
                    {h.label ? <Span color={t.ds.meta}>{` ${h.label}`}</Span> : null}
                  </Span>
                ))}
              </Text>
            </Box>
            {showFooterRight ? (
              <Box flexShrink={0} justifyContent="flex-end" paddingLeft={2}>
                <Text color={t.ds.meta} wrap="truncate-end">{footerRightText}</Text>
              </Box>
            ) : null}
          </Box>
        </Box>
      )}
    </Box>
  )
}
