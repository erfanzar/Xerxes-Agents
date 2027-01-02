// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { hostname } from 'node:os'
import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'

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
  jobStatusLabel, type SuperagentDotEntry, type SuperagentInboxEntry, type SuperagentJob,
  type SuperagentMemoryEntry, type SuperagentScheduleEntry, type SuperagentWatchEntry
} from '../superagent/jobs.js'
import {
  $superagent, cancelSuperagentTurn, cleanLocalHostname, compactSuperagentLiveSteps, controlSuperagentDot,
  controlSuperagentWatch, detectLocalMachineId, filterSuperagentSlashCommands, formatSuperagentModelLabel,
  hasSupervisorModelFailure, loadSuperagentDots, loadSuperagentInbox, loadSuperagentJobs,
  loadSuperagentMemoryAndSchedules, markSuperagentInboxRead, openSuperagent, respondToSuperagentCard,
  retrySuperagent, runSuperagentSlashCommand, saveSuperagentConfig, selectSuperagentDot,
  selectSuperagentSessionRoster, sendToSuperagent, setSuperagentNotice, setSuperagentPane, setSuperagentPicker,
  type LocalMachineDetectContext, type SuperagentPane, type SuperagentRosterSession, type SuperagentTaskRelation,
  type SuperagentView
} from '../superagent/superagentSession.js'
import type { Theme } from '../theme.js'
import { InlineSearchRow, truncateEnd, type KeyboardHint } from './dialogChrome.js'
import { StreamingMarkdown } from './messageLine.js'
import { ModelPicker } from './modelPicker.js'
import {
  applyTextEditKey, clampIndex, consumeKey, cycleList, decodePasteText, SelectableRow,
  stepIndex, useAliveRef, useListKeys
} from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner, ShimmerText, useShimmerTick } from './shimmerText.js'
import { SuperagentModelPicker } from './superagentModelPicker.js'

/** The launch message is sent once per process, however often the overlay remounts. */
let startupQuerySent = false

const PANE_ORDER: readonly SuperagentPane[] = ['chat', 'agents', 'jobs', 'memory', 'inbox', 'fleet']
const PANE_LABELS: Readonly<Record<SuperagentPane, string>> = { chat: 'Chat', agents: 'Agents', jobs: 'Jobs', memory: 'Memory & Watches', inbox: 'Inbox', fleet: 'Fleet' }
const PANE_KEYS: Readonly<Record<string, SuperagentPane>> = { '1': 'chat', '2': 'agents', a: 'agents', '3': 'jobs', '4': 'memory', w: 'memory', s: 'memory', '5': 'inbox', '6': 'fleet', f: 'fleet' }
const PANE_LOADERS: Partial<Record<SuperagentPane, () => Promise<unknown>>> = { agents: loadSuperagentDots, jobs: loadSuperagentJobs, memory: loadSuperagentMemoryAndSchedules, inbox: loadSuperagentInbox }
const SLASH_MENU_LIMIT = 6
const ROSTER_VISIBLE_LIMIT = 4
const TAB_FIT_PLANS: readonly (readonly [boolean, boolean, number])[] = [[false, true, 3], [false, true, 2], [true, true, 2], [true, true, 1], [true, false, 1]]

/** One line for the header: where the link is and what Xerxes is doing. */
export function superagentStatusLine(view: SuperagentView): string {
  if (view.phase === 'idle' || view.phase === 'opening') return view.mode === 'local' ? 'connecting local Superagent…' : 'connecting to the Hub…'
  if (view.phase === 'failed') return 'not connected'
  const conn = view.hub.connection
  if (conn.state === 'connecting' || conn.state === 'replaying') return 'connecting to the Hub…'
  if (conn.state === 'reconnecting') return `reconnecting (attempt ${conn.attempt})${view.offlineReason ? ` · ${view.offlineReason}` : ''}`
  if (conn.state === 'revoked') return `signed out · ${conn.reason}`
  if (conn.state === 'closed') return 'closed'
  const sup = view.hub.supervisor
  if (sup.phase === 'unsupported') return 'this Hub has no superagent'
  if (sup.phase === 'error') return sup.error ?? 'the thread could not be opened'
  if (sup.phase !== 'ready') return 'opening the thread…'
  return sup.working ? (stepPhrase(liveSteps(sup.steps, sup.messages)) ?? 'working…') : 'ready'
}

const autopilotBadge = (ap: SuperagentView['hub']['autopilot']): string => {
  if (ap.all?.active) return `Autopilot ${ap.all.mode}`
  const n = ap.rows.filter(r => r.active).length
  return n > 0 ? `Autopilot (${n})` : ''
}

const remoteLocalitySuffix = (view: SuperagentView, machineId: string, localId: string | undefined): string =>
  view.hub.machines.list.length > 1 && localId ? (machineId === localId ? ' (this machine)' : ' (remote)') : ''

/** Rich header subtitle combining connection/turn status, deduped model/effort, machine, Autopilot, and pause/kill badges. */
export function superagentHeaderSummary(view: SuperagentView, detectCtx?: LocalMachineDetectContext): string {
  const parts: string[] = [superagentStatusLine(view)]
  const cfgState = view.hub.supervisorConfig
  if (cfgState.config) {
    const cfg = cfgState.config, effortPart = cfg.effort ? ` (${cfg.effort})` : ''
    if (view.mode === 'local') {
      parts.push(`${formatSuperagentModelLabel(cfg.profile, cfg.model)}${effortPart}`)
    } else {
      const localId = detectLocalMachineId(view.hub.machines.list, view.hub.workspaces, detectCtx)
      const label = cfg.machineLabel || cfg.machineId
      parts.push(`${cfg.model}${effortPart}`)
      if (label) parts.push(`@${label}${remoteLocalitySuffix(view, cfg.machineId, localId)}`)
    }
  } else if (cfgState.status === 'unconfigured') parts.push('no model · type /model')
  const ap = autopilotBadge(view.hub.autopilot)
  if (ap) parts.push(ap)
  if (view.control?.data?.killed) parts.push('KILLED')
  else if (view.control?.data?.paused) parts.push('PAUSED')
  if (view.mode === 'hub' && view.phase === 'open') parts.push('/local to run on this machine')
  return parts.join(' · ')
}

/** Cards still waiting on the owner, oldest first. */
export function pendingCards(view: SuperagentView): readonly SupervisorConfirmation[] {
  return view.hub.supervisor.confirmations.filter(c => c.state === 'pending' && c.auto !== true)
}

const isActiveTask = (task: TaskSummary): boolean => task.status === 'working' || task.status === 'needs_you'
const needsModelChoiceHint = (view: SuperagentView): boolean =>
  view.hub.supervisorConfig.status === 'unconfigured' || /choose .*model|model settings|no model/i.test(view.hub.supervisor.error ?? '')

const formatRunTime = (value: number | string | null | undefined): string =>
  value === null || value === undefined || value === '' ? ''
    : typeof value === 'number' && Number.isFinite(value) ? `${new Date(value).toISOString().replace('T', ' ').slice(0, 16)}Z` : String(value)

/** Format live turn elapsed seconds as `3s` or `1m 12s`. */
export function formatElapsedSeconds(totalSeconds: number): string {
  const secs = Math.max(0, Math.floor(totalSeconds))
  return secs < 60 ? `${secs}s` : `${Math.floor(secs / 60)}m ${secs % 60}s`
}

const measureHintsWidth = (list: readonly KeyboardHint[]): number =>
  list.reduce((sum, h, i) => sum + (i > 0 ? 5 : 0) + stringWidth(h.key) + (h.label ? 1 + stringWidth(h.label) : 0), 0)

function fitSuperagentHints(list: readonly KeyboardHint[], maxWidth: number): readonly KeyboardHint[] {
  if (list.length <= 1 || measureHintsWidth(list) <= maxWidth) return list
  const first = list[0]!, last = list[list.length - 1]!, middle = list.slice(1, -1)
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
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
}

const inboxKindColor = (kind: SuperagentInboxEntry['kind'], t: Theme): string =>
  kind === 'alert' || kind === 'decision' ? t.color.warn : kind === 'briefing' ? t.color.accent : t.color.ok

const ActionBtn = ({ bold = false, color, label, onPress }: { bold?: boolean; color: string; label: string; onPress: () => void }) => (
  <Box flexShrink={0} onMouseDown={onPress}><Text bold={bold} color={color}>{label}</Text></Box>
)

const HintLine = ({ hints, t }: { hints: readonly KeyboardHint[]; t: Theme }) => (
  <Text color={t.ds.meta} wrap="truncate-end">
    {hints.map((h, i) => (
      <Span key={`${h.key}:${h.label}:${i}`}>
        {i > 0 ? <Span color={t.ds.separator}>{'  ·  '}</Span> : null}
        <Span color={t.ds.secondary}>{h.key}</Span>
        {h.label ? <Span color={t.ds.meta}>{` ${h.label}`}</Span> : null}
      </Span>
    ))}
  </Text>
)

const PaneScroll = ({ children, scrollAcceleration, scrollRef, sticky = false }: {
  children: ReactNode; scrollAcceleration: MacOSScrollAccel; scrollRef: RefObject<ScrollBoxRenderable | null>; sticky?: boolean
}) => (
  <scrollbox
    contentOptions={{ flexDirection: 'column', paddingTop: 1, ...(sticky ? {} : { gap: 1 }) }}
    ref={scrollRef} scrollAcceleration={scrollAcceleration}
    {...(sticky ? { stickyScroll: true, stickyStart: 'bottom' as const, verticalScrollbarOptions: { visible: false } } : {})}
    style={{ flexGrow: 1, flexShrink: 1, minHeight: 1 }}
  >{children}</scrollbox>
)

interface AsyncListSection<T> { readonly phase?: string; readonly error?: string; readonly list: readonly T[] }

function ListSection<T>({ emptyText, indent = '  ', loadingText, render, requireReady = true, section, showItemsOnError = false, t, unsupportedText }: {
  emptyText: string; indent?: string; loadingText: string; render: (items: readonly T[]) => ReactNode
  requireReady?: boolean; section?: AsyncListSection<T> | undefined; showItemsOnError?: boolean; t: Theme; unsupportedText?: string
}) {
  const items = section?.list ?? []
  const isLoading = section?.phase === 'loading' && items.length === 0
  const isEmpty = items.length === 0 && (!requireReady || section?.phase === 'ready')
  if (showItemsOnError) {
    return (
      <>
        {isLoading ? <Text color={t.ds.meta}>{`${indent}${loadingText}`}</Text> : null}
        {section?.error ? <Text color={t.color.warn} wrap="wrap">{`${indent}${section.error}`}</Text> : null}
        {isEmpty ? <Text color={t.ds.meta} wrap="wrap">{`${indent}${emptyText}`}</Text> : null}
        {render(items)}
      </>
    )
  }
  if (isLoading) return <Text color={t.ds.meta}>{`${indent}${loadingText}`}</Text>
  if (section?.phase === 'unsupported' && unsupportedText) return <Text color={t.ds.meta} wrap="wrap">{`${indent}${unsupportedText}`}</Text>
  if (section?.error) return <Text color={t.color.warn} wrap="wrap">{`${indent}${section.error}`}</Text>
  if (isEmpty) return <Text color={t.ds.meta} wrap="wrap">{`${indent}${emptyText}`}</Text>
  return <>{render(items)}</>
}

function MessageRow({ message, prevRole, t }: { message: SupervisorMessage; prevRole?: SupervisorMessage['role']; t: Theme }) {
  if (message.role === 'system') {
    const text = message.text.trim()
    if (!text) return null
    const warn = /\b(failed|failure|unknown|stopped|error|could not|cannot|unable|rejected|expired|needs you)\b/i.test(text)
    return <Box flexShrink={0} marginBottom={1} paddingLeft={1}><Text color={warn ? t.color.warn : t.ds.meta} wrap="wrap">{`· ${text}`}</Text></Box>
  }
  if (message.role === 'user') {
    const text = message.text.trimStart()
    if (!text) return null
    return (
      <Box flexDirection="row" flexShrink={0} marginBottom={1} marginTop={1}>
        <Box backgroundColor={t.color.userBandBg} flexDirection="row" flexGrow={1} paddingLeft={1} paddingRight={1} paddingY={0}>
          <Box flexShrink={0}><Text bold color={t.color.accent}>{`${GLYPH.prompt} `}</Text></Box>
          <Box flexDirection="column" flexGrow={1} minWidth={0}><Text color={t.color.accent} wrap="wrap">{text}</Text></Box>
        </Box>
      </Box>
    )
  }
  const clock = prevRole === 'xerxes' ? formatMessageClock(message.at) : ''
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} minWidth={0}>
      {prevRole === 'xerxes' ? <Box flexShrink={0} marginTop={1}><Text color={t.ds.meta}>{clock ? `· update · ${clock}` : '· update'}</Text></Box> : null}
      <StreamingMarkdown t={t} text={message.text.trimStart()} />
    </Box>
  )
}

function CardRow({ card, first, t }: { card: SupervisorConfirmation; first: boolean; t: Theme }) {
  if (!(card.state === 'pending' && card.auto !== true)) {
    const glyph = card.state === 'confirmed' ? '✓' : card.state === 'failed' ? '✗' : '·'
    const color = card.state === 'confirmed' ? t.color.ok : card.state === 'failed' ? t.color.warn : t.ds.meta
    return (
      <Box flexShrink={0} paddingLeft={1}>
        <Text color={t.ds.meta} wrap="truncate-end">
          <Span color={color}>{`${glyph} `}</Span><Span color={t.ds.meta}>{`${card.state} · ${card.tool}${card.summary ? ` · ${compactPreview(card.summary, 48)}` : ''}`}</Span>
        </Text>
      </Box>
    )
  }
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1} paddingLeft={1}>
      <Text wrap="wrap"><Span bold color={t.color.warn}>{'◆ Needs your OK  '}</Span><Span color={t.color.text}>{`${card.tool} · ${card.summary}`}</Span></Text>
      {card.targets.length > 0 ? <Text color={t.ds.secondary} wrap="wrap">{`  targets: ${card.targets.join(', ')}`}</Text> : null}
      {card.message ? <Text color={t.ds.meta} wrap="wrap">{`  ${card.message}`}</Text> : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={2}>
        <ActionBtn bold color={t.color.ok} label="[Confirm]" onPress={() => void respondToSuperagentCard(card.id, 'confirm')} />
        <ActionBtn color={t.color.warn} label="[Cancel]" onPress={() => void respondToSuperagentCard(card.id, 'cancel')} />
        {first ? <Text color={t.ds.meta}>{'Tab then y confirm · n reject'}</Text> : null}
      </Box>
    </Box>
  )
}

interface LocalEffortChoice { readonly effort: string | null; readonly label: string; readonly description: string }

const parseEffortList = (raw: unknown): Array<{ effort: string; description?: string }> =>
  Array.isArray(raw) ? raw.map(item => {
    const rec = item as { effort?: unknown; description?: unknown } | null
    return { effort: String(rec?.effort ?? '').trim(), ...(rec?.description ? { description: String(rec.description) } : {}) }
  }).filter(item => Boolean(item.effort)) : []

function LocalSuperagentEffortPicker({ activeEffort, model, onClose, onSwitchModel, profile, t }: {
  activeEffort: string | null; model: string; onClose: () => void; onSwitchModel: () => void; profile: string; t: Theme
}) {
  const gateway = useOptionalGateway(), alive = useAliveRef()
  const [loading, setLoading] = useState(true), [saving, setSaving] = useState(false)
  const [error, setError] = useState(''), [note, setNote] = useState('')
  const [choices, setChoices] = useState<readonly LocalEffortChoice[]>([]), [cursor, setCursor] = useState(0)

  useEffect(() => {
    let cancelled = false
    if (!profile || !model) { setChoices([]); setLoading(false); return }
    setLoading(true); setError(''); setNote('')
    void (async () => {
      let rawLevels: Array<{ effort: string; description?: string }> = [], defaultEffort: string | null = null, levelNote = ''
      const gw = gateway?.gw
      if (gw) {
        let resolved = false
        try {
          const opts = (await gw.request('hub.models.options', { profile, model })) as { ok?: boolean; efforts?: unknown[]; default_effort?: string | null } | null
          if (opts && opts.ok !== false && Array.isArray(opts.efforts)) {
            rawLevels = parseEffortList(opts.efforts)
            defaultEffort = typeof opts.default_effort === 'string' && opts.default_effort.trim() ? opts.default_effort.trim() : null
            resolved = true
          }
        } catch { /* Fall through to daemon reasoning_levels RPC. */ }
        if (!resolved) {
          try {
            const raw = (await gw.request('reasoning_levels', { profile, model })) as { levels?: unknown[]; default?: string | null; note?: string } | null
            rawLevels = parseEffortList(raw?.levels)
            if (typeof raw?.default === 'string' && raw.default.trim()) defaultEffort = raw.default.trim()
            if (typeof raw?.note === 'string' && raw.note.trim()) levelNote = raw.note.trim()
          } catch (cause) { if (!cancelled) setError(cause instanceof Error ? cause.message : String(cause)) }
        }
      }
      if (cancelled) return
      const seen = new Set<string>()
      const next: LocalEffortChoice[] = [{ effort: null, label: 'default', description: defaultEffort ? `Provider default (${defaultEffort})` : 'Let the provider decide' }]
      for (const item of rawLevels) {
        const k = item.effort.toLowerCase()
        if (k !== 'default' && !seen.has(k)) { seen.add(k); next.push({ effort: item.effort, label: item.effort, description: item.description ?? '' }) }
      }
      setChoices(next); setNote(levelNote)
      const activeIdx = next.findIndex(c => (c.effort ?? null) === (activeEffort ?? null))
      setCursor(activeIdx >= 0 ? activeIdx : 0); setLoading(false)
    })()
    return () => { cancelled = true }
  }, [activeEffort, gateway, model, profile])

  const commit = (choice: LocalEffortChoice | undefined) => {
    if (!choice || saving || !profile || !model) return
    setSaving(true); setError('')
    void saveSuperagentConfig({ machineId: 'local', profile, model, effort: choice.effort })
      .then(ok => {
        if (!alive.current) return
        setSaving(false)
        if (ok) { setSuperagentNotice(`Xerxes effort set to ${choice.effort ?? 'default'}.`); onClose() }
        else setError('Could not save local Superagent effort.')
      })
      .catch((cause: unknown) => { if (alive.current) { setSaving(false); setError(cause instanceof Error ? cause.message : String(cause)) } })
  }

  useListKeys({
    count: choices.length, selected: cursor, onSelectIndex: setCursor, onAccept: idx => commit(choices[idx]), onClose, wrap: true,
    onKey: ev => {
      if (ev.ctrl && ev.name === 'm') { consumeKey(ev); onSwitchModel(); return true }
      if ((loading || saving || choices.length === 0) && ev.name !== 'escape') { consumeKey(ev); return true }
      return false
    }
  })

  const modelLabel = profile && model ? formatSuperagentModelLabel(profile, model) : 'unconfigured'
  return (
    <Box borderColor={t.ds.divider} borderSides={['top']} flexDirection="column" flexShrink={0} marginTop={1} paddingTop={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Text wrap="truncate-end"><Span bold color={t.ds.strong}>{'Thinking Effort (Local)'}</Span><Span color={t.ds.secondary}>{`  · ${modelLabel}`}</Span></Text>
        <Text color={t.ds.meta}>{'Ctrl+M model · Esc close'}</Text>
      </Box>
      {!profile || !model ? (
        <Box flexShrink={0} marginTop={1}><Text color={t.color.warn} wrap="wrap">{'No model configured yet — press Ctrl+M or type /model first.'}</Text></Box>
      ) : loading ? (
        <Box flexShrink={0} marginTop={1}><Text color={t.ds.meta}>{'Loading reasoning levels…'}</Text></Box>
      ) : (
        <Box flexDirection="column" flexShrink={0} marginTop={1}>
          {note ? <Text color={t.ds.secondary} wrap="wrap">{note}</Text> : null}
          {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
          {choices.map((choice, idx) => (
            <SelectableRow
              key={choice.label} label={choice.label} onClick={() => { setCursor(idx); commit(choice) }} padX={0} selected={idx === cursor} t={t}
              suffix={<>{(choice.effort ?? null) === (activeEffort ?? null) ? <Span color={t.color.ok}>{' ●'}</Span> : null}{choice.description ? <Span color={t.ds.meta}>{`  ${choice.description}`}</Span> : null}</>}
            />
          ))}
        </Box>
      )}
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginTop={1} width="100%">
        <HintLine hints={[{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: saving ? 'saving…' : 'apply' }, { key: 'Ctrl+M', label: 'model' }, { key: 'Esc', label: 'back' }]} t={t} />
      </Box>
    </Box>
  )
}

function JobRow({ job, t }: { job: SuperagentJob; t: Theme }) {
  const last = job.evidence.at(-1), blocked = Boolean(job.blockedBy?.length), artifacts = job.artifacts ?? []
  const color = job.status === 'done' ? t.ds.secondary : job.status === 'escalated' || blocked ? t.color.warn : t.color.accent
  const runtimeLabel = job.runtime ? (job.model ? `${job.runtime} (${job.model})` : job.runtime) : (job.model ?? '')
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap"><Span bold color={color}>{`${jobStatusLabel(job)}  `}</Span><Span color={t.color.text}>{job.objective}</Span>{runtimeLabel ? <Span color={t.ds.secondary}>{`  [${runtimeLabel}]`}</Span> : null}</Text>
      <Text color={t.ds.meta} wrap="truncate-end">{`  ${job.workspaceId} · next: ${job.strategy}${job.taskId ? ` · task ${job.taskId}` : ''}${job.verifierTaskId ? ` · verifier ${job.verifierTaskId}` : ''}`}</Text>
      {blocked ? <Text color={t.color.warn} wrap="wrap">{`  blocked by ${job.blockedBy!.join(', ')}`}</Text> : job.dependsOn?.length ? <Text color={t.ds.meta} wrap="wrap">{`  depends on ${job.dependsOn.join(', ')}`}</Text> : null}
      {job.criteria.map((c, i) => <Text color={t.ds.secondary} key={`${job.id}-c${i}`} wrap="wrap">{`  ${i + 1}. ${c}`}</Text>)}
      {artifacts.length > 0 ? (
        <Box flexDirection="column" flexShrink={0}>
          <Text color={t.ds.secondary} wrap="wrap">{`  artifacts (${artifacts.length}): ${artifacts.map(a => (a.path ? `${a.label} (${a.path})` : a.label)).join(' · ')}`}</Text>
          {artifacts[0]?.summary ? <Text color={t.ds.meta} wrap="wrap">{`    ${compactPreview(artifacts[0].summary, 96)}`}</Text> : null}
        </Box>
      ) : null}
      {last ? <Text color={t.ds.meta} wrap="wrap">{`  last verdict (attempt ${last.attempt}): ${last.verdict} · ${last.summary}`}</Text> : null}
    </Box>
  )
}

function MemoryRow({ entry, t }: { entry: SuperagentMemoryEntry; t: Theme }) {
  const kindColor = entry.kind === 'preference' || entry.kind === 'playbook' ? t.color.accent : entry.kind === 'incident' ? t.color.warn : t.ds.secondary
  const meta = [entry.workspaceHint, entry.tags.length ? entry.tags.map(tag => `#${tag}`).join(' ') : '', entry.source].filter(Boolean)
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap"><Span bold color={kindColor}>{`[${entry.kind}] `}</Span><Span bold color={t.color.text}>{entry.key}</Span>{meta.length > 0 ? <Span color={t.ds.meta}>{`  · ${meta.join(' · ')}`}</Span> : null}</Text>
      <Text color={t.ds.secondary} wrap="wrap">{`  ${entry.text}`}</Text>
    </Box>
  )
}

function ScheduleRow({ schedule, t }: { schedule: SuperagentScheduleEntry; t: Theme }) {
  const nextAt = formatRunTime(schedule.nextRunAt)
  const meta = [schedule.cronExpr, schedule.timezone, schedule.workspace, schedule.enabled ? 'enabled' : schedule.autoPaused ? 'paused after repeated failures' : 'paused', nextAt ? `next ${nextAt}` : '', schedule.lastStatus ? `last ${schedule.lastStatus}` : ''].filter(Boolean)
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span color={schedule.enabled ? t.color.ok : t.ds.meta}>{schedule.enabled ? '● ' : '○ '}</Span>
        <Span bold color={schedule.enabled ? t.color.text : t.ds.secondary}>{schedule.name}</Span>
        <Span color={t.ds.meta}>{`  · ${meta.join(' · ')}`}</Span>
      </Text>
      {schedule.reason ? <Text color={t.ds.secondary} wrap="wrap">{`  ${schedule.reason}`}</Text> : null}
      {schedule.lastError ? <Text color={t.color.warn} wrap="wrap">{`  ${schedule.lastError}`}</Text> : null}
    </Box>
  )
}

function DotRow({ activeThread, dot, onChat, selected, t }: { activeThread: boolean; dot: SuperagentDotEntry; onChat: () => void; selected: boolean; t: Theme }) {
  const nextWake = dot.nextWakeAt ? formatRunTime(dot.nextWakeAt) : '', paused = dot.status === 'paused', retired = dot.status === 'retired'
  const meta = [dot.status, dot.cadenceCron, nextWake ? `next ${nextWake}` : '', `${dot.silentTicks} quiet · ${dot.wakeCount} ${dot.wakeCount === 1 ? 'wake' : 'wakes'}`, dot.memoryCount > 0 ? `${dot.memoryCount} mem` : ''].filter(Boolean)
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
      <Text wrap="wrap">
        <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
        <Span color={dot.status === 'active' ? t.color.ok : t.ds.meta}>{dot.status === 'active' ? '● ' : paused ? '○ ' : '· '}</Span>
        <Span bold color={activeThread ? t.color.accent : t.color.text}>{dot.name}</Span>
        {activeThread ? <Span color={t.color.accent}>{' (active thread)'}</Span> : null}
        <Span color={t.ds.meta}>{`  · ${meta.join(' · ')}`}</Span>
      </Text>
      {dot.charter ? <Text color={t.ds.secondary} wrap="wrap">{`    ${compactPreview(dot.charter, 108)}`}</Text> : null}
      {dot.lastSummary ? <Text color={t.ds.meta} wrap="wrap">{`    last${dot.lastOutcome ? ` (${dot.lastOutcome})` : ''}: ${compactPreview(dot.lastSummary, 96)}`}</Text> : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
        <ActionBtn bold color={t.color.accent} label="[Chat]" onPress={onChat} />
        {!retired ? <ActionBtn color={t.ds.secondary} label={paused ? '[Resume]' : '[Pause]'} onPress={() => void controlSuperagentDot(dot.id, paused ? 'resume' : 'pause')} /> : null}
        {!retired ? <ActionBtn color={t.color.ok} label="[Wake]" onPress={() => void controlSuperagentDot(dot.id, 'wake_now')} /> : null}
      </Box>
    </Box>
  )
}

function WatchRow({ watch, t }: { watch: SuperagentWatchEntry; t: Theme }) {
  const dotColor = watch.lastError ? t.color.warn : watch.enabled ? t.color.ok : t.ds.meta
  const target = watch.view ? `${watch.target} (${watch.view})` : watch.target
  const meta = `${watch.changeCount} ${watch.changeCount === 1 ? 'change' : 'changes'} · ${watch.enabled ? `every ${Math.round(watch.intervalSeconds / 60)}m` : 'paused'}`
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="wrap">
        <Span color={dotColor}>{watch.lastError ? '◆ ' : watch.enabled ? '● ' : '○ '}</Span>
        <Span bold color={watch.enabled ? t.color.text : t.ds.secondary}>{`${watch.kind} · ${target}`}</Span>
        <Span color={t.ds.meta}>{`  · ${meta}`}</Span>
      </Text>
      {watch.lastError ? <Text color={t.color.warn} wrap="wrap">{`  error: ${compactPreview(watch.lastError, 96)}`}</Text>
        : watch.lastPreview ? <Text color={t.ds.secondary} wrap="wrap">{`  ${compactPreview(watch.lastPreview, 96)}`}</Text> : null}
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={2}>
        <ActionBtn color={t.color.accent} label="[Check]" onPress={() => void controlSuperagentWatch(watch.id, 'check_now')} />
        <ActionBtn color={t.ds.secondary} label={watch.enabled ? '[Pause]' : '[Resume]'} onPress={() => void controlSuperagentWatch(watch.id, 'toggle', !watch.enabled)} />
      </Box>
    </Box>
  )
}

function InboxRow({ item, onOpen, selected, t }: { item: SuperagentInboxEntry; onOpen: () => void; selected: boolean; t: Theme }) {
  const when = item.createdAt > 0 ? formatRunTime(item.createdAt) : ''
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
      <Box flexDirection="column" flexShrink={0} onMouseDown={onOpen}>
        <Text wrap="wrap">
          <Span bold={selected} color={t.color.accent}>{selected ? '> ' : '  '}</Span>
          <Span color={item.read ? t.ds.meta : t.color.accent}>{item.read ? '○ ' : '● '}</Span>
          <Span bold color={inboxKindColor(item.kind, t)}>{`[${item.kind}] `}</Span>
          <Span bold={selected || !item.read} color={selected ? t.color.accent : item.read ? t.ds.secondary : t.ds.strong}>{item.title}</Span>
          <Span color={t.ds.meta}>{`  · ${item.dotName}${when ? ` · ${when}` : ''}`}</Span>
        </Text>
        {item.body ? <Text color={item.read ? t.ds.meta : t.ds.secondary} wrap="wrap">{`    ${compactPreview(item.body, 140)}`}</Text> : null}
      </Box>
      <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
        <ActionBtn bold={selected} color={t.color.accent} label="[Open]" onPress={onOpen} />
        {!item.read ? <ActionBtn color={t.ds.secondary} label="[Mark read]" onPress={() => void markSuperagentInboxRead(item.id)} /> : null}
      </Box>
    </Box>
  )
}

function InboxDetailView({ item, onBack, t }: { item: SuperagentInboxEntry; onBack: () => void; t: Theme }) {
  const when = item.createdAt > 0 ? formatRunTime(item.createdAt) : ''
  return (
    <Box flexDirection="column" flexShrink={0} gap={1}>
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <ActionBtn bold color={t.color.accent} label="← Back to Inbox" onPress={onBack} />
        {!item.read ? <ActionBtn color={t.color.accent} label="[Mark read]" onPress={() => void markSuperagentInboxRead(item.id)} /> : null}
      </Box>
      <Text wrap="wrap"><Span bold color={inboxKindColor(item.kind, t)}>{`[${item.kind}] `}</Span><Span bold color={t.ds.strong}>{item.title}</Span></Text>
      <Text color={t.ds.meta} wrap="wrap">{`${item.dotName}${when ? ` · ${when}` : ''}`}</Text>
      {item.body ? <Box flexDirection="column" flexShrink={0} paddingTop={1}><StreamingMarkdown t={t} text={item.body.trimStart()} /></Box> : <Text color={t.ds.meta}>{'(No body content)'}</Text>}
    </Box>
  )
}

function fitRosterRowText(session: SuperagentRosterSession, maxCols: number): { readonly title: string; readonly meta: string } {
  const available = Math.max(12, maxCols - 4), parts = session.model.trim().split('/').filter(Boolean)
  const shortModel = parts.length > 1 ? (parts.at(-1) ?? session.model.trim()) : session.model.trim()
  const agents = session.activeSubagents > 0 ? `${session.activeSubagents} ${session.activeSubagents === 1 ? 'agent' : 'agents'}` : ''
  const rel = session.relation ?? ''
  const core = session.status === 'working' ? (session.activity || 'working')
    : session.status === 'waiting' ? 'needs approval' : session.status === 'blocked' ? 'blocked' : session.status === 'failed' ? 'failed' : 'done'
  const candidates = session.status === 'working'
    ? [[session.shortId, rel, core, shortModel, agents], [session.shortId, rel, core, shortModel], [session.shortId, rel, core], [session.shortId, core], [core]]
    : [[session.shortId, rel, core], [session.shortId, core], [core]]
  const cleanTitle = session.title.replace(/\s+/g, ' ').trim() || session.shortId
  const minTitleCols = Math.min(stringWidth(cleanTitle), Math.min(22, Math.floor(available * 0.45)))
  let chosenMeta = ''
  for (const raw of candidates) {
    const filtered = raw.filter(Boolean), suffix = filtered.length > 0 ? ` · ${filtered.join(' · ')}` : ''
    if (stringWidth(cleanTitle) + stringWidth(suffix) <= available) return { title: cleanTitle, meta: suffix }
    if (!chosenMeta && minTitleCols + stringWidth(suffix) <= available) chosenMeta = suffix
  }
  if (!chosenMeta && minTitleCols + stringWidth(` · ${core}`) <= available) chosenMeta = ` · ${core}`
  return { title: truncateEnd(cleanTitle, Math.max(6, available - stringWidth(chosenMeta))), meta: chosenMeta }
}

export function SuperagentSessionRoster({ innerWidth, onSelectFleet, roster, shimmerTick, t }: {
  innerWidth: number; onSelectFleet: () => void; roster: ReturnType<typeof selectSuperagentSessionRoster>; shimmerTick: number; t: Theme
}) {
  if (roster.sessions.length === 0) return null
  const summaryParts = [...(roster.workingCount > 0 ? [`${roster.workingCount} working`] : []), ...(roster.waitingCount > 0 ? [`${roster.waitingCount} waiting`] : [])]
  const summaryText = summaryParts.length > 0 ? summaryParts.join(' · ') : `${roster.sessions.length} recent`
  const rightHint = '6 · Fleet', showRightHint = stringWidth(`Sessions  ${summaryText}`) + 2 + stringWidth(rightHint) <= innerWidth
  const visible = roster.sessions.slice(0, ROSTER_VISIBLE_LIMIT), hiddenCount = Math.max(0, roster.sessions.length - visible.length)
  return (
    <Box borderColor={t.ds.divider} borderSides={['top']} flexDirection="column" flexShrink={0} paddingTop={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexShrink={1} minWidth={0}>
          <Text wrap="truncate-end">
            <Span bold color={t.ds.strong}>{'Sessions'}</Span>
            <Span color={roster.waitingCount > 0 ? t.color.warn : roster.workingCount > 0 ? t.color.accent : t.ds.secondary}>{`  ${summaryText}`}</Span>
          </Text>
        </Box>
        {showRightHint ? <Box flexShrink={0} onMouseDown={onSelectFleet} paddingLeft={2}><Text color={t.ds.meta}>{rightHint}</Text></Box> : null}
      </Box>
      {visible.map(session => {
        const { title, meta } = fitRosterRowText(session, innerWidth), warn = session.status === 'waiting' || session.status === 'blocked'
        const dotColor = warn ? t.color.warn : session.status === 'failed' ? t.color.error : t.color.ok
        const dotGlyph = warn ? '◆ ' : session.status === 'failed' ? '✗ ' : '● '
        return (
          <Box flexShrink={0} key={session.key} onMouseDown={onSelectFleet}>
            <Text wrap="truncate-end">
              {session.status === 'working'
                ? <><Span color={t.ds.caption}>{'  '}</Span><BrailleSpinner active t={t} tick={shimmerTick} /><ShimmerText active bold t={t} text={title} tick={shimmerTick} /></>
                : <><Span color={dotColor}>{`  ${dotGlyph}`}</Span><Span bold color={t.ds.strong}>{title}</Span></>}
              {meta ? <Span color={warn ? t.color.warn : t.color.muted}>{meta}</Span> : null}
            </Text>
          </Box>
        )
      })}
      {hiddenCount > 0 ? <Box flexShrink={0} onMouseDown={onSelectFleet}><Text color={t.ds.meta} wrap="truncate-end">{`  +${hiddenCount} more · press 6 for Fleet`}</Text></Box> : null}
    </Box>
  )
}

function FleetWorkspaceRow({ taskRelations, tasks, t, workspace }: {
  taskRelations?: Readonly<Record<string, SuperagentTaskRelation>>; tasks: readonly TaskSummary[]; t: Theme; workspace: WorkspaceView
}) {
  const activeCount = tasks.filter(isActiveTask).length
  const visibleTasks = tasks.filter(task => isActiveTask(task) || Boolean(taskRelations?.[`${workspace.id}:${task.id}`]))
  const isWarn = workspace.health === 'stale' || workspace.health === 'needs_operator' || workspace.health === 'connecting'
  const meta = [workspace.health, workspace.readOnly ? 'read-only' : '', workspace.models.length > 0 ? `${workspace.models.length} models` : '', `${activeCount} active / ${tasks.length} tasks`].filter(Boolean)
  return (
    <Box flexDirection="column" flexShrink={0} paddingLeft={2}>
      <Text wrap="truncate-end">
        <Span color={workspace.health === 'online' ? t.color.ok : isWarn ? t.color.warn : t.ds.meta}>{`${workspace.health === 'online' ? '●' : isWarn ? '◐' : '○'} `}</Span>
        <Span bold color={t.color.text}>{workspace.label || workspace.id}</Span>
        {workspace.label && workspace.label !== workspace.id ? <Span color={t.ds.meta}>{` (${workspace.id})`}</Span> : null}
        <Span color={t.ds.secondary}>{`  · ${meta.join(' · ')}`}</Span>
      </Text>
      {visibleTasks.slice(0, 5).map(task => {
        const rel = taskRelations?.[`${workspace.id}:${task.id}`]
        return <Text color={t.ds.secondary} key={`${workspace.id}:${task.id}`} wrap="truncate-end">{`  ↳ ${task.status}${rel ? ` [${rel.kind}]` : ''} · ${compactPreview(task.title || task.id, 44)}${task.model ? ` · ${task.model}` : ''}${task.pendingCount > 0 ? ` · ${task.pendingCount} waiting` : ''}`}</Text>
      })}
    </Box>
  )
}

export function SuperagentOverlay({ t }: { t: Theme }) {
  const view = useStore($superagent), terminal = useTerminalDimensions()
  const pane: SuperagentPane = view.pane ?? 'chat', activePicker = view.picker ?? null
  const [draft, setDraft] = useState(''), draftRef = useRef(''), [composing, setComposing] = useState(pane === 'chat')
  const [slashIdx, setSlashIdx] = useState(0), [agentIdx, setAgentIdx] = useState(0), [inboxIdx, setInboxIdx] = useState(0)
  const [openInboxId, setOpenInboxId] = useState<string | null>(null), [elapsedSeconds, setElapsedSeconds] = useState(0)
  const scrollRef = useRef<ScrollBoxRenderable | null>(null)
  const scrollAcceleration = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])

  const slashSuggestions = useMemo(() => (composing && !activePicker ? filterSuperagentSlashCommands(draft) : []), [activePicker, composing, draft])
  useEffect(() => { setSlashIdx(i => clampIndex(i, slashSuggestions.length)) }, [slashSuggestions.length])
  useEffect(() => { if (pane !== 'chat') setComposing(false) }, [pane])

  const updateDraft = (update: string | ((prev: string) => string)) => {
    const next = typeof update === 'function' ? update(draftRef.current) : update
    draftRef.current = next; setDraft(next); setSlashIdx(0)
  }

  useEffect(() => {
    void openSuperagent().then(() => {
      void PANE_LOADERS[pane]?.()
      if (startupQuerySent || !STARTUP_SUPERAGENT_QUERY) return
      startupQuerySent = true; void sendToSuperagent(STARTUP_SUPERAGENT_QUERY)
    })
  }, [])

  const sup = view.hub.supervisor, isWorking = sup.working || sup.busy
  const roster = useMemo(() => selectSuperagentSessionRoster(view), [view])
  const shimmerTick = useShimmerTick(isWorking || roster.workingCount > 0)

  useEffect(() => {
    if (!isWorking) { setElapsedSeconds(0); return }
    const startedAt = Date.now()
    setElapsedSeconds(0)
    const timer = setInterval(() => setElapsedSeconds(Math.max(1, Math.floor((Date.now() - startedAt) / 1000))), 1000)
    timer.unref?.()
    return () => clearInterval(timer)
  }, [isWorking])

  const live = view.phase === 'open' && view.hub.connection.state === 'live' && sup.phase === 'ready'
  const cards = pendingCards(view), settledCards = sup.confirmations.filter(c => !(c.state === 'pending' && c.auto !== true)).slice(-2)
  const wsIds = view.hub.workspaceOrder.length > 0 ? view.hub.workspaceOrder.filter(id => id in view.hub.workspaces) : Object.keys(view.hub.workspaces)
  const workspaces = wsIds.map(id => view.hub.workspaces[id]).filter((ws): ws is WorkspaceView => ws !== undefined)
  const allTasks = Object.values(view.hub.tasks), activeTaskCount = allTasks.filter(isActiveTask).length
  const dotsList = view.dots?.list ?? [], activeDotsCount = dotsList.filter(d => d.status !== 'retired').length
  const inboxList = view.inbox?.list ?? [], inboxUnreadCount = view.inbox?.unreadCount ?? view.inboxUnread ?? 0
  const openInboxItem = openInboxId ? (inboxList.find(i => i.id === openInboxId) ?? null) : null

  useEffect(() => { setAgentIdx(i => clampIndex(i, dotsList.length + 1)) }, [dotsList.length])
  useEffect(() => { setInboxIdx(i => clampIndex(i, inboxList.length)) }, [inboxList.length])

  const openInboxEntry = (item: SuperagentInboxEntry) => { setOpenInboxId(item.id); scrollRef.current?.scrollTo(0); if (!item.read) void markSuperagentInboxRead(item.id) }
  const switchPane = (next: SuperagentPane) => { setSuperagentPicker(null); setSuperagentPane(next); setOpenInboxId(null); setComposing(false); void PANE_LOADERS[next]?.() }
  const close = () => { setSuperagentPicker(null); releaseStartupSuperagent(); patchOverlayState({ superagent: false }); focusComposer() }
  const closePicker = () => { setSuperagentPicker(null); setComposing(true) }

  const submit = () => {
    const text = draftRef.current.trim()
    if (!text) return
    if (text.startsWith('/')) {
      const single = !/\s/.test(text), chosen = single ? slashSuggestions[slashIdx] : undefined
      const exact = single && slashSuggestions.some(cmd => `/${cmd.name}` === text.toLowerCase())
      updateDraft(''); void runSuperagentSlashCommand(!exact && chosen ? `/${chosen.name}` : text); return
    }
    if (!live || sup.busy) return
    setSuperagentNotice(undefined); updateDraft(''); void sendToSuperagent(text)
  }

  useKeyboard(event => {
    if (event.eventType === 'release' || activePicker !== null) return
    const key = event.name, seq = event.sequence ?? ''
    consumeKey(event)

    if (key === 'escape') {
      if (composing && draftRef.current.startsWith('/')) { updateDraft(''); return }
      if (sup.working) { void cancelSuperagentTurn(); return }
      if (!composing) {
        if (pane === 'inbox' && openInboxItem !== null) { setOpenInboxId(null); scrollRef.current?.scrollTo(0); return }
        if (pane !== 'chat') setSuperagentPane('chat')
        setComposing(true); return
      }
      close(); return
    }
    if (key === 'tab') {
      if (composing && slashSuggestions.length > 0) { const c = slashSuggestions[slashIdx]; if (c) updateDraft(`/${c.name}`); return }
      if (pane !== 'chat') { switchPane(cycleList(PANE_ORDER, pane, 1) ?? 'chat'); return }
      setComposing(v => !v); return
    }
    if (isPageUpKey(event)) { scrollRef.current?.scrollBy(-8); return }
    if (isPageDownKey(event)) { scrollRef.current?.scrollBy(8); return }

    if (composing) {
      if (slashSuggestions.length > 0 && (key === 'up' || key === 'down')) { setSlashIdx(i => stepIndex(i, key === 'up' ? -1 : 1, slashSuggestions.length, true)); return }
      if (isAcceptKey(event)) { submit(); return }
      const edited = applyTextEditKey(draftRef.current, event)
      if (edited !== null) updateDraft(edited)
      return
    }

    if (PANE_KEYS[seq]) { switchPane(PANE_KEYS[seq]!); return }
    if (seq === 'm') { if (pane === 'inbox') void markSuperagentInboxRead(); else switchPane('memory'); return }
    if (seq === 'o') { switchPane(pane === 'jobs' ? 'chat' : 'jobs'); return }
    if (seq === 'r') { const loader = PANE_LOADERS[pane]; if (loader) void loader(); else void retrySuperagent(); return }
    if ((seq === 'y' || seq === 'n') && cards[0]) { void respondToSuperagentCard(cards[0].id, seq === 'y' ? 'confirm' : 'cancel'); return }
    if (seq === 'x' && sup.working) { void cancelSuperagentTurn(); return }
    if (pane === 'agents' && isAcceptKey(event)) { void selectSuperagentDot(agentIdx === 0 ? null : (dotsList[agentIdx - 1]?.id ?? null)); setComposing(true); return }
    if (pane === 'inbox' && openInboxItem !== null && (key === 'backspace' || key === 'left')) { setOpenInboxId(null); scrollRef.current?.scrollTo(0); return }
    if (pane === 'inbox' && openInboxItem === null && isAcceptKey(event)) { const target = inboxList[inboxIdx]; if (target) openInboxEntry(target); return }
    if (seq === 'i' || (pane === 'chat' && isAcceptKey(event))) { setOpenInboxId(null); setSuperagentPane('chat'); setComposing(true); return }
    const up = key === 'up' || seq === 'k', down = key === 'down' || seq === 'j'
    if (pane === 'agents' && (up || down)) { setAgentIdx(i => stepIndex(i, up ? -1 : 1, dotsList.length + 1)); return }
    if (pane === 'inbox' && openInboxItem === null && inboxList.length > 0 && (up || down)) { setInboxIdx(i => stepIndex(i, up ? -1 : 1, inboxList.length)); return }
    if (up) scrollRef.current?.scrollBy(-2)
    else if (down) scrollRef.current?.scrollBy(2)
    else if (key === 'home') scrollRef.current?.scrollTo(0)
    else if (key === 'end') scrollRef.current?.scrollTo(Number.MAX_SAFE_INTEGER)
  })

  usePaste(event => {
    event.preventDefault(); event.stopPropagation()
    if (!composing || activePicker !== null) return
    const text = decodePasteText(event.bytes, false).replace(/\r\n?/g, '\n')
    if (text) updateDraft(prev => prev + text)
  })

  const hints: KeyboardHint[] = composing
    ? slashSuggestions.length > 0
      ? [{ key: '↑/↓', label: 'select' }, { key: 'Tab', label: 'complete' }, { key: 'Enter', label: 'run' }, { key: 'Esc', label: 'clear' }]
      : [{ key: 'Enter', label: 'send' }, { key: '/', label: 'commands' }, { key: 'Tab', label: cards.length > 0 ? 'cards / tabs' : 'tabs' }, { key: 'Esc', label: sup.working ? 'stop' : 'close' }]
    : [
        { key: '1-6', label: 'tabs' },
        ...(pane === 'agents' ? [{ key: 'Enter', label: 'chat' }] : []),
        ...(pane === 'inbox' && openInboxItem === null && inboxList.length > 0 ? [{ key: 'Enter', label: 'open' }] : []),
        ...(pane === 'inbox' && openInboxItem !== null ? [{ key: 'Esc', label: 'list' }] : []),
        ...(pane === 'inbox' && inboxUnreadCount > 0 ? [{ key: 'm', label: 'mark all read' }] : []),
        ...(cards.length > 0 ? [{ key: 'y/n', label: 'confirm/reject' }] : []),
        { key: '↑/↓', label: pane === 'agents' || (pane === 'inbox' && openInboxItem === null && inboxList.length > 0) ? 'select' : 'scroll' },
        { key: 'r', label: pane === 'chat' ? 'reconnect' : 'refresh' }, { key: 'i', label: 'write' },
        ...(pane === 'inbox' && openInboxItem !== null ? [] : [{ key: 'Esc', label: sup.working ? 'stop' : 'back' }])
      ]

  const localMachineId = useMemo(() => detectLocalMachineId(view.hub.machines.list, view.hub.workspaces), [view.hub.machines.list, view.hub.workspaces])
  const modelFailed = hasSupervisorModelFailure(view), isLocalMode = view.mode === 'local', cfg = view.hub.supervisorConfig.config
  const localHostLabel = cleanLocalHostname(view.localHostname) || cleanLocalHostname(hostname()) || 'this-machine'
  const statusText = superagentStatusLine(view), effortLabel = cfg?.effort ?? ''
  const modelDisplay = cfg ? (isLocalMode ? formatSuperagentModelLabel(cfg.profile, cfg.model) : cfg.model) : ''
  const remoteMachineLabel = !isLocalMode && cfg ? (cfg.machineLabel || cfg.machineId) : ''
  const remotePart = remoteMachineLabel ? `@${remoteMachineLabel}${remoteLocalitySuffix(view, cfg!.machineId, localMachineId)}` : ''

  const innerWidth = Math.max(20, terminal.width - 4)
  const activeDotName = view.activeDot?.name || (view.activeDotId ? (dotsList.find(d => d.id === view.activeDotId)?.name || view.activeDotId) : '')
  const showDotBackHint = Boolean(activeDotName) && innerWidth >= 68
  const leftHeaderSuffix = activeDotName ? ` › ${activeDotName}${showDotBackHint ? ' (/agent main)' : ''}` : isLocalMode ? ` · ${localHostLabel}` : ' · Hub'
  const statusPrefixWidth = stringWidth(isWorking ? '● working' : `${live ? '●' : '○'} ${statusText}`)
  const rightHeaderBudget = Math.max(statusPrefixWidth, innerWidth - stringWidth(`Superagent${leftHeaderSuffix}`) - 2)
  const apPart = autopilotBadge(view.hub.autopilot), safetyPart = view.control?.data?.killed ? 'KILLED' : view.control?.data?.paused ? 'PAUSED' : ''
  const modelPrimary = (cfg ? (effortLabel ? `${modelDisplay} · ${effortLabel}` : modelDisplay) : '') || (!cfg && view.hub.supervisorConfig.status === 'unconfigured' ? 'no model · type /model' : '')
  const rightHeaderMetaParts = [[modelPrimary, remotePart, apPart, safetyPart], [modelPrimary, remotePart, safetyPart], [modelDisplay || modelPrimary, remotePart, safetyPart], [modelDisplay, safetyPart], [safetyPart], []]
    .map(l => l.filter(Boolean)).find(parts => statusPrefixWidth + (parts.length > 0 ? stringWidth(`  · ${parts.join(' · ')}`) : 0) <= rightHeaderBudget) ?? []

  const footerRightText = isLocalMode
    ? `local${modelDisplay ? ` · ${modelDisplay}` : ''}${effortLabel ? ` · ${effortLabel}` : ''}`
    : `hub${remoteMachineLabel ? ` · @${remoteMachineLabel}` : ''}${view.phase === 'open' ? ' · /local' : ''}`
  const showFooterRight = Boolean(footerRightText) && measureHintsWidth(hints) + 2 + stringWidth(footerRightText) <= innerWidth
  const visibleHints = showFooterRight ? hints : fitSuperagentHints(hints, innerWidth)
  const showModelHint = (needsModelChoiceHint(view) || modelFailed) && activePicker === null
  const placeholder = !live ? (isLocalMode ? 'Starting local Superagent… (or / for commands)' : 'Waiting for the Hub… (or / for commands)') : sup.busy ? 'Sending…' : 'Ask anything, or / for commands'

  const fullTabs: readonly { id: SuperagentPane; keyNum: string; label: string; shortLabel: string; badge?: string; urgent?: boolean }[] = [
    { id: 'chat', keyNum: '1', label: 'Chat', shortLabel: 'Chat', ...(cards.length > 0 ? { badge: `${cards.length}` } : {}) },
    { id: 'agents', keyNum: '2', label: 'Satraps', shortLabel: 'Satraps', ...(activeDotsCount > 0 ? { badge: `${activeDotsCount}` } : {}) },
    { id: 'jobs', keyNum: '3', label: 'Jobs', shortLabel: 'Jobs', ...(view.jobs?.list.length ? { badge: `${view.jobs.list.length}` } : {}) },
    { id: 'memory', keyNum: '4', label: 'Memory & Watches', shortLabel: 'Memory' },
    { id: 'inbox', keyNum: '5', label: 'Inbox', shortLabel: 'Inbox', ...(inboxUnreadCount > 0 ? { badge: `${inboxUnreadCount}`, urgent: true } : {}) },
    { id: 'fleet', keyNum: '6', label: 'Fleet', shortLabel: 'Fleet', ...(workspaces.length > 0 ? { badge: `${workspaces.length}` } : {}) }
  ]
  const [tabUseShort, tabShowAllBadges, tabGap] = TAB_FIT_PLANS.find(([useShort, showAll, gap]) =>
    fullTabs.reduce((sum, tab, i) => sum + (i > 0 ? gap : 0) + stringWidth(`${tab.keyNum} ${useShort ? tab.shortLabel : tab.label}${tab.badge && (showAll || tab.urgent) ? ` (${tab.badge})` : ''}`), 0) <= innerWidth
  ) ?? TAB_FIT_PLANS[TAB_FIT_PLANS.length - 1]!
  const tabs = fullTabs.map(tab => ({ id: tab.id, keyNum: tab.keyNum, label: tabUseShort ? tab.shortLabel : tab.label, ...(tab.badge && (tabShowAllBadges || tab.urgent) ? { badge: tab.badge } : {}), ...(tab.urgent ? { urgent: true } : {}) }))

  const visibleSlashStart = Math.max(0, Math.min(slashIdx - Math.floor(SLASH_MENU_LIMIT / 2), Math.max(0, slashSuggestions.length - SLASH_MENU_LIMIT)))
  const visibleSlash = slashSuggestions.slice(visibleSlashStart, visibleSlashStart + SLASH_MENU_LIMIT)
  const compactSteps = isWorking ? compactSuperagentLiveSteps(liveSteps(sup.steps, sup.messages)) : { items: [] }
  const elapsedLabel = elapsedSeconds > 0 ? formatElapsedSeconds(elapsedSeconds) : ''

  return (
    <Box flexDirection="column" flexGrow={1} height="100%" minHeight={0} paddingX={2} paddingY={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexShrink={0} {...(activeDotName ? { onMouseDown: () => void selectSuperagentDot(null) } : {})}>
          <Text wrap="truncate-end">
            <Span bold color={t.ds.strong}>{'Superagent'}</Span>
            {activeDotName ? <><Span bold color={t.color.accent}>{` › ${activeDotName}`}</Span>{showDotBackHint ? <Span color={t.ds.meta}>{' (/agent main)'}</Span> : null}</> : <Span color={t.ds.secondary}>{leftHeaderSuffix}</Span>}
          </Text>
        </Box>
        <Box flexShrink={1} justifyContent="flex-end" minWidth={0} paddingLeft={2}>
          <Text wrap="truncate-end">
            {isWorking ? <><BrailleSpinner active t={t} tick={shimmerTick} /><ShimmerText active t={t} text="working" tick={shimmerTick} /></>
              : live ? <><Span color={t.color.ok}>{'● '}</Span><Span color={t.ds.secondary}>{statusText}</Span></>
              : <Span color={view.phase === 'failed' ? t.color.warn : t.ds.meta}>{`○ ${statusText}`}</Span>}
            {rightHeaderMetaParts.length > 0 ? <Span color={t.ds.meta}>{`  · ${rightHeaderMetaParts.join(' · ')}`}</Span> : null}
          </Text>
        </Box>
      </Box>

      <Box borderColor={t.ds.divider} borderSides={['bottom']} flexDirection="row" flexShrink={0} gap={tabGap} marginTop={1} paddingBottom={1} width="100%">
        {tabs.map(tab => {
          const active = pane === tab.id
          return (
            <Box flexShrink={0} key={tab.id} onMouseDown={() => switchPane(tab.id)}>
              <Text wrap="truncate-end">
                {active ? <Span bold color={t.color.accent}>{'● '}</Span> : <Span color={t.ds.meta}>{`${tab.keyNum} `}</Span>}
                <Span bold={active} color={active ? t.ds.strong : t.ds.secondary}>{tab.label}</Span>
                {tab.badge ? <Span bold={tab.urgent === true} color={tab.urgent || active ? t.color.accent : t.ds.meta}>{` (${tab.badge})`}</Span> : null}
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
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef}>
          <Text bold color={t.ds.strong}>{'Satraps (Persistent Agents)'}</Text>
          <Box flexDirection="column" flexShrink={0} paddingLeft={1}>
            <Text wrap="wrap">
              <Span bold={agentIdx === 0} color={t.color.accent}>{agentIdx === 0 ? '> ' : '  '}</Span><Span color={t.color.ok}>{'● '}</Span>
              <Span bold color={!view.activeDotId ? t.color.accent : t.color.text}>{'Superagent'}</Span>
              {!view.activeDotId ? <Span color={t.color.accent}>{' (active thread)'}</Span> : null}<Span color={t.ds.meta}>{'  · primary supervisor'}</Span>
            </Text>
            <Box flexDirection="row" flexShrink={0} gap={2} paddingLeft={4}>
              <ActionBtn bold color={t.color.accent} label="[Chat]" onPress={() => { void selectSuperagentDot(null); setComposing(true) }} />
            </Box>
          </Box>
          <ListSection emptyText="No Satraps commissioned yet. Ask Xerxes to spawn a dedicated watcher or specialist Satrap." loadingText="Loading persistent agents…" requireReady={false} section={view.dots} t={t} unsupportedText="Persistent Satraps are not supported by this Hub version." render={list => list.map((dot, idx) => (
            <DotRow activeThread={view.activeDotId === dot.id} dot={dot} key={dot.id} onChat={() => { void selectSuperagentDot(dot.id); setComposing(true) }} selected={agentIdx === idx + 1} t={t} />
          ))} />
        </PaneScroll>
      ) : pane === 'jobs' ? (
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef}>
          <ListSection emptyText="No jobs yet. Ask Xerxes to take on something and it will track it here until it is verified done or needs you." indent="" loadingText="Loading jobs…" section={view.jobs} showItemsOnError t={t} render={list => list.map(job => <JobRow job={job} key={job.id} t={t} />)} />
        </PaneScroll>
      ) : pane === 'memory' ? (
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef}>
          <Text bold color={t.ds.strong}>{'Operator Memory'}</Text>
          <ListSection emptyText="No operator memory entries yet. Preferences, playbooks, and facts Xerxes remembers across workspaces appear here." loadingText="Loading operator memory…" section={view.memory} t={t} unsupportedText="Operator memory is not supported by this Hub version." render={list => list.map(entry => <MemoryRow entry={entry} key={`${entry.kind}:${entry.key}`} t={t} />)} />
          <Box flexDirection="column" flexShrink={0} marginTop={1}><Text bold color={t.ds.strong}>{'Recurring Schedules'}</Text></Box>
          <ListSection emptyText="No recurring schedules configured yet." loadingText="Loading recurring schedules…" section={view.schedules} t={t} unsupportedText="Recurring schedules are not supported by this Hub version." render={list => list.map(schedule => <ScheduleRow key={schedule.id} schedule={schedule} t={t} />)} />
          <Box flexDirection="column" flexShrink={0} marginTop={1}><Text bold color={t.ds.strong}>{'World Watchers'}</Text></Box>
          <ListSection emptyText="No world watchers configured yet. Ask Superagent to watch a GitHub repo or web page at $0 idle cost." loadingText="Loading world watchers…" section={view.watches} t={t} unsupportedText="World watchers are not supported by this Hub version." render={list => list.map(watch => <WatchRow key={watch.id} t={t} watch={watch} />)} />
        </PaneScroll>
      ) : pane === 'inbox' ? (
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef}>
          {openInboxItem ? <InboxDetailView item={openInboxItem} onBack={() => { setOpenInboxId(null); scrollRef.current?.scrollTo(0) }} t={t} /> : (
            <>
              <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
                <Text wrap="truncate-end"><Span bold color={t.ds.strong}>{'Proactive Inbox'}</Span><Span color={inboxUnreadCount > 0 ? t.color.accent : t.ds.meta}>{`  · ${inboxUnreadCount} unread`}</Span></Text>
                {inboxUnreadCount > 0 ? <ActionBtn color={t.color.accent} label="[Mark all read]" onPress={() => void markSuperagentInboxRead()} /> : null}
              </Box>
              <ListSection emptyText="Inbox is clear. Briefings, alerts, decisions, and completed Satrap results appear here." loadingText="Loading inbox…" section={view.inbox} t={t} unsupportedText="Proactive inbox is not supported by this Hub version." render={list => list.map((item, idx) => (
                <InboxRow item={item} key={item.id} onOpen={() => { setInboxIdx(idx); openInboxEntry(item) }} selected={idx === inboxIdx} t={t} />
              ))} />
            </>
          )}
        </PaneScroll>
      ) : pane === 'fleet' ? (
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef}>
          <Text bold color={t.ds.strong} wrap="truncate-end">{`${workspaces.length} ${workspaces.length === 1 ? 'workspace' : 'workspaces'} · ${activeTaskCount} active / ${allTasks.length} ${allTasks.length === 1 ? 'task' : 'tasks'}`}</Text>
          {workspaces.length === 0
            ? <Text color={t.ds.meta} wrap="wrap">{'  No workspaces connected yet. Connect a local or remote daemon to see fleet health and active sessions here.'}</Text>
            : workspaces.map(ws => <FleetWorkspaceRow key={ws.id} t={t} {...(view.taskRelations ? { taskRelations: view.taskRelations } : {})} tasks={allTasks.filter(task => task.workspaceId === ws.id)} workspace={ws} />)}
        </PaneScroll>
      ) : (
        <PaneScroll scrollAcceleration={scrollAcceleration} scrollRef={scrollRef} sticky>
          {sup.messages.length === 0 && live ? (
            <Text color={t.ds.meta} wrap="wrap">{isLocalMode ? 'No messages yet. Superagent runs locally on this machine with access to your workspaces, tasks, memory, and schedules.' : 'No messages yet. Superagent watches every workspace on your Hub and can start, steer and stop tasks for you.'}</Text>
          ) : null}
          {sup.messages.map((message, idx) => <MessageRow key={message.id} message={message} {...(idx > 0 && sup.messages[idx - 1] ? { prevRole: sup.messages[idx - 1]!.role } : {})} t={t} />)}
          {settledCards.map(card => <CardRow card={card} first={false} key={card.id} t={t} />)}
          {cards.map((card, idx) => <CardRow card={card} first={idx === 0} key={card.id} t={t} />)}
          {isWorking ? (
            <Box flexDirection="column" flexShrink={0} marginBottom={1} marginTop={1}>
              {compactSteps.items.map((item, idx) => {
                const prev = idx > 0 ? compactSteps.items[idx - 1] : undefined
                if (item.kind === 'say') return <Box flexShrink={0} key={item.id} marginTop={prev?.kind === 'tool_group' || prev?.kind === 'tool_single' ? 1 : 0}><Text color={t.ds.secondary} wrap="wrap">{item.text}</Text></Box>
                if (item.kind === 'tool_single') {
                  const failed = item.state === 'error'
                  return <Text color={failed ? t.color.warn : t.ds.secondary} key={item.id} wrap="wrap"><Span color={failed ? t.color.warn : t.color.ok}>{'● '}</Span>{failed && !/\(failed\)$/i.test(item.text) ? `${item.text} (failed)` : item.text}</Text>
                }
                const hasFailures = item.failedCount > 0
                return <Text color={t.ds.secondary} key={item.id} wrap="wrap"><Span color={hasFailures ? t.color.warn : t.color.ok}>{'● '}</Span><Span color={t.ds.secondary}>{item.summary}</Span>{hasFailures ? <Span color={t.color.warn}>{` · ${item.failedCount} failed`}</Span> : null}</Text>
              })}
              <Text wrap="truncate-end"><BrailleSpinner active t={t} tick={shimmerTick} /><ShimmerText active t={t} text={compactSteps.activeText || 'Thinking…'} tick={shimmerTick} />{elapsedLabel ? <Span color={t.ds.meta}>{`  ${elapsedLabel}`}</Span> : null}</Text>
            </Box>
          ) : null}
        </PaneScroll>
      )}

      {sup.error && view.phase !== 'failed' ? <Text color={t.color.warn} wrap="wrap">{sup.error}</Text> : null}
      {showModelHint && view.phase !== 'failed' ? <Text color={t.color.accent} wrap="wrap">{"Type /model to pick Xerxes's model right here."}</Text> : null}
      {view.notice ? <Text color={t.ds.secondary} wrap="wrap">{`· ${view.notice}`}</Text> : null}
      {pane === 'chat' && activePicker === null && view.phase !== 'failed' ? <SuperagentSessionRoster innerWidth={innerWidth} onSelectFleet={() => switchPane('fleet')} roster={roster} shimmerTick={shimmerTick} t={t} /> : null}

      {activePicker === 'model' && isLocalMode ? (
        <ModelPicker
          initialFilter={view.pickerFilter ?? ''} onCancel={closePicker} onSelect={() => {}} t={t}
          target={{
            title: 'Xerxes Model (Local)', scopeLabel: 'superagent', hideAcp: true,
            ...(cfg?.profile ? { activeProfile: cfg.profile } : {}), ...(cfg?.model ? { activeModel: cfg.model } : {}),
            onEffort: () => setSuperagentPicker('effort'),
            onPick: async ({ profile, model }) => {
              const ok = await saveSuperagentConfig({ machineId: 'local', profile, model, effort: cfg?.profile === profile && cfg?.model === model ? (cfg?.effort ?? null) : null })
              if (ok) { setSuperagentNotice(`Xerxes model set to ${formatSuperagentModelLabel(profile, model)}.`); closePicker() }
            }
          }}
        />
      ) : activePicker === 'effort' && isLocalMode ? (
        <LocalSuperagentEffortPicker activeEffort={cfg?.effort ?? null} model={cfg?.model ?? ''} onClose={closePicker} onSwitchModel={() => setSuperagentPicker('model')} profile={cfg?.profile ?? ''} t={t} />
      ) : activePicker !== null ? (
        <SuperagentModelPicker config={view.hub.supervisorConfig} initialFilter={view.pickerFilter ?? ''} {...(localMachineId ? { localMachineId } : {})} machines={view.hub.machines} mode={activePicker} onClose={closePicker} onSwitchMode={setSuperagentPicker} preferLocalMachine={modelFailed} t={t} workspaces={view.hub.workspaces} />
      ) : (
        <Box borderColor={t.ds.divider} borderSides={['top']} flexDirection="column" flexShrink={0} marginTop={1} paddingTop={1} width="100%">
          {composing ? (
            <Box flexDirection="row" flexShrink={0} width="100%"><Text bold color={t.color.accent}>{'> '}</Text><InlineSearchRow placeholder={placeholder} prefix="" t={t} value={draft} width={Math.max(14, terminal.width - 6)} /></Box>
          ) : (
            <Text color={t.ds.secondary} wrap="truncate-end">{`Browsing ${PANE_LABELS[pane]} · press 1-6 for tabs · i to write`}</Text>
          )}
          {visibleSlash.length > 0 ? (
            <Box flexDirection="column" flexShrink={0} marginTop={1} paddingLeft={1}>
              {visibleSlash.map((item, localIdx) => (
                <SelectableRow detail={`  ${item.description}`} key={item.name} label={`/${item.name}`} onClick={() => { updateDraft(''); void runSuperagentSlashCommand(`/${item.name}`) }} padX={0} selected={visibleSlashStart + localIdx === slashIdx} t={t} />
              ))}
            </Box>
          ) : null}
          <Box flexDirection="row" flexShrink={0} justifyContent="space-between" marginTop={1} width="100%">
            <Box flexGrow={1} flexShrink={1} minWidth={0}><HintLine hints={visibleHints} t={t} /></Box>
            {showFooterRight ? <Box flexShrink={0} justifyContent="flex-end" paddingLeft={2}><Text color={t.ds.meta} wrap="truncate-end">{footerRightText}</Text></Box> : null}
          </Box>
        </Box>
      )}
    </Box>
  )
}
