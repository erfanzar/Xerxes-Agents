// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
//
// `/usage` full-screen dashboard overlay. Opens immediately — mid-turn included —
// and keeps session metrics live while caching plan windows for a minute.
// Uses a clean, borderless 2-pane Nocturne layout on wide terminals (110+ cols)
// with zero dot leaders and sanitized single-line provider errors.
import { useEffect, useMemo, useRef, useState } from 'react'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'

import {
  compactTokens,
  costLabel,
  parseUsageReport,
  resetIn,
  sessionUsageRows,
  usageSourceLabel,
  usd,
  windowLabel,
  windowNote,
  type ModelUsageView,
  type SessionUsageView,
  type UsageProfileView,
  type UsageReportView,
  type UsageWindowView
} from '../../auth/usageView.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiState, patchUiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'

import { TopIdentityBar } from './appChrome.js'
import { KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { truncateEnd } from './pickerChrome.js'
import { Box, Span, Text } from './primitives.js'

/** Session numbers move every step; plan windows are cached by the runtime for a minute. */
const SESSION_POLL_MS = 5_000
const TWO_PANE_MIN_WIDTH = 110

function ago(at: number, now: number): string {
  const seconds = Math.max(0, Math.round((now - at) / 1_000))
  return seconds < 10 ? 'just now' : seconds < 60 ? `${seconds}s ago` : `${Math.round(seconds / 60)}m ago`
}

function padEndCols(value: string, cols: number): string {
  const w = stringWidth(value)
  return w >= cols ? value : `${value}${' '.repeat(cols - w)}`
}

function padStartCols(value: string, cols: number): string {
  const w = stringWidth(value)
  return w >= cols ? value : `${' '.repeat(cols - w)}${value}`
}

function formatMetricValue(label: string, value: string): string {
  if ((label === 'Turns' || label === 'Steps' || label === 'API calls') && /^\d+$/.test(value)) {
    return Number(value).toLocaleString('en-US')
  }
  return value
}

/**
 * Extract a clean single-line human error message from raw provider/HTTP error
 * payloads (such as multi-line `{ "error": { "message": "..." } }` JSON dumps).
 */
export function formatUsageError(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return 'Provider usage unavailable.'

  const extractFromObject = (obj: unknown): string | undefined => {
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return undefined
    const rec = obj as Record<string, unknown>
    if (rec.error && typeof rec.error === 'object' && !Array.isArray(rec.error)) {
      const nested = extractFromObject(rec.error)
      if (nested) return nested
    }
    for (const key of ['message', 'detail', 'error_description', 'error'] as const) {
      const val = rec[key]
      if (typeof val === 'string' && val.trim()) return val.trim()
    }
    return undefined
  }

  const brace = trimmed.indexOf('{')
  if (brace >= 0) {
    const jsonPart = trimmed.slice(brace)
    try {
      const parsed: unknown = JSON.parse(jsonPart)
      const extracted = extractFromObject(parsed)
      if (extracted) {
        return extracted.replace(/\s+/g, ' ').trim()
      }
    } catch {
      const msgMatch = /"message"\s*:\s*"((?:[^"\\]|\\.)+)"/.exec(jsonPart)
      if (msgMatch?.[1]) {
        return msgMatch[1].replace(/\\"/g, '"').replace(/\\n/g, ' ').replace(/\s+/g, ' ').trim()
      }
    }
    const prefix = trimmed.slice(0, brace).replace(/[:\s-]+$/, '').trim()
    if (prefix) return prefix.replace(/\s+/g, ' ')
  }

  return trimmed.replace(/\s+/g, ' ')
}

export interface DisplayModelRow {
  readonly key: string
  readonly model: string
  readonly qualifier?: string
  readonly calls: number
  readonly input: number
  readonly output: number
  readonly cacheRead: number
  readonly costUsd?: number
  readonly costBasis?: 'subscription'
}

/**
 * Merge exact duplicate `(model, profile, costBasis)` rows and attach a quiet
 * qualifier when the same model appears under multiple profiles or billing modes.
 */
export function normalizeModelUsageRows(models: readonly ModelUsageView[]): DisplayModelRow[] {
  const buckets = new Map<string, ModelUsageView>()
  for (const row of models) {
    const key = `${row.model}\0${row.profile ?? ''}\0${row.costBasis ?? ''}`
    const prev = buckets.get(key)
    if (!prev) {
      buckets.set(key, row)
      continue
    }
    const costUsd =
      prev.costUsd !== undefined || row.costUsd !== undefined
        ? (prev.costUsd ?? 0) + (row.costUsd ?? 0)
        : undefined
    buckets.set(key, {
      ...prev,
      calls: prev.calls + row.calls,
      input: prev.input + row.input,
      output: prev.output + row.output,
      cacheRead: prev.cacheRead + row.cacheRead,
      cacheWrite: prev.cacheWrite + row.cacheWrite,
      ...(costUsd === undefined ? {} : { costUsd })
    })
  }

  const merged = [...buckets.values()].sort(
    (a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1) || b.calls - a.calls || (b.input + b.output) - (a.input + a.output)
  )

  const nameCounts = new Map<string, number>()
  for (const row of merged) {
    nameCounts.set(row.model, (nameCounts.get(row.model) ?? 0) + 1)
  }

  return merged.map((row, idx) => {
    const duplicate = (nameCounts.get(row.model) ?? 0) > 1
    const qualifier = duplicate
      ? row.profile || (row.costBasis === 'subscription' ? 'plan' : 'api')
      : undefined
    return {
      key: `${row.model}:${row.profile ?? ''}:${row.costBasis ?? ''}:${idx}`,
      model: row.model,
      ...(qualifier ? { qualifier } : {}),
      calls: row.calls,
      input: row.input,
      output: row.output,
      cacheRead: row.cacheRead,
      ...(row.costUsd === undefined ? {} : { costUsd: row.costUsd }),
      ...(row.costBasis ? { costBasis: row.costBasis } : {})
    }
  })
}

function compactProfileFacts(facts: readonly { readonly label: string; readonly value: string }[]): {
  inlineSummary?: string
  rows: readonly { readonly label: string; readonly value: string }[]
} {
  const byLower = new Map(facts.map(fact => [fact.label.trim().toLowerCase(), fact.value.trim()]))
  const credit = byLower.get('credit left')
  const today = byLower.get('spent today')
  const month = byLower.get('this month')
  const allTime = byLower.get('all time (this key)') ?? byLower.get('all time')

  if (credit && (today || month || allTime)) {
    const parts = [
      credit.includes(' of ') ? credit.replace(' of ', ' left of ') : `${credit} left`,
      ...(today ? [`today ${today}`] : []),
      ...(month ? [`month ${month}`] : []),
      ...(allTime ? [`all time ${allTime}`] : [])
    ]
    const consumed = new Set(['credit left', 'spent today', 'this week', 'this month', 'all time (this key)', 'all time'])
    const rest = facts.filter(fact => !consumed.has(fact.label.trim().toLowerCase()))
    return { inlineSummary: parts.join(' · '), rows: rest }
  }

  return { rows: facts }
}

function barColor(percent: number, t: Theme): string {
  if (percent >= 90) return t.color.error
  if (percent >= 70) return t.color.warn
  return t.color.accent
}

function QuotaBarRow({
  label,
  labelWidth = 10,
  barCells = 10,
  percent,
  note,
  right,
  t,
  width
}: {
  label: string
  labelWidth?: number
  barCells?: number
  percent: number
  note?: string
  right?: string
  t: Theme
  width: number
}) {
  const clamped = Math.max(0, Math.min(100, percent))
  const filled = clamped <= 0 ? 0 : Math.min(barCells, Math.max(1, Math.round((clamped / 100) * barCells)))
  const pctText = `${Math.round(clamped)}%`
  const showBar = width >= 36
  const showNote = Boolean(note) && width >= 44
  const showRight = Boolean(right) && width >= 40
  const labelText = padEndCols(truncateEnd(label, labelWidth), labelWidth)

  return (
    <Box flexDirection="row" flexShrink={0} width="100%">
      <Text wrap="truncate-end">
        <Span color={t.ds.secondary}>{`  ${labelText}  `}</Span>
        {showBar ? (
          <>
            <Span color={barColor(clamped, t)}>{'█'.repeat(filled)}</Span>
            <Span color={t.ds.divider}>{'░'.repeat(barCells - filled)}</Span>
            <Span color={t.ds.strong}>{`  ${padStartCols(pctText, 4)}`}</Span>
          </>
        ) : (
          <Span bold color={t.ds.strong}>{pctText}</Span>
        )}
        {showNote ? <Span color={t.ds.secondary}>{`  ${note}`}</Span> : null}
        {showRight ? <Span color={t.ds.meta}>{`  ${right}`}</Span> : null}
      </Text>
    </Box>
  )
}

function SessionCard({ session, t, width }: { session: SessionUsageView; t: Theme; width: number }) {
  const cost =
    session.costBasis === 'subscription'
      ? 'Included in plan'
      : session.costUsd !== undefined
        ? usd(session.costUsd)
        : undefined
  const rows = sessionUsageRows(session)
    .filter(([label]) => label !== 'Cost')
    .map(([label, value]) => [label, formatMetricValue(label, value)] as const)
  const twoCol = width >= 62
  const colWidth = twoCol ? Math.max(24, Math.floor((width - 4) / 2)) : Math.max(16, width - 2)
  const labelCols = 16
  const pairs: Array<readonly [readonly [string, string], (readonly [string, string]) | undefined]> = []
  if (twoCol) {
    for (let i = 0; i < rows.length; i += 2) {
      pairs.push([rows[i]!, rows[i + 1]])
    }
  }

  const headerMeta = [session.model, cost].filter(Boolean).join(' · ')

  return (
    <Box flexDirection="column" flexShrink={0} width="100%">
      <SectionRuleHeader label="This session" meta={headerMeta || 'live metrics'} t={t} width={width} />
      {twoCol ? (
        <Box flexDirection="column" flexShrink={0} width="100%">
          {pairs.map(([left, right], idx) => (
            <Box flexDirection="row" flexShrink={0} gap={2} key={`pair-${idx}`} paddingLeft={1} width="100%">
              <Box flexShrink={0} width={colWidth}>
                <Text wrap="truncate-end">
                  <Span color={t.ds.meta}>{padEndCols(left[0], labelCols)}</Span>
                  <Span color={t.color.text}>{truncateEnd(left[1], Math.max(8, colWidth - labelCols))}</Span>
                </Text>
              </Box>
              {right ? (
                <Box flexGrow={1} minWidth={0}>
                  <Text wrap="truncate-end">
                    <Span color={t.ds.meta}>{padEndCols(right[0], labelCols)}</Span>
                    <Span color={t.color.text}>{truncateEnd(right[1], Math.max(8, colWidth - labelCols))}</Span>
                  </Text>
                </Box>
              ) : null}
            </Box>
          ))}
        </Box>
      ) : (
        <Box flexDirection="column" flexShrink={0} width="100%">
          {rows.map(([label, value]) => (
            <Box flexShrink={0} key={label} paddingLeft={1} width="100%">
              <Text wrap="truncate-end">
                <Span color={t.ds.meta}>{padEndCols(label, labelCols)}</Span>
                <Span color={t.color.text}>{truncateEnd(value, Math.max(8, width - labelCols - 2))}</Span>
              </Text>
            </Box>
          ))}
        </Box>
      )}
      {session.contextMax > 0 ? (
        <Box flexShrink={0} marginTop={0} width="100%">
          <QuotaBarRow
            barCells={10}
            label="Context"
            labelWidth={12}
            note={`${compactTokens(session.contextUsed)} / ${compactTokens(session.contextMax)}`}
            percent={(session.contextUsed / session.contextMax) * 100}
            t={t}
            width={width}
          />
        </Box>
      ) : null}
    </Box>
  )
}

function ProfileBlock({
  now,
  profile,
  t,
  width
}: {
  now: number
  profile: UsageProfileView
  t: Theme
  width: number
}) {
  const sourceNotes = [usageSourceLabel(profile.source, profile.provider), profile.plan].filter(
    (note): note is string => Boolean(note)
  )
  const rightStatus =
    profile.balance ??
    (profile.status === 'unsupported'
      ? 'no limits published'
      : profile.status === 'error'
        ? 'unavailable'
        : undefined)
  const dotColor =
    profile.status === 'error'
      ? t.color.error
      : profile.active
        ? t.color.ok
        : t.ds.meta
  const dotGlyph = profile.status === 'error' || profile.active ? '●' : '○'
  const rightColor =
    profile.status === 'error'
      ? t.color.error
      : profile.balance
        ? t.color.ok
        : t.ds.meta
  const facts = profile.facts?.length ? compactProfileFacts(profile.facts) : { rows: [] }
  const cleanError = profile.status === 'error' && profile.message ? formatUsageError(profile.message) : ''

  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={dotColor}>{`${dotGlyph} `}</Span>
            <Span bold color={t.ds.strong}>{profile.label}</Span>
            {sourceNotes.length ? <Span color={t.ds.meta}>{`  ${sourceNotes.join(' · ')}`}</Span> : null}
          </Text>
        </Box>
        {rightStatus ? (
          <Box flexShrink={0} paddingLeft={1}>
            <Text color={rightColor} wrap="truncate-end">
              {rightStatus}
            </Text>
          </Box>
        ) : null}
      </Box>

      {profile.windows.map((window: UsageWindowView, idx) => {
        const reset = resetIn(window, profile.fetchedAt, now)
        const note = windowNote(window)
        return (
          <QuotaBarRow
            barCells={10}
            key={`${profile.profile}:w:${idx}:${window.label}`}
            label={windowLabel(window)}
            labelWidth={10}
            {...(note ? { note } : {})}
            percent={window.usedPercent}
            {...(reset ? { right: `resets in ${reset}` } : {})}
            t={t}
            width={width}
          />
        )
      })}

      {facts.inlineSummary ? (
        <Box flexShrink={0} paddingLeft={2} width="100%">
          <Text color={t.ds.secondary} wrap="truncate-end">
            {truncateEnd(facts.inlineSummary, Math.max(12, width - 2))}
          </Text>
        </Box>
      ) : null}

      {facts.rows.map((fact, idx) => (
        <Box flexShrink={0} key={`${profile.profile}:f:${idx}:${fact.label}`} paddingLeft={2} width="100%">
          <Text wrap="truncate-end">
            <Span color={t.ds.meta}>{padEndCols(truncateEnd(fact.label, 22), 23)}</Span>
            <Span color={t.ds.secondary}>{truncateEnd(fact.value, Math.max(10, width - 25))}</Span>
          </Text>
        </Box>
      ))}

      {cleanError ? (
        <Box flexShrink={0} paddingLeft={2} width="100%">
          <Text color={t.color.warn} wrap="wrap">
            {cleanError}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

function ModelSpendPane({
  focused,
  models,
  t,
  width
}: {
  focused?: boolean
  models: readonly ModelUsageView[] | undefined
  t: Theme
  width: number
}) {
  const rows = useMemo(() => (models ? normalizeModelUsageRows(models) : []), [models])
  const priced = useMemo(
    () => (models ?? []).filter(model => model.costUsd !== undefined && model.costBasis !== 'subscription'),
    [models]
  )
  const total = useMemo(() => priced.reduce((sum, model) => sum + (model.costUsd ?? 0), 0), [priced])

  if (!models) return null

  const meta = priced.length ? `last 30 days · ${usd(total)}` : 'last 30 days'
  const showTokens = width >= 54
  const costCols = 9
  const callsCols = 7
  const tokensCols = showTokens ? Math.max(22, Math.min(34, Math.floor(width * 0.42))) : 0
  const gaps = showTokens ? 6 : 4
  const modelCols = Math.max(14, width - costCols - callsCols - tokensCols - gaps)

  return (
    <Box flexDirection="column" flexShrink={0} width="100%">
      <SectionRuleHeader
        label={focused ? 'By model · active' : 'By model'}
        meta={meta}
        t={t}
        width={width}
      />
      {!rows.length ? (
        <Text color={t.ds.meta}>No model calls recorded yet.</Text>
      ) : (
        <>
          <Box
            borderColor={t.ds.divider}
            borderSides={['bottom']}
            flexShrink={0}
            width="100%"
          >
            <Text color={t.ds.meta} wrap="truncate-end">
              {padEndCols('MODEL', modelCols)}
              {'  '}
              {padStartCols('COST', costCols)}
              {'  '}
              {padStartCols('CALLS', callsCols)}
              {showTokens ? `  ${padEndCols('TOKENS', tokensCols)}` : ''}
            </Text>
          </Box>
          {rows.map(row => {
            const rawCost = costLabel(row.costUsd, row.costBasis)
            const shortCost = rawCost === 'Included in plan' ? 'Plan' : rawCost === 'price unknown' ? '—' : rawCost
            const costColor = row.costBasis === 'subscription' ? t.color.ok : row.costUsd !== undefined && row.costUsd > 0 ? t.ds.strong : t.ds.meta
            const qualSuffix = row.qualifier ? ` (${row.qualifier})` : ''
            const displayName = truncateEnd(`${row.model}${qualSuffix}`, modelCols)
            const tokenParts = [`${compactTokens(row.input)} in`, `${compactTokens(row.output)} out`]
            if (row.cacheRead > 0 && tokensCols >= 28) tokenParts.push(`${compactTokens(row.cacheRead)} cached`)
            const tokenSummary = truncateEnd(tokenParts.join(' · '), tokensCols)

            return (
              <Box flexShrink={0} key={row.key} width="100%">
                <Text wrap="truncate-end">
                  <Span color={t.color.text}>{padEndCols(displayName, modelCols)}</Span>
                  {'  '}
                  <Span color={costColor}>{padStartCols(shortCost, costCols)}</Span>
                  {'  '}
                  <Span color={t.ds.secondary}>{padStartCols(row.calls.toLocaleString('en-US'), callsCols)}</Span>
                  {showTokens ? <Span color={t.ds.meta}>{`  ${tokenSummary}`}</Span> : null}
                </Text>
              </Box>
            )
          })}
        </>
      )}
    </Box>
  )
}

export function UsageOverlay({ t, initialRefresh = false }: { t: Theme; initialRefresh?: boolean }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const uiState = useStore($uiState)
  const scrollAcceleration = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const padX = fullWidth >= 60 ? 2 : 1
  const innerWidth = Math.max(16, fullWidth - padX * 2)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))

  const [report, setReport] = useState<UsageReportView | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const [focusPane, setFocusPane] = useState<'left' | 'right'>('left')
  const leftScroll = useRef<ScrollBoxRenderable | null>(null)
  const rightScroll = useRef<ScrollBoxRenderable | null>(null)
  const [revision, setRevision] = useState(0)

  const hasModels = Boolean(report?.models)
  const wide = innerWidth >= TWO_PANE_MIN_WIDTH && hasModels

  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout>
    if (!gateway) {
      setReport(null)
      setLoading(false)
      setError('Connect to the runtime to see usage.')
      return
    }
    const load = async (refresh: boolean) => {
      setLoading(true)
      try {
        // Raw request: an older runtime answers `{ ok: false, error: "Unknown method" }`.
        const raw = await gateway.gw.request<Record<string, unknown>>('usage.report', refresh ? { refresh: true } : {})
        if (!current) return
        if (!raw || typeof raw !== 'object' || raw.ok === false) {
          const reason = String(raw?.error ?? 'Usage is unavailable.')
          setError(
            /unknown method/i.test(reason)
              ? 'Plan limits need the latest runtime. Restart the runtime to update it.'
              : formatUsageError(reason)
          )
          return
        }
        const next = parseUsageReport(raw)
        setReport(next)
        setError('')
        setNow(Date.now())
        const session = raw.session as Record<string, number> | undefined
        if (session) {
          patchUiState({
            usage: {
              calls: session.calls ?? 0,
              input: session.input ?? 0,
              output: session.output ?? 0,
              total: session.total ?? 0
            }
          })
        }
      } catch (failure) {
        if (current) setError(formatUsageError(failure instanceof Error ? failure.message : String(failure)))
      } finally {
        if (current) {
          setLoading(false)
          timer = setTimeout(() => {
            void load(false)
          }, SESSION_POLL_MS)
          timer.unref?.()
        }
      }
    }
    void load(initialRefresh || revision > 0)
    return () => {
      current = false
      clearTimeout(timer)
    }
  }, [gateway, initialRefresh, revision])

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const paging = isPageDownKey(key) || isPageUpKey(key)
    if (!paging && !['escape', 'q', 'r', 'tab', 'up', 'down', 'home', 'end'].includes(key.name)) return
    key.preventDefault()
    key.stopPropagation()
    if (key.name === 'escape' || key.name === 'q') {
      patchOverlayState({ usage: false })
      return
    }
    if (key.name === 'r') {
      setRevision(value => value + 1)
      return
    }
    if (key.name === 'tab' && wide) {
      setFocusPane(pane => (pane === 'left' ? 'right' : 'left'))
      return
    }
    const target = wide && focusPane === 'right' ? rightScroll.current : leftScroll.current
    if (key.name === 'home') target?.scrollTo(0)
    else if (key.name === 'end') target?.scrollTo(Number.MAX_SAFE_INTEGER)
    else target?.scrollBy((key.name === 'up' || isPageUpKey(key) ? -1 : 1) * (paging ? Math.max(1, fullHeight - 8) : 1))
  })

  const status =
    loading && !report
      ? 'checking your plans…'
      : report
        ? `updated ${ago(report.fetchedAt, now)}${loading ? ' · refreshing…' : ''}`
        : ''

  const leftWidth = wide ? Math.floor(innerWidth * 0.52) : innerWidth
  const leftInnerWidth = Math.max(24, leftWidth - (wide ? 2 : 0))
  const rightInnerWidth = Math.max(24, innerWidth - leftWidth - 3)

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
        paddingLeft={padX}
        paddingRight={padX}
        paddingTop={fullHeight >= 24 ? 1 : 0}
        width="100%"
      >
        <SectionRuleHeader label="Usage" meta={status || 'session & provider limits'} t={t} width={innerWidth} />
        {fullHeight >= 24 ? (
          <Box flexShrink={0} marginBottom={1} width="100%">
            <Text color={t.ds.secondary} wrap="truncate-end">
              This session, plan quotas, and 30-day model spend.
            </Text>
          </Box>
        ) : null}
        {error ? (
          <Box flexShrink={0} marginBottom={1} width="100%">
            <Text color={t.color.error} wrap="wrap">
              {error}
            </Text>
          </Box>
        ) : null}

        {!report ? (
          <Box flexGrow={1} minHeight={0}>
            {loading && !error ? <Text color={t.ds.meta}>Loading session and provider usage…</Text> : null}
          </Box>
        ) : wide ? (
          <Box flexDirection="row" flexGrow={1} flexShrink={1} minHeight={0} width="100%">
            <Box flexDirection="column" flexShrink={0} minHeight={0} paddingRight={2} width={leftWidth}>
              <scrollbox
                contentOptions={{ flexDirection: 'column' }}
                ref={leftScroll}
                scrollAcceleration={scrollAcceleration}
                style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
                verticalScrollbarOptions={{ visible: false }}
              >
                {report.session ? <SessionCard session={report.session} t={t} width={leftInnerWidth} /> : null}
                <Box flexDirection="column" flexShrink={0} marginTop={report.session ? 1 : 0} width="100%">
                  <SectionRuleHeader
                    label="Plans & keys"
                    meta={report.profiles.length ? `${report.profiles.length} imported` : 'none imported'}
                    t={t}
                    width={leftInnerWidth}
                  />
                  {!report.profiles.length ? (
                    <Text color={t.ds.meta}>No provider profiles imported yet. Add one with /provider.</Text>
                  ) : (
                    report.profiles.map(profile => (
                      <ProfileBlock key={profile.profile} now={now} profile={profile} t={t} width={leftInnerWidth} />
                    ))
                  )}
                </Box>
              </scrollbox>
            </Box>

            <Box
              borderColor={t.ds.divider}
              borderSides={['left']}
              flexDirection="column"
              flexGrow={1}
              minHeight={0}
              minWidth={0}
              paddingLeft={2}
            >
              <scrollbox
                contentOptions={{ flexDirection: 'column' }}
                ref={rightScroll}
                scrollAcceleration={scrollAcceleration}
                style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
                verticalScrollbarOptions={{ visible: false }}
              >
                <ModelSpendPane
                  focused={focusPane === 'right'}
                  models={report.models}
                  t={t}
                  width={rightInnerWidth}
                />
              </scrollbox>
            </Box>
          </Box>
        ) : (
          <scrollbox
            contentOptions={{ flexDirection: 'column' }}
            ref={leftScroll}
            scrollAcceleration={scrollAcceleration}
            style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}
            verticalScrollbarOptions={{ visible: false }}
          >
            {report.session ? <SessionCard session={report.session} t={t} width={innerWidth} /> : null}
            <Box flexDirection="column" flexShrink={0} marginTop={report.session ? 1 : 0} width="100%">
              <SectionRuleHeader
                label="Plans & keys"
                meta={report.profiles.length ? `${report.profiles.length} imported` : 'none imported'}
                t={t}
                width={innerWidth}
              />
              {!report.profiles.length ? (
                <Text color={t.ds.meta}>No provider profiles imported yet. Add one with /provider.</Text>
              ) : (
                report.profiles.map(profile => (
                  <ProfileBlock key={profile.profile} now={now} profile={profile} t={t} width={innerWidth} />
                ))
              )}
            </Box>
            {report.models ? (
              <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
                <ModelSpendPane models={report.models} t={t} width={innerWidth} />
              </Box>
            ) : null}
          </scrollbox>
        )}

        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          marginTop={fullHeight >= 24 ? 1 : 0}
          width="100%"
        >
          <KeyboardHintFooter
            optional={[
              ...(wide ? [{ key: 'Tab', action: 'switch pane' }] : []),
              { key: '⌃b/⌃f', action: 'page' },
              { key: 'R', action: 'refresh plans' },
              { key: '↑↓', action: 'scroll' }
            ]}
            pinned={[{ key: 'Esc', action: 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
      </Box>
    </box>
  )
}
