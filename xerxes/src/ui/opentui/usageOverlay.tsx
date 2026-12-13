// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// `/usage` full-screen dashboard overlay: borderless 2-pane Nocturne layout on wide terminals (110+ cols).
import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import {
  compactTokens, costLabel, parseUsageReport, resetIn, sessionUsageRows, usageSourceLabel, usd,
  windowLabel, windowNote, type ModelUsageView, type SessionUsageView, type UsageProfileView,
  type UsageReportView, type UsageWindowView
} from '../../auth/usageView.js'
import { compactObj, isPlainObject } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { patchUiState } from '../app/uiStore.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import type { Theme } from '../theme.js'
import { FullScreenCanvasShell, truncateEnd, type KeyboardHint } from './dialogChrome.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { consumeKey, SplitPane } from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'

const SESSION_POLL_MS = 5_000
const TWO_PANE_MIN_WIDTH = 110

const ago = (at: number, now: number) => {
  const s = Math.max(0, Math.round((now - at) / 1_000))
  return s < 10 ? 'just now' : s < 60 ? `${s}s ago` : `${Math.round(s / 60)}m ago`
}
const padCols = (value: string, cols: number, start = false) => {
  const gap = cols - stringWidth(value)
  return gap <= 0 ? value : start ? `${' '.repeat(gap)}${value}` : `${value}${' '.repeat(gap)}`
}
const formatMetric = (label: string, value: string) =>
  (label === 'Turns' || label === 'Steps' || label === 'API calls') && /^\d+$/.test(value) ? Number(value).toLocaleString('en-US') : value

/** Extract a clean single-line human error message from raw provider/HTTP error payloads. */
export function formatUsageError(raw: string): string {
  const trimmed = raw.trim()
  if (!trimmed) return 'Provider usage unavailable.'
  const extract = (obj: unknown): string | undefined => {
    if (!isPlainObject(obj)) return undefined
    if (isPlainObject(obj.error)) { const nested = extract(obj.error); if (nested) return nested }
    for (const key of ['message', 'detail', 'error_description', 'error'] as const) {
      const val = obj[key]
      if (typeof val === 'string' && val.trim()) return val.trim()
    }
    return undefined
  }
  const brace = trimmed.indexOf('{')
  if (brace >= 0) {
    const jsonPart = trimmed.slice(brace)
    try {
      const extracted = extract(JSON.parse(jsonPart))
      if (extracted) return extracted.replace(/\s+/g, ' ').trim()
    } catch {
      const m = /"message"\s*:\s*"((?:[^"\\]|\\.)+)"/.exec(jsonPart)
      if (m?.[1]) return m[1].replace(/\\"/g, '"').replace(/\\n/g, ' ').replace(/\s+/g, ' ').trim()
    }
    const prefix = trimmed.slice(0, brace).replace(/[:\s-]+$/, '').trim()
    if (prefix) return prefix.replace(/\s+/g, ' ')
  }
  return trimmed.replace(/\s+/g, ' ')
}

export interface DisplayModelRow {
  readonly key: string; readonly model: string; readonly qualifier?: string
  readonly calls: number; readonly input: number; readonly output: number; readonly cacheRead: number
  readonly costUsd?: number; readonly costBasis?: 'subscription'
}

/** Merge duplicate `(model, profile, costBasis)` rows and qualify models appearing across profiles. */
export function normalizeModelUsageRows(models: readonly ModelUsageView[]): DisplayModelRow[] {
  const buckets = new Map<string, ModelUsageView>()
  for (const row of models) {
    const key = `${row.model}\0${row.profile ?? ''}\0${row.costBasis ?? ''}`
    const prev = buckets.get(key)
    if (!prev) { buckets.set(key, row); continue }
    const costUsd = prev.costUsd !== undefined || row.costUsd !== undefined ? (prev.costUsd ?? 0) + (row.costUsd ?? 0) : undefined
    buckets.set(key, {
      ...prev, calls: prev.calls + row.calls, input: prev.input + row.input, output: prev.output + row.output,
      cacheRead: prev.cacheRead + row.cacheRead, cacheWrite: prev.cacheWrite + row.cacheWrite, ...compactObj({ costUsd }),
    })
  }
  const merged = [...buckets.values()].sort((a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1) || b.calls - a.calls || (b.input + b.output) - (a.input + a.output))
  const counts = new Map<string, number>()
  for (const row of merged) counts.set(row.model, (counts.get(row.model) ?? 0) + 1)
  return merged.map((row, idx) => {
    const qualifier = (counts.get(row.model) ?? 0) > 1 ? row.profile || (row.costBasis === 'subscription' ? 'plan' : 'api') : undefined
    return {
      key: `${row.model}:${row.profile ?? ''}:${row.costBasis ?? ''}:${idx}`,
      model: row.model, calls: row.calls, input: row.input, output: row.output, cacheRead: row.cacheRead,
      ...compactObj({ qualifier, costUsd: row.costUsd, costBasis: row.costBasis }),
    }
  })
}

function compactProfileFacts(facts: readonly { readonly label: string; readonly value: string }[]): { inlineSummary?: string; rows: readonly { readonly label: string; readonly value: string }[] } {
  const byLower = new Map(facts.map(f => [f.label.trim().toLowerCase(), f.value.trim()]))
  const credit = byLower.get('credit left'), today = byLower.get('spent today'), month = byLower.get('this month')
  const allTime = byLower.get('all time (this key)') ?? byLower.get('all time')
  if (!credit || !(today || month || allTime)) return { rows: facts }
  const parts = [
    credit.includes(' of ') ? credit.replace(' of ', ' left of ') : `${credit} left`,
    ...(today ? [`today ${today}`] : []), ...(month ? [`month ${month}`] : []), ...(allTime ? [`all time ${allTime}`] : []),
  ]
  const consumed = new Set(['credit left', 'spent today', 'this week', 'this month', 'all time (this key)', 'all time'])
  return { inlineSummary: parts.join(' · '), rows: facts.filter(f => !consumed.has(f.label.trim().toLowerCase())) }
}

const barColor = (pct: number, t: Theme) => (pct >= 90 ? t.color.error : pct >= 70 ? t.color.warn : t.color.accent)

function QuotaBarRow({ label, labelWidth = 10, barCells = 10, percent, note, right, t, width }: {
  label: string; labelWidth?: number; barCells?: number; percent: number; note?: string; right?: string; t: Theme; width: number
}) {
  const clamped = Math.max(0, Math.min(100, percent))
  const filled = clamped <= 0 ? 0 : Math.min(barCells, Math.max(1, Math.round((clamped / 100) * barCells)))
  const pctText = `${Math.round(clamped)}%`
  return (
    <Box flexDirection="row" flexShrink={0} width="100%">
      <Text wrap="truncate-end">
        <Span color={t.ds.secondary}>{`  ${padCols(truncateEnd(label, labelWidth), labelWidth)}  `}</Span>
        {width >= 36 ? (
          <><Span color={barColor(clamped, t)}>{'█'.repeat(filled)}</Span><Span color={t.ds.divider}>{'░'.repeat(barCells - filled)}</Span><Span color={t.ds.strong}>{`  ${padCols(pctText, 4, true)}`}</Span></>
        ) : <Span bold color={t.ds.strong}>{pctText}</Span>}
        {note && width >= 44 ? <Span color={t.ds.secondary}>{`  ${note}`}</Span> : null}
        {right && width >= 40 ? <Span color={t.ds.meta}>{`  ${right}`}</Span> : null}
      </Text>
    </Box>
  )
}

function SessionCard({ session, t, width }: { session: SessionUsageView; t: Theme; width: number }) {
  const cost = session.costBasis === 'subscription' ? 'Included in plan' : session.costUsd !== undefined ? usd(session.costUsd) : undefined
  const rows = sessionUsageRows(session).filter(([l]) => l !== 'Cost').map(([l, v]) => [l, formatMetric(l, v)] as const)
  const twoCol = width >= 62, colW = twoCol ? Math.max(24, Math.floor((width - 4) / 2)) : Math.max(16, width - 2), labelCols = 16
  const cell = ([label, val]: readonly [string, string], w: number) => (
    <Text wrap="truncate-end"><Span color={t.ds.meta}>{padCols(label, labelCols)}</Span><Span color={t.color.text}>{truncateEnd(val, Math.max(8, w - labelCols))}</Span></Text>
  )
  return (
    <Box flexDirection="column" flexShrink={0} width="100%">
      <SectionRuleHeader label="This session" meta={[session.model, cost].filter(Boolean).join(' · ') || 'live metrics'} t={t} width={width} />
      {twoCol ? Array.from({ length: Math.ceil(rows.length / 2) }, (_, i) => {
        const left = rows[i * 2]!, right = rows[i * 2 + 1]
        return (
          <Box flexDirection="row" flexShrink={0} gap={2} key={`pair-${i}`} paddingLeft={1} width="100%">
            <Box flexShrink={0} width={colW}>{cell(left, colW)}</Box>
            {right ? <Box flexGrow={1} minWidth={0}>{cell(right, colW)}</Box> : null}
          </Box>
        )
      }) : rows.map(row => <Box flexShrink={0} key={row[0]} paddingLeft={1} width="100%">{cell(row, width - 2)}</Box>)}
      {session.contextMax > 0 ? (
        <QuotaBarRow barCells={10} label="Context" labelWidth={12} note={`${compactTokens(session.contextUsed)} / ${compactTokens(session.contextMax)}`} percent={(session.contextUsed / session.contextMax) * 100} t={t} width={width} />
      ) : null}
    </Box>
  )
}

function ProfileBlock({ now, profile, t, width }: { now: number; profile: UsageProfileView; t: Theme; width: number }) {
  const sourceNotes = [usageSourceLabel(profile.source, profile.provider), profile.plan].filter((n): n is string => Boolean(n))
  const rightStatus = profile.balance ?? (profile.status === 'unsupported' ? 'no limits published' : profile.status === 'error' ? 'unavailable' : undefined)
  const dotColor = profile.status === 'error' ? t.color.error : profile.active ? t.color.ok : t.ds.meta
  const rightColor = profile.status === 'error' ? t.color.error : profile.balance ? t.color.ok : t.ds.meta
  const facts = profile.facts?.length ? compactProfileFacts(profile.facts) : { rows: [] }
  const cleanError = profile.status === 'error' && profile.message ? formatUsageError(profile.message) : ''
  return (
    <Box flexDirection="column" flexShrink={0} marginBottom={1} width="100%">
      <Box flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={dotColor}>{`${profile.status === 'error' || profile.active ? '●' : '○'} `}</Span>
            <Span bold color={t.ds.strong}>{profile.label}</Span>
            {sourceNotes.length ? <Span color={t.ds.meta}>{`  ${sourceNotes.join(' · ')}`}</Span> : null}
          </Text>
        </Box>
        {rightStatus ? <Box flexShrink={0} paddingLeft={1}><Text color={rightColor} wrap="truncate-end">{rightStatus}</Text></Box> : null}
      </Box>
      {profile.windows.map((w: UsageWindowView, idx) => {
        const reset = resetIn(w, profile.fetchedAt, now), note = windowNote(w)
        return <QuotaBarRow barCells={10} key={`${profile.profile}:w:${idx}:${w.label}`} label={windowLabel(w)} labelWidth={10} {...(note ? { note } : {})} percent={w.usedPercent} {...(reset ? { right: `resets in ${reset}` } : {})} t={t} width={width} />
      })}
      {facts.inlineSummary ? <Box flexShrink={0} paddingLeft={2} width="100%"><Text color={t.ds.secondary} wrap="truncate-end">{truncateEnd(facts.inlineSummary, Math.max(12, width - 2))}</Text></Box> : null}
      {facts.rows.map((fact, idx) => (
        <Box flexShrink={0} key={`${profile.profile}:f:${idx}:${fact.label}`} paddingLeft={2} width="100%">
          <Text wrap="truncate-end"><Span color={t.ds.meta}>{padCols(truncateEnd(fact.label, 22), 23)}</Span><Span color={t.ds.secondary}>{truncateEnd(fact.value, Math.max(10, width - 25))}</Span></Text>
        </Box>
      ))}
      {cleanError ? <Box flexShrink={0} paddingLeft={2} width="100%"><Text color={t.color.warn} wrap="wrap">{cleanError}</Text></Box> : null}
    </Box>
  )
}

function ModelSpendPane({ focused, models, t, width }: { focused?: boolean; models: readonly ModelUsageView[] | undefined; t: Theme; width: number }) {
  const rows = useMemo(() => (models ? normalizeModelUsageRows(models) : []), [models])
  const priced = useMemo(() => (models ?? []).filter(m => m.costUsd !== undefined && m.costBasis !== 'subscription'), [models])
  const total = useMemo(() => priced.reduce((sum, m) => sum + (m.costUsd ?? 0), 0), [priced])
  if (!models) return null

  const showTokens = width >= 54, costCols = 9, callsCols = 7
  const tokensCols = showTokens ? Math.max(22, Math.min(34, Math.floor(width * 0.42))) : 0
  const modelCols = Math.max(14, width - costCols - callsCols - tokensCols - (showTokens ? 6 : 4))

  return (
    <Box flexDirection="column" flexShrink={0} width="100%">
      <SectionRuleHeader label={focused ? 'By model · active' : 'By model'} meta={priced.length ? `last 30 days · ${usd(total)}` : 'last 30 days'} t={t} width={width} />
      {!rows.length ? <Text color={t.ds.meta}>No model calls recorded yet.</Text> : (
        <>
          <Box borderColor={t.ds.divider} borderSides={['bottom']} flexShrink={0} width="100%">
            <Text color={t.ds.meta} wrap="truncate-end">{`${padCols('MODEL', modelCols)}  ${padCols('COST', costCols, true)}  ${padCols('CALLS', callsCols, true)}${showTokens ? `  ${padCols('TOKENS', tokensCols)}` : ''}`}</Text>
          </Box>
          {rows.map(row => {
            const rawCost = costLabel(row.costUsd, row.costBasis)
            const shortCost = rawCost === 'Included in plan' ? 'Plan' : rawCost === 'price unknown' ? '—' : rawCost
            const costColor = row.costBasis === 'subscription' ? t.color.ok : row.costUsd !== undefined && row.costUsd > 0 ? t.ds.strong : t.ds.meta
            const displayName = truncateEnd(`${row.model}${row.qualifier ? ` (${row.qualifier})` : ''}`, modelCols)
            const tokenParts = [`${compactTokens(row.input)} in`, `${compactTokens(row.output)} out`, ...(row.cacheRead > 0 && tokensCols >= 28 ? [`${compactTokens(row.cacheRead)} cached`] : [])]
            return (
              <Box flexShrink={0} key={row.key} width="100%">
                <Text wrap="truncate-end">
                  <Span color={t.color.text}>{padCols(displayName, modelCols)}</Span>{'  '}
                  <Span color={costColor}>{padCols(shortCost, costCols, true)}</Span>{'  '}
                  <Span color={t.ds.secondary}>{padCols(row.calls.toLocaleString('en-US'), callsCols, true)}</Span>
                  {showTokens ? <Span color={t.ds.meta}>{`  ${truncateEnd(tokenParts.join(' · '), tokensCols)}`}</Span> : null}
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
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const scrollAccel = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])
  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - (fullWidth >= 60 ? 4 : 2))

  const [report, setReport] = useState<UsageReportView | null>(null), [error, setError] = useState(''), [loading, setLoading] = useState(false)
  const [now, setNow] = useState(() => Date.now()), [focusPane, setFocusPane] = useState<'left' | 'right'>('left'), [revision, setRevision] = useState(0)
  const leftScroll = useRef<ScrollBoxRenderable | null>(null), rightScroll = useRef<ScrollBoxRenderable | null>(null)
  const wide = innerWidth >= TWO_PANE_MIN_WIDTH && Boolean(report?.models)

  useEffect(() => {
    let current = true, timer: ReturnType<typeof setTimeout>
    if (!gateway) { setReport(null); setLoading(false); setError('Connect to the runtime to see usage.'); return }
    const load = async (refresh: boolean) => {
      setLoading(true)
      try {
        const raw = await gateway.gw.request<Record<string, unknown>>('usage.report', refresh ? { refresh: true } : {})
        if (!current) return
        if (!isPlainObject(raw) || raw.ok === false) {
          const reason = String(raw?.error ?? 'Usage is unavailable.')
          setError(/unknown method/i.test(reason) ? 'Plan limits need the latest runtime. Restart the runtime to update it.' : formatUsageError(reason))
          return
        }
        setReport(parseUsageReport(raw)); setError(''); setNow(Date.now())
        const s = raw.session as Record<string, number> | undefined
        if (s) patchUiState({ usage: { calls: s.calls ?? 0, input: s.input ?? 0, output: s.output ?? 0, total: s.total ?? 0 } })
      } catch (e) { if (current) setError(formatUsageError(e instanceof Error ? e.message : String(e))) }
      finally { if (current) { setLoading(false); timer = setTimeout(() => { void load(false) }, SESSION_POLL_MS); timer.unref?.() } }
    }
    void load(initialRefresh || revision > 0)
    return () => { current = false; clearTimeout(timer) }
  }, [gateway, initialRefresh, revision])

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const paging = isPageDownKey(key) || isPageUpKey(key)
    if (!paging && !['escape', 'q', 'r', 'tab', 'up', 'down', 'home', 'end'].includes(key.name)) return
    consumeKey(key)
    if (key.name === 'escape' || key.name === 'q') { patchOverlayState({ usage: false }); return }
    if (key.name === 'r') { setRevision(v => v + 1); return }
    if (key.name === 'tab' && wide) { setFocusPane(p => (p === 'left' ? 'right' : 'left')); return }
    const target = wide && focusPane === 'right' ? rightScroll.current : leftScroll.current
    if (key.name === 'home') target?.scrollTo(0)
    else if (key.name === 'end') target?.scrollTo(Number.MAX_SAFE_INTEGER)
    else target?.scrollBy((key.name === 'up' || isPageUpKey(key) ? -1 : 1) * (paging ? Math.max(1, fullHeight - 8) : 1))
  })

  const status = loading && !report ? 'checking your plans…' : report ? `updated ${ago(report.fetchedAt, now)}${loading ? ' · refreshing…' : ''}` : ''
  const leftWidth = wide ? Math.floor(innerWidth * 0.52) : innerWidth
  const leftInnerWidth = Math.max(24, leftWidth - (wide ? 2 : 0))
  const rightInnerWidth = Math.max(24, innerWidth - leftWidth - 3)
  const scrollProps = { contentOptions: { flexDirection: 'column' as const }, scrollAcceleration: scrollAccel, style: { flexGrow: 1, flexShrink: 1, minHeight: 0 }, verticalScrollbarOptions: { visible: false } }
  const keyboardHints: KeyboardHint[] = [
    ...(wide ? [{ key: 'Tab', label: 'switch pane' }] : []),
    { key: '⌃b/⌃f', label: 'page' }, { key: 'R', label: 'refresh plans' }, { key: '↑↓', label: 'scroll' }, { key: 'Esc', label: 'close' },
  ]
  const renderSummary = (w: number) => report ? (
    <>
      {report.session ? <SessionCard session={report.session} t={t} width={w} /> : null}
      <Box flexDirection="column" flexShrink={0} marginTop={report.session ? 1 : 0} width="100%">
        <SectionRuleHeader label="Plans & keys" meta={report.profiles.length ? `${report.profiles.length} imported` : 'none imported'} t={t} width={w} />
        {!report.profiles.length ? <Text color={t.ds.meta}>No provider profiles imported yet. Add one with /provider.</Text>
          : report.profiles.map(p => <ProfileBlock key={p.profile} now={now} profile={p} t={t} width={w} />)}
      </Box>
    </>
  ) : null

  return (
    <FullScreenCanvasShell keyboardHints={keyboardHints} t={t}>
      <SectionRuleHeader label="Usage" meta={status || 'session & provider limits'} t={t} width={innerWidth} />
      {fullHeight >= 24 ? <Box flexShrink={0} marginBottom={1} width="100%"><Text color={t.ds.secondary} wrap="truncate-end">This session, plan quotas, and 30-day model spend.</Text></Box> : null}
      {error ? <Box flexShrink={0} marginBottom={1} width="100%"><Text color={t.color.error} wrap="wrap">{error}</Text></Box> : null}
      {!report ? (
        <Box flexGrow={1} minHeight={0}>{loading && !error ? <Text color={t.ds.meta}>Loading session and provider usage…</Text> : null}</Box>
      ) : wide ? (
        <SplitPane
          left={<scrollbox {...scrollProps} ref={leftScroll}>{renderSummary(leftInnerWidth)}</scrollbox>}
          leftWidth={leftWidth}
          right={<scrollbox {...scrollProps} ref={rightScroll}><ModelSpendPane focused={focusPane === 'right'} models={report.models} t={t} width={rightInnerWidth} /></scrollbox>}
          t={t} wide
        />
      ) : (
        <scrollbox {...scrollProps} ref={leftScroll}>
          {renderSummary(innerWidth)}
          {report.models ? <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%"><ModelSpendPane models={report.models} t={t} width={innerWidth} /></Box> : null}
        </scrollbox>
      )}
    </FullScreenCanvasShell>
  )
}
