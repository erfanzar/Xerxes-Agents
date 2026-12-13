// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useStore } from '@nanostores/react'
import { useKeyboard, usePaste } from '@opentui/react'
import { memo, type MutableRefObject, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { $panelWidthDelta, adjustPanelWidth, PANEL_WIDTH_STEP } from '../app/panelSizeStore.js'
import { stateSkin } from '../domain/nocturne.js'
import { ESC_BACK_HINT, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { orderTerminals, TERMINAL_GROUP_LABEL, TERMINAL_GROUP_STATE, terminalGroup, terminalHeading } from '../lib/terminalGroups.js'
import { controlTerminal, inspectTerminal, listTerminals, terminalAge, terminalState, type TerminalInspection, type TerminalSummary } from '../lib/terminals.js'
import type { Theme } from '../theme.js'
import { TopIdentityBar } from './appChrome.js'
import { DialogEmpty } from './dialogChrome.js'
import { consumeKey, isPanelResizeKey, KeyboardHintFooter, useOverlayChrome, type KeyboardHintItem } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { GroupCaption } from './nocturne.js'
import { Box, Span, Text } from './primitives.js'
import { TerminalOutputPages } from './terminalOutputPages.js'

const LIST_POLL_MS = 1_200, OUTPUT_POLL_MS = 700, KILL_ARM_WINDOW_MS = 6_000, MAX_DRAFTS = 64
const inputDrafts = new Map<string, string>()
const KIND_LABEL: Record<TerminalSummary['kind'], string> = { background: 'bg', foreground: 'run', pty: 'pty' }
interface KillArm { at: number; force: boolean; terminalId: string }

const activeKillArm = (arm: null | KillArm, id: string | undefined, at: number): null | KillArm =>
  arm !== null && arm.terminalId === id && at - arm.at <= KILL_ARM_WINDOW_MS ? arm : null
const killPrompt = (label: string, force: boolean) => `${force ? 'force kill' : 'kill'} ${label}? ${force ? 'K' : 'k'} again to confirm · ${ESC_BACK_HINT}`
const terminalRowId = (id: string) => `terminal-row:${id}`
const stateColor = (e: TerminalSummary, t: Theme) => { const s = terminalState(e); return s === 'running' ? t.color.accent : s === 'failed' ? t.color.error : t.color.ok }
const stateGlyph = (e: TerminalSummary) => { const s = terminalState(e); return s === 'running' ? '●' : s === 'failed' ? '✗' : '✓' }
const fmtChars = (n: number) => (n < 1_000 ? `${n}` : n < 1_000_000 ? `${(n / 1_000).toFixed(n < 10_000 ? 1 : 0)}k` : `${(n / 1_000_000).toFixed(1)}M`)
const exitLabel = (e: TerminalSummary) => (e.running ? 'running' : e.exitCode === null ? 'ended' : `exit ${e.exitCode}`)

function stateBudget(entry: TerminalSummary, now: number) {
  const age = terminalAge(entry, now)
  if (entry.running) return { color: 'muted' as const, dim: true, text: `running · ${age}` }
  if (entry.exitCode === 0) return { color: 'ok' as const, dim: false, text: `exit 0 · ${age}` }
  return { color: 'error' as const, dim: false, text: `${entry.exitCode === null ? 'ended' : `exit ${entry.exitCode}`} · ${age}` }
}

export function TerminalPanelHotkey({ disabled, open, onToggle }: { disabled: boolean; open: boolean; onToggle: (open: boolean) => void }) {
  useKeyboard(e => { if (!disabled && e.name === 'f8') { consumeKey(e); onToggle(!open) } })
  return null
}

const TerminalRow = memo(function TerminalRow({ arm, entry, now, selected, t }: { arm: null | KillArm; entry: TerminalSummary; now: number; selected: boolean; t: Theme }) {
  const budget = stateBudget(entry, now)
  const bg = selected ? t.ds.selected : undefined
  const budgetColor = budget.color === 'muted' ? t.color.muted : budget.color === 'ok' ? t.color.ok : t.color.error
  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box backgroundColor={bg} flexDirection="row" flexShrink={0} id={terminalRowId(entry.id)} paddingX={1}>
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{selected ? '> ' : '  '}</Span>
            <Span color={stateColor(entry, t)}>{`${stateGlyph(entry)} `}</Span>
            <Span bold color={selected ? t.color.accent : t.ds.title}>{entry.label}</Span>
            {entry.command ? <Span color={t.ds.meta}>{`  ${entry.command}`}</Span> : null}
          </Text>
        </Box>
        <Box flexShrink={0}><Text color={budgetColor} dimColor={budget.dim}>{` ${budget.text}`}</Text></Box>
      </Box>
      {entry.pid || entry.cwd ? (
        <Box backgroundColor={bg} flexShrink={0} paddingLeft={5}>
          <Text color={t.ds.caption} wrap="truncate-end">{[entry.pid ? `pid ${entry.pid}` : '', entry.cwd].filter(Boolean).join(' · ')}</Text>
        </Box>
      ) : null}
      {arm ? <Box backgroundColor={bg} flexShrink={0} paddingLeft={3}><Text color={t.color.warn} wrap="truncate-end">{killPrompt(entry.label, arm.force)}</Text></Box> : null}
    </Box>
  )
})

function TerminalListView({ armedKill, captionWidth, entries, loading, now, scrollRef, selectedId, t }: {
  armedKill: null | KillArm; captionWidth: number; entries: readonly TerminalSummary[]; loading: boolean; now: number
  scrollRef: MutableRefObject<ScrollBoxRenderable | null>; selectedId: string | undefined; t: Theme
}) {
  const counts = useMemo(() => {
    const m = new Map<string, number>()
    for (const r of entries) { const g = terminalGroup(r); m.set(g, (m.get(g) ?? 0) + 1) }
    return m
  }, [entries])
  if (loading && !entries.length) return <Text color={t.color.muted}>reading terminals…</Text>
  if (!entries.length) return <DialogEmpty t={t} title="No terminals yet" description="Shell commands and background processes Xerxes starts appear here." symbol=">_" />
  return (
    <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
      <Box flexDirection="column" flexShrink={0}>
        {entries.map((entry, idx) => {
          const group = terminalGroup(entry)
          return (
            <Box flexDirection="column" flexShrink={0} key={entry.id}>
              {terminalHeading(entries, idx) ? <GroupCaption count={counts.get(group) ?? 0} label={TERMINAL_GROUP_LABEL[group]} t={t} tone={stateSkin(TERMINAL_GROUP_STATE[group], t.ds).dot} width={captionWidth} /> : null}
              <TerminalRow arm={activeKillArm(armedKill, entry.id, now)} entry={entry} now={now} selected={entry.id === selectedId} t={t} />
            </Box>
          )
        })}
      </Box>
    </scrollbox>
  )
}

function TerminalDetailView({ arm, detail, draft, now, outputRef, query, typing, t }: {
  arm: null | KillArm; detail: null | TerminalInspection; draft: string; now: number
  outputRef: MutableRefObject<ScrollBoxRenderable | null>; query: string; typing: boolean; t: Theme
}) {
  if (!detail) return <Text color={t.color.muted}>loading output…</Text>
  const q = query.toLowerCase()
  const lines = detail.output.replaceAll('\r\n', '\n').replaceAll('\r', '\n').split('\n')
    .map((text, i) => ({ text, number: i + 1 })).filter(l => !q || l.text.toLowerCase().includes(q))
  return (
    <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0}>
      <Box flexDirection="column" flexShrink={0} marginBottom={1}>
        <Box flexDirection="row" flexShrink={0}>
          <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={stateColor(detail, t)}>{`${stateGlyph(detail)} `}</Span>
              <Span bold color={t.color.text}>{detail.label}</Span>
              {detail.command && detail.command !== detail.label ? <Span color={t.color.muted}>{`  ${detail.command}`}</Span> : null}
            </Text>
          </Box>
          <Box flexShrink={0}><Text color={t.color.muted} dimColor>{` ${terminalAge(detail, now)}`}</Text></Box>
        </Box>
        <Text color={t.color.muted} dimColor wrap="truncate-end">{KIND_LABEL[detail.kind]} · {exitLabel(detail)} · {fmtChars(detail.outputChars)} chars{detail.pid ? ` · pid ${detail.pid}` : ''} · {detail.cwd}</Text>
      </Box>
      {arm ? <Text color={t.color.warn} wrap="truncate-end">{killPrompt(detail.label, arm.force)}</Text> : null}
      <Text color={t.color.muted} dimColor wrap="truncate-end">{query ? `OUTPUT — ${lines.length} matching lines in retained output` : `OUTPUT — ${detail.label} (mirror)`}</Text>
      <scrollbox ref={outputRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column" flexShrink={0}>
          {detail.outputTruncated ? <Text color={t.color.muted} dimColor>…earlier output dropped from the viewer's buffer…</Text> : null}
          {query && !lines.length ? <Text color={t.color.muted}>No matching lines in retained output</Text> : null}
          {lines.map((line, i) => <Text key={i} color={t.color.text} wrap="truncate-end">{query ? `${line.number}: ${line.text}` : line.text || ' '}</Text>)}
        </Box>
      </scrollbox>
      {typing ? <Box flexShrink={0} marginTop={1}><Text color={t.color.accent} wrap="truncate-end">stdin {'>'} {draft}▏</Text></Box> : null}
    </Box>
  )
}

const HINTS_SEARCH: readonly KeyboardHintItem[] = [{ key: 'Type', action: 'search' }, { key: 'Enter', action: 'apply' }]
const HINTS_TYPING: readonly KeyboardHintItem[] = [{ key: 'Type', action: 'to send' }, { key: 'Enter', action: 'submit' }]
const HINTS_DETAIL: readonly KeyboardHintItem[] = [
  { key: 'K', action: 'force ×2' }, { key: 'k', action: 'kill ×2' }, { key: 'c', action: 'interrupt' },
  { key: 'i', action: 'input' }, { key: 'v', action: 'pages' }, { key: '/', action: 'search' }, { key: '⌃b/⌃f', action: 'page' }
]
const HINTS_LIST: readonly KeyboardHintItem[] = [
  { key: 'K', action: 'force ×2' }, { key: 'k', action: 'kill ×2' }, { key: 'r', action: 'refresh' },
  { key: 'f', action: 'filter' }, { key: '↑↓', action: 'select' }, { key: 'Enter', action: 'open' }
]

export function TerminalPanelOverlay({ onClose, t }: { onClose: () => void; t: Theme }) {
  const gateway = useOptionalGateway()
  useStore($panelWidthDelta)
  const { canvasBg, cwdLabel, fullHeight, innerWidth, showIdentityBar } = useOverlayChrome(t, undefined, 12)
  const listRef = useRef<ScrollBoxRenderable | null>(null), outputRef = useRef<ScrollBoxRenderable | null>(null)
  const sending = useRef(false), mounted = useRef(true), followOutput = useRef(true)
  const [allEntries, setEntries] = useState<readonly TerminalSummary[]>([]), [loading, setLoading] = useState(true)
  const [selection, setSelection] = useState<string | undefined>(), [listRevision, setListRevision] = useState(0)
  const [listError, setListError] = useState(''), [outputError, setOutputError] = useState('')
  const [filter, setFilter] = useState<'all' | 'running' | 'finished'>('all'), [query, setQuery] = useState(''), [searching, setSearching] = useState(false)
  const [openId, setOpenId] = useState<null | string>(null), [pagedId, setPagedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<null | TerminalInspection>(null), [notice, setNotice] = useState<null | string>(null)
  const [armedKill, setArmedKill] = useState<null | KillArm>(null), [typing, setTyping] = useState(false), [draft, setDraft] = useState('')
  const [now, setNow] = useState(() => Date.now())

  const refreshList = useCallback(() => setListRevision(v => v + 1), [])
  const cycleFilter = () => { setFilter(v => (v === 'all' ? 'running' : v === 'running' ? 'finished' : 'all')); setArmedKill(null); setNotice(null) }
  const clearArm = () => { setArmedKill(null); setNotice(null) }
  const entries = allEntries.filter(e => filter === 'all' || (filter === 'running' ? e.running : !e.running))
  const selectedIndex = Math.max(0, entries.findIndex(e => e.id === selection)), selected = entries[selectedIndex], selectedId = selected?.id
  const page = Math.max(4, Math.floor(fullHeight * 0.6))

  const changeDraft = (update: (v: string) => string) => {
    setDraft(prev => {
      const next = update(prev)
      if (openId) {
        if (!inputDrafts.has(openId) && inputDrafts.size >= MAX_DRAFTS) { const oldest = inputDrafts.keys().next().value; if (oldest !== undefined) inputDrafts.delete(oldest) }
        inputDrafts.set(openId, next)
      }
      return next
    })
  }

  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  useEffect(() => { setSelection(selectedId) }, [selectedId])
  useEffect(() => { const timer = setInterval(() => setNow(Date.now()), 1_000); timer.unref?.(); return () => clearInterval(timer) }, [])

  useEffect(() => {
    if (!gateway) { setLoading(false); return }
    let current = true, timer: ReturnType<typeof setTimeout>
    const load = async () => {
      try { const next = await listTerminals(gateway.rpc); if (!current) return; setListError(''); setEntries(orderTerminals(next)) }
      catch (e) { if (current) setListError(`Terminal list: ${String(e)}`) }
      finally { if (current) { setLoading(false); timer = setTimeout(load, LIST_POLL_MS) } }
    }
    void load(); return () => { current = false; clearTimeout(timer) }
  }, [gateway, listRevision])

  useEffect(() => {
    if (!gateway || !openId) { setDetail(null); return }
    let current = true, timer: ReturnType<typeof setTimeout>
    setOutputError('')
    const load = async () => {
      try { const next = await inspectTerminal(gateway.rpc, openId); if (current) { setDetail(next); setOutputError(next ? '' : 'Terminal output unavailable') } }
      catch (e) { if (current) setOutputError(`Terminal output: ${String(e)}`) }
      finally { if (current) timer = setTimeout(load, OUTPUT_POLL_MS) }
    }
    void load(); return () => { current = false; clearTimeout(timer) }
  }, [gateway, openId])

  useEffect(() => { if (detail && followOutput.current) outputRef.current?.scrollTo(Number.MAX_SAFE_INTEGER) }, [detail])
  useEffect(() => {
    if (!selectedId || openId) return
    const target = terminalRowId(selectedId)
    listRef.current?.scrollChildIntoView(target)
    const settle = setTimeout(() => listRef.current?.scrollChildIntoView(target), 0)
    return () => clearTimeout(settle)
  }, [entries.length, openId, selectedId])

  const act = useCallback((action: 'interrupt' | 'kill', force = false) => {
    const target = openId ? detail : selected
    if (!gateway || !target) return
    if (!target.running) { setNotice('that terminal has already exited'); return }
    if (action === 'kill' && !target.canKill) { setNotice('this terminal cannot be killed from here'); return }
    if (action === 'interrupt' && !target.canInterrupt) { setNotice('only interactive sessions accept an interrupt'); return }
    setNotice(action === 'kill' ? (force ? 'sending SIGKILL…' : 'sending SIGTERM…') : 'sending Ctrl+C…')
    void controlTerminal(gateway.rpc, target.id, action, { force }).then(err => { setNotice(err ?? (action === 'kill' ? 'signal sent' : 'interrupt sent')); refreshList() })
  }, [detail, gateway, openId, refreshList, selected])

  const sendDraft = useCallback(() => {
    if (!gateway || !detail || sending.current) return
    sending.current = true; const targetId = detail.id; setNotice('sending input…'); followOutput.current = true
    void controlTerminal(gateway.rpc, targetId, 'write', { chars: `${draft}\n` }).then(err => {
      if (!err) inputDrafts.delete(targetId)
      if (!mounted.current) return
      setNotice(err ?? 'sent'); if (!err) { setDraft(''); setTyping(false) }
      sending.current = false
    })
  }, [detail, draft, gateway])

  useKeyboard(e => {
    if (pagedId || e.eventType === 'release') return
    const name = e.name?.toLowerCase() ?? '', seq = e.sequence ?? '', plain = !e.ctrl && !e.meta
    if (!typing && !searching && openId && seq === 'v') { consumeKey(e); setPagedId(openId); return }
    if (searching) {
      consumeKey(e)
      if (name === 'escape') { setSearching(false); setQuery(''); followOutput.current = true }
      else if (isAcceptKey(e)) setSearching(false)
      else if (name === 'backspace') setQuery(v => v.slice(0, -1))
      else if (seq && plain && seq.length === 1 && seq >= ' ') setQuery(v => (v + seq).slice(0, 256))
      return
    }
    if (!typing && openId && seq === '/') { consumeKey(e); setSearching(true); clearArm(); followOutput.current = false; outputRef.current?.scrollTo(0); return }
    if (!typing && !openId && seq === 'f' && plain) { consumeKey(e); cycleFilter(); return }
    if (typing) {
      consumeKey(e); if (sending.current) return
      if (name === 'escape') setTyping(false)
      else if (isAcceptKey(e)) sendDraft()
      else if (name === 'backspace') changeDraft(v => v.slice(0, -1))
      else if (seq && plain && seq.length === 1 && seq >= ' ') changeDraft(v => v + seq)
      return
    }
    if (isPanelResizeKey(e)) { consumeKey(e); adjustPanelWidth(e.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP); return }
    if (name === 'escape' || name === 'f8' || (seq === 'q' && plain)) {
      consumeKey(e)
      if (armedKill) { clearArm(); return }
      if (openId && query) { setQuery(''); followOutput.current = true; return }
      if (openId) { setOpenId(null); setNotice(null); followOutput.current = true } else onClose()
      return
    }
    if (isAcceptKey(e) || name === 'right') {
      consumeKey(e)
      if (!openId && selected) { setOpenId(selected.id); setQuery(''); setDetail(null); clearArm(); followOutput.current = true }
      return
    }
    if (name === 'left' && openId) { consumeKey(e); setOpenId(null); clearArm(); return }
    if ((seq === 'k' && plain) || seq === 'K') {
      consumeKey(e); const target = openId ? detail : selected, force = seq === 'K'
      if (!target) return
      if (!target.running) { setArmedKill(null); setNotice('that terminal has already exited'); return }
      if (!target.canKill) { setArmedKill(null); setNotice('this terminal cannot be killed from here'); return }
      const at = Date.now(), armed = activeKillArm(armedKill, target.id, at)
      if (!armed || armed.force !== force) { setArmedKill({ at, force, terminalId: target.id }); setNotice(killPrompt(target.label, force)); return }
      setArmedKill(null); act('kill', force); return
    }
    if (seq === 'c' && plain) { consumeKey(e); act('interrupt'); return }
    if (seq === 'i' && plain) {
      consumeKey(e)
      if (!openId || !detail) setNotice('open a terminal first (Enter)')
      else if (!detail.canWrite) setNotice('only interactive PTY sessions accept input')
      else { setTyping(true); setDraft(inputDrafts.get(detail.id) ?? '') }
      return
    }
    if (seq === 'r' && plain) { consumeKey(e); refreshList(); return }
    const scroller = openId ? outputRef : listRef
    if (name === 'up' || name === 'down') {
      consumeKey(e)
      if (openId) { followOutput.current = false; scroller.current?.scrollBy(name === 'up' ? -1 : 1) }
      else { clearArm(); setSelection(entries[Math.max(0, Math.min(entries.length - 1, selectedIndex + (name === 'up' ? -1 : 1)))]?.id) }
    } else if (isPageUpKey(e) || isPageDownKey(e)) {
      consumeKey(e); if (openId) followOutput.current = false; scroller.current?.scrollBy(isPageUpKey(e) ? -page : page)
    } else if (name === 'home' || name === 'end') {
      consumeKey(e)
      if (openId) followOutput.current = name === 'end'
      else { clearArm(); setSelection(name === 'home' ? entries[0]?.id : entries.at(-1)?.id) }
      scroller.current?.scrollTo(name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    }
  })

  usePaste(e => {
    if (searching) { consumeKey(e); setQuery(v => (v + new TextDecoder().decode(e.bytes).replace(/[\r\n]/g, ' ')).slice(0, 256)); return }
    if (!typing) return
    consumeKey(e); if (!sending.current) changeDraft(v => v + new TextDecoder().decode(e.bytes))
  })

  const liveCount = allEntries.filter(e => e.running).length
  const headerMeta = openId ? (detail ? (detail.running ? 'running' : 'ended') : 'loading…') : (loading || listError || !gateway ? 'read-only mirror' : `${allEntries.length} tracked · ${liveCount} running · read-only mirror`)
  const message = notice || (openId ? outputError : listError)

  return (
    <box backgroundColor={canvasBg} flexDirection="column" height="100%" left={0} position="absolute" top={0} width="100%" zIndex={186}>
      {showIdentityBar ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingBottom={fullHeight >= 24 ? 1 : 0} paddingX={2} paddingTop={fullHeight >= 24 ? 1 : 0} width="100%">
        {pagedId ? <TerminalOutputPages t={t} terminalId={pagedId} onClose={() => setPagedId(null)} /> : <>
          <SectionRuleHeader label={openId ? 'Terminal' : 'Terminals'} meta={headerMeta} t={t} width={innerWidth} />
          {gateway ? null : <Text color={t.color.warn}>not connected to a daemon — nothing to inspect</Text>}
          {!openId && gateway && !loading && !listError ? <Box flexShrink={0} marginBottom={fullHeight >= 24 ? 1 : 0} onClick={cycleFilter}><Text color={t.ds.secondary} wrap="truncate-end">Filter: {filter} · {entries.length} shown</Text></Box> : null}
          {openId && (searching || query) ? <Text color={t.color.accent} wrap="wrap">Search: {'>'} {query}{searching ? '▎' : ` · ${ESC_BACK_HINT}`}</Text> : null}
          {!gateway || (openId ? outputError && !detail : listError && !entries.length) ? null
            : openId ? <TerminalDetailView arm={activeKillArm(armedKill, detail?.id, now)} detail={detail} draft={draft} now={now} outputRef={outputRef} query={query} t={t} typing={typing} />
            : !entries.length && allEntries.length > 0 ? <Text color={t.color.muted}>No {filter} terminals</Text>
            : <TerminalListView armedKill={armedKill} captionWidth={innerWidth} entries={entries} loading={loading} now={now} scrollRef={listRef} selectedId={selected?.id} t={t} />}
          {message ? <Box flexShrink={0} marginTop={1}><Text color={t.color.warn} wrap="truncate-end">{message}</Text></Box> : null}
          <Box {...(fullHeight > 14 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})} flexShrink={0} marginTop={message || fullHeight <= 16 ? 0 : 1} width="100%">
            <KeyboardHintFooter optional={searching ? HINTS_SEARCH : typing ? HINTS_TYPING : openId ? HINTS_DETAIL : HINTS_LIST} pinned={[{ key: 'Esc', action: openId || armedKill ? 'back' : 'close' }]} t={t} width={innerWidth} />
          </Box>
        </>}
      </Box>
    </box>
  )
}
