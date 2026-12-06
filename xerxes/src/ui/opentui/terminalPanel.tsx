// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { DialogEmpty } from './dialogChrome.js'
import { TerminalOutputPages } from './terminalOutputPages.js'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useStore } from '@nanostores/react'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useOptionalGateway } from '../app/gatewayContext.js'
import {
  $panelWidthDelta,
  adjustPanelWidth,
  PANEL_WIDTH_STEP
} from '../app/panelSizeStore.js'
import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'

import {
  orderTerminals,
  TERMINAL_GROUP_LABEL,
  TERMINAL_GROUP_STATE,
  terminalGroup,
  terminalHeading
} from '../lib/terminalGroups.js'
import { stateSkin } from '../domain/nocturne.js'

import {
  controlTerminal,
  inspectTerminal,
  listTerminals,
  terminalAge,
  terminalState,
  type TerminalInspection,
  type TerminalSummary
} from '../lib/terminals.js'
import type { Theme } from '../theme.js'

import { TopIdentityBar } from './appChrome.js'
import { isPanelResizeKey, KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { ESC_BACK_HINT, isAcceptKey } from '../lib/keyHints.js'

import { GroupCaption } from './nocturne.js'
import { Box, Span, Text } from './primitives.js'

/**
 * F8 terminal viewer: every shell Xerxes is driving — background commands,
 * foreground `exec_command` runs, and persistent PTY sessions — with a live
 * output tail per terminal.
 *
 * The list/detail split mirrors the agents panel on purpose: Enter drills in,
 * Esc comes back out, Esc again closes. Watching is read-only by construction;
 * the daemon mirrors output rather than draining the buffer the model reads,
 * so having this open cannot change what the agent sees.
 *
 * Destructive keys are two-step per mockup 06: the first `k`/`K` arms the
 * kill with an inline confirm on that row, the repeat press executes it
 * (`k` → SIGTERM, `K` → SIGKILL for the rare force case), and Esc or moving
 * the selection steps back cleanly.
 */

type KeyEvent = Parameters<Parameters<typeof useKeyboard>[0]>[0]

/** Poll cadences. Fast enough to read as live, slow enough to stay cheap. */
const LIST_POLL_MS = 1_200
const OUTPUT_POLL_MS = 700
const inputDrafts = new Map<string, string>()

/**
 * Mockup 06: destructive keys are two-step. The first press arms the kill and
 * shows the inline confirm on that row; the repeat inside this window
 * executes it. The window keeps a stray arm from lurking invisibly behind
 * scrolling output — forget it and it simply expires.
 */
const KILL_ARM_WINDOW_MS = 6_000

/** An armed destructive action waiting for its confirming repeat press. */
interface KillArm {
  at: number
  force: boolean
  terminalId: string
}

/** The arm still valid for `terminalId` at instant `at`, or null once stale. */
const activeKillArm = (
  arm: null | KillArm,
  terminalId: string | undefined,
  at: number
): null | KillArm =>
  arm !== null && arm.terminalId === terminalId && at - arm.at <= KILL_ARM_WINDOW_MS ? arm : null

/** The shared wording for the row hint, the detail hint and the notice. */
const killPrompt = (label: string, force: boolean): string =>
  `${force ? 'force kill' : 'kill'} ${label}? ${force ? 'K' : 'k'} again to confirm · ${ESC_BACK_HINT}`

const consumeKey = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

/** Addressable row id, so a selection moved below the fold can be scrolled to. */
const terminalRowId = (terminalId: string): string => `terminal-row:${terminalId}`

export function TerminalPanelHotkey({
  disabled,
  open,
  onToggle
}: {
  disabled: boolean
  open: boolean
  onToggle: (open: boolean) => void
}) {
  useKeyboard(event => {
    if (disabled || event.name !== 'f8') return
    consumeKey(event)
    onToggle(!open)
  })

  return null
}

const KIND_LABEL: Record<TerminalSummary['kind'], string> = {
  background: 'bg',
  foreground: 'run',
  pty: 'pty'
}

function stateColor(entry: TerminalSummary, t: Theme): string {
  const state = terminalState(entry)
  if (state === 'running') return t.color.accent
  return state === 'failed' ? t.color.error : t.color.ok
}

function stateGlyph(entry: TerminalSummary): string {
  const state = terminalState(entry)
  return state === 'running' ? '●' : state === 'failed' ? '✗' : '✓'
}

/** "1.2k" / "3.4M" so a chatty build does not push the row's columns around. */
function fmtChars(count: number): string {
  if (count < 1_000) return `${count}`
  if (count < 1_000_000) return `${(count / 1_000).toFixed(count < 10_000 ? 1 : 0)}k`
  return `${(count / 1_000_000).toFixed(1)}M`
}

function exitLabel(entry: TerminalSummary): string {
  if (entry.running) return 'running'
  return entry.exitCode === null ? 'ended' : `exit ${entry.exitCode}`
}

/** Right-aligned state budget for the row: what it did and how long ago. */
function stateBudget(entry: TerminalSummary, now: number): { color: string; dim: boolean; text: string } {
  const age = terminalAge(entry, now)

  if (entry.running) {
    return { color: 'muted', dim: true, text: `running · ${age}` }
  }

  if (entry.exitCode === 0) {
    // No tick here: the row's state glyph is already a ✓, and printing a
    // second one rendered as `✓ session 4a91 … ✓ exit 0 · 10s`. One mark per
    // fact — the glyph says it succeeded, the budget says what it cost.
    return { color: 'ok', dim: false, text: `exit 0 · ${age}` }
  }

  return {
    color: 'error',
    dim: false,
    text: `${entry.exitCode === null ? 'ended' : `exit ${entry.exitCode}`} · ${age}`
  }
}

function TerminalRow({
  arm,
  entry,
  now,
  selected,
  t
}: {
  arm: null | KillArm
  entry: TerminalSummary
  now: number
  selected: boolean
  t: Theme
}) {
  const color = stateColor(entry, t)
  const budget = stateBudget(entry, now)
  const budgetColor = budget.color === 'muted' ? t.color.muted : budget.color === 'ok' ? t.color.ok : t.color.error

  return (
    <Box flexDirection="column" flexShrink={0}>
      <Box
        backgroundColor={selected ? t.ds.selected : undefined}
        flexDirection="row"
        flexShrink={0}
        id={terminalRowId(entry.id)}
        paddingX={1}
      >
        {/* Cursor, dot, owner, command — with the state budget hanging off the right
            edge instead of eating a second line. Every row names its owner:
            a shell nobody claims is a bug in the product, not a row in the
            list. */}
        <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <Text wrap="truncate-end">
            <Span color={t.color.accent}>{selected ? '> ' : '  '}</Span>
            <Span color={color}>{`${stateGlyph(entry)} `}</Span>
            <Span bold color={selected ? t.color.accent : t.ds.title}>
              {entry.label}
            </Span>
            {entry.command ? <Span color={t.ds.meta}>{`  ${entry.command}`}</Span> : null}
          </Text>
        </Box>
        <Box flexShrink={0}>
          <Text color={budgetColor} dimColor={budget.dim}>
            {` ${budget.text}`}
          </Text>
        </Box>
      </Box>
      {/* pid and cwd: the two facts that let you go find this shell yourself
          when the panel is not enough. */}
      {entry.pid || entry.cwd ? (
        <Box backgroundColor={selected ? t.ds.selected : undefined} flexShrink={0} paddingLeft={5}>
          <Text color={t.ds.caption} wrap="truncate-end">
            {[entry.pid ? `pid ${entry.pid}` : '', entry.cwd].filter(Boolean).join(' · ')}
          </Text>
        </Box>
      ) : null}
      {/* Armed destructive action: the mockup's two-step confirm lives on the
          row itself, warn-colored, until the repeat press or Esc resolves it. */}
      {arm ? (
        <Box backgroundColor={selected ? t.ds.selected : undefined} flexShrink={0} paddingLeft={3}>
          <Text color={t.color.warn} wrap="truncate-end">
            {killPrompt(entry.label, arm.force)}
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

function TerminalListView({
  armedKill,
  captionWidth,
  entries,
  loading,
  now,
  scrollRef,
  selectedId,
  t
}: {
  armedKill: null | KillArm
  /** Columns a group caption's rule may run to. */
  captionWidth: number
  entries: readonly TerminalSummary[]
  loading: boolean
  now: number
  scrollRef: React.MutableRefObject<ScrollBoxRenderable | null>
  selectedId: string | undefined
  t: Theme
}) {
  if (loading && !entries.length) {
    return <Text color={t.color.muted}>reading terminals…</Text>
  }

  if (!entries.length) {
    return (
      <DialogEmpty t={t} title="No terminals yet" description="Shell commands and background processes Xerxes starts appear here." symbol=">_" />
    )
  }

  return (
    <scrollbox ref={scrollRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
      <Box flexDirection="column" flexShrink={0}>
        {entries.map((entry, index) => {
          const heading = terminalHeading(entries, index)

          return (
            <Box flexDirection="column" flexShrink={0} key={entry.id}>
              {heading ? (
                <GroupCaption
                  count={entries.filter(row => terminalGroup(row) === terminalGroup(entry)).length}
                  label={TERMINAL_GROUP_LABEL[terminalGroup(entry)]}
                  t={t}
                  tone={stateSkin(TERMINAL_GROUP_STATE[terminalGroup(entry)], t.ds).dot}
                  width={captionWidth}
                />
              ) : null}
              <TerminalRow
                arm={activeKillArm(armedKill, entry.id, now)}
                entry={entry}
                now={now}
                selected={entry.id === selectedId}
                t={t}
              />
            </Box>
          )
        })}
      </Box>
    </scrollbox>
  )
}

function TerminalDetailView({
  arm,
  detail,
  draft,
  now,
  outputRef,
  query,
  typing,
  t
}: {
  arm: null | KillArm
  detail: null | TerminalInspection
  draft: string
  now: number
  outputRef: React.MutableRefObject<ScrollBoxRenderable | null>
  query: string
  typing: boolean
  t: Theme
}) {
  if (!detail) {
    return <Text color={t.color.muted}>loading output…</Text>
  }

  const allLines = detail.output.replaceAll('\r\n', '\n').replaceAll('\r', '\n').split('\n')
  const lines = allLines.map((text, index) => ({ text, number: index + 1 })).filter(line => !query || line.text.toLowerCase().includes(query.toLowerCase()))

  return (
    <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0}>
      {/* Detail head: dot + bold command, meta under it — the mirror note
          captions the output pane, per the mockup. */}
      <Box flexDirection="column" flexShrink={0} marginBottom={1}>
        <Box flexDirection="row" flexShrink={0}>
          <Box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end">
              <Span color={stateColor(detail, t)}>{`${stateGlyph(detail)} `}</Span>
              <Span bold color={t.color.text}>
                {detail.label}
              </Span>
              {detail.command && detail.command !== detail.label ? (
                <Span color={t.color.muted}>{`  ${detail.command}`}</Span>
              ) : null}
            </Text>
          </Box>
          <Box flexShrink={0}>
            <Text color={t.color.muted} dimColor>
              {` ${terminalAge(detail, now)}`}
            </Text>
          </Box>
        </Box>
        <Text color={t.color.muted} dimColor wrap="truncate-end">
          {KIND_LABEL[detail.kind]} · {exitLabel(detail)} · {fmtChars(detail.outputChars)} chars
          {detail.pid ? ` · pid ${detail.pid}` : ''} · {detail.cwd}
        </Text>
      </Box>
      {arm ? (
        <Text color={t.color.warn} wrap="truncate-end">
          {killPrompt(detail.label, arm.force)}
        </Text>
      ) : null}
      <Text color={t.color.muted} dimColor wrap="truncate-end">
        {query ? `OUTPUT — ${lines.length} matching lines in retained output` : `OUTPUT — ${detail.label} (mirror)`}
      </Text>
      <scrollbox ref={outputRef} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <Box flexDirection="column" flexShrink={0}>
          {detail.outputTruncated ? (
            <Text color={t.color.muted} dimColor>
              …earlier output dropped from the viewer's buffer…
            </Text>
          ) : null}
          {query && !lines.length ? <Text color={t.color.muted}>No matching lines in retained output</Text> : null}
          {lines.map((line, index) => (
            <Text key={index} color={t.color.text} wrap="truncate-end">
              {query ? `${line.number}: ${line.text}` : line.text || ' '}
            </Text>
          ))}
        </Box>
      </scrollbox>
      {typing ? (
        <Box flexShrink={0} marginTop={1}>
          <Text color={t.color.accent} wrap="truncate-end">
            stdin {'>'} {draft}▏
          </Text>
        </Box>
      ) : null}
    </Box>
  )
}

export function TerminalPanelOverlay({ onClose, t }: { onClose: () => void; t: Theme }) {
  const gateway = useOptionalGateway()
  const listRef = useRef<ScrollBoxRenderable | null>(null)
  const outputRef = useRef<ScrollBoxRenderable | null>(null)
  const { height, width } = useTerminalDimensions()
  const uiState = useStore($uiState)
  useStore($panelWidthDelta)
  const fullWidth = Math.max(20, Math.floor(width))
  const fullHeight = Math.max(12, Math.floor(height))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))
  const [allEntries, setEntries] = useState<readonly TerminalSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [selection, setSelection] = useState<string | undefined>()
  const [listError, setListError] = useState('')
  const [outputError, setOutputError] = useState('')
  const [listRevision, setListRevision] = useState(0)
  const refreshList = useCallback(() => setListRevision(value => value + 1), [])
  const [filter, setFilter] = useState<'all' | 'running' | 'finished'>('all')
  const [query, setQuery] = useState('')
  const [searching, setSearching] = useState(false)
  const entries = allEntries.filter(entry => filter === 'all' || (filter === 'running' ? entry.running : !entry.running))
  const [openId, setOpenId] = useState<null | string>(null)
  const [pagedId, setPagedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<null | TerminalInspection>(null)
  const [notice, setNotice] = useState<null | string>(null)
  // Two-step destructive keys (mockup 06): the kill is armed by the first
  // press and only the confirming repeat sends the signal.
  const [armedKill, setArmedKill] = useState<null | KillArm>(null)
  const page = Math.max(4, Math.floor(fullHeight * 0.6))
  const [typing, setTyping] = useState(false)
  const [draft, setDraft] = useState('')
  const sending = useRef(false)
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  const changeDraft = (update: (value: string) => string) => {
    setDraft(value => {
      const next = update(value)
      if (openId) inputDrafts.set(openId, next)
      return next
    })
  }
  const [now, setNow] = useState(() => Date.now())
  // Pinned to the newest output by default, like `tail -f`. Any manual scroll
  // releases the pin, so reading back through a build log is not fought by the
  // next poll yanking the viewport to the bottom again.
  const followOutput = useRef(true)

  const selectedIndex = Math.max(0, entries.findIndex(entry => entry.id === selection))
  const selected = entries[selectedIndex]
  const selectedId = selected?.id
  useEffect(() => { setSelection(selectedId) }, [selectedId])

  useEffect(() => {
    if (!gateway) {
      setLoading(false)
      return
    }
    let current = true
    let timer: ReturnType<typeof setTimeout>
    const load = async () => {
      try {
        const next = await listTerminals(gateway.rpc)
        if (!current) return
        setListError('')
        setEntries(orderTerminals(next))
      } catch (error) { if (current) setListError(`Terminal list: ${String(error)}`) }
      finally { if (current) { setLoading(false); timer = setTimeout(load, LIST_POLL_MS) } }
    }
    void load()
    return () => { current = false; clearTimeout(timer) }
  }, [gateway, listRevision])

  // A running terminal needs a clock of its own: nothing else re-renders while
  // a build sits quiet, and a frozen "12s" next to a spinner reads as a hang.
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1_000)
    return () => clearInterval(timer)
  }, [])

  useEffect(() => {
    if (!gateway || !openId) {
      setDetail(null)
      return
    }
    let current = true
    let timer: ReturnType<typeof setTimeout>
    setOutputError('')
    const load = async () => {
      try {
        const next = await inspectTerminal(gateway.rpc, openId)
        if (current) { setDetail(next); setOutputError(next ? '' : 'Terminal output unavailable') }
      } catch (error) { if (current) setOutputError(`Terminal output: ${String(error)}`) }
      finally { if (current) timer = setTimeout(load, OUTPUT_POLL_MS) }
    }
    void load()
    return () => { current = false; clearTimeout(timer) }
  }, [gateway, openId])

  useEffect(() => {
    if (detail && followOutput.current) outputRef.current?.scrollTo(Number.MAX_SAFE_INTEGER)
  }, [detail])

  // Keep the selected row on screen. Attempted twice because on the commit that
  // first mounts a row Yoga has not positioned it yet, so the immediate call
  // computes a zero delta and does nothing.
  useEffect(() => {
    if (!selectedId || openId) return
    const target = terminalRowId(selectedId)
    listRef.current?.scrollChildIntoView(target)
    const settle = setTimeout(() => listRef.current?.scrollChildIntoView(target), 0)
    return () => clearTimeout(settle)
  }, [entries.length, openId, selectedId])

  const act = useCallback(
    (action: 'interrupt' | 'kill', force = false) => {
      const target = openId ? detail : selected
      if (!gateway || !target) return
      if (!target.running) {
        setNotice('that terminal has already exited')
        return
      }
      if (action === 'kill' && !target.canKill) {
        setNotice('this terminal cannot be killed from here')
        return
      }
      if (action === 'interrupt' && !target.canInterrupt) {
        setNotice('only interactive sessions accept an interrupt')
        return
      }
      setNotice(action === 'kill' ? (force ? 'sending SIGKILL…' : 'sending SIGTERM…') : 'sending Ctrl+C…')
      void controlTerminal(gateway.rpc, target.id, action, { force }).then(error => {
        setNotice(error ?? (action === 'kill' ? 'signal sent' : 'interrupt sent'))
        refreshList()
      })
    },
    [detail, gateway, openId, refreshList, selected]
  )

  const sendDraft = useCallback(() => {
    if (!gateway || !detail || sending.current) return
    sending.current = true
    const chars = `${draft}\n`
    const targetId = detail.id
    setNotice('sending input…')
    followOutput.current = true
    void controlTerminal(gateway.rpc, detail.id, 'write', { chars }).then(error => {
      if (!error) inputDrafts.delete(targetId)
      if (!mounted.current) return
      setNotice(error ?? 'sent')
      if (!error) { setDraft(''); setTyping(false) }
      sending.current = false
    })
  }, [detail, draft, gateway])

  useKeyboard(event => {
    if (pagedId) return
    const name = event.name?.toLowerCase() ?? ''
    const sequence = event.sequence ?? ''

    if (event.eventType === 'release') return
    if (!typing && !searching && openId && sequence === 'v') { consumeKey(event); setPagedId(openId); return }
    if (searching) {
      consumeKey(event)
      if (name === 'escape') { setSearching(false); setQuery(''); followOutput.current = true }
      else if (isAcceptKey(event)) setSearching(false)
      else if (name === 'backspace') setQuery(value => value.slice(0, -1))
      else if (sequence && !event.ctrl && !event.meta && sequence.length === 1 && sequence >= ' ') setQuery(value => (value + sequence).slice(0, 256))
      return
    }
    if (!typing && openId && sequence === '/') {
      consumeKey(event); setSearching(true); setArmedKill(null); setNotice(null)
      followOutput.current = false; outputRef.current?.scrollTo(0)
      return
    }
    if (!typing && !openId && sequence === 'f' && !event.ctrl && !event.meta) {
      consumeKey(event); setFilter(value => value === 'all' ? 'running' : value === 'running' ? 'finished' : 'all')
      setArmedKill(null); setNotice(null)
      return
    }

    // Typing into a live shell owns the keyboard: every printable key is input,
    // and only Esc and Enter mean anything to the panel.
    if (typing) {
      consumeKey(event)
      if (sending.current) return
      if (name === 'escape') {
        setTyping(false)
      } else if (isAcceptKey(event)) {
        sendDraft()
      } else if (name === 'backspace') {
        changeDraft(current => current.slice(0, -1))
      } else if (sequence && sequence.length === 1 && sequence >= ' ' && !event.ctrl && !event.meta) {
        changeDraft(current => current + sequence)
      }
      return
    }

    if (isPanelResizeKey(event)) {
      consumeKey(event)
      adjustPanelWidth(event.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP)
      return
    }

    if (name === 'escape' || name === 'f8' || (sequence === 'q' && !event.ctrl && !event.meta)) {
      consumeKey(event)
      // An armed kill is cancelled by the first Esc; only then does Esc back
      // out a level. Cancelling must never take the panel down with it.
      if (armedKill) {
        setArmedKill(null)
        setNotice(null)
        return
      }
      // Esc backs out one level before it closes: the detail view is a place
      // you can be, not a modal on top of the panel.
      if (openId && query) { setQuery(''); followOutput.current = true; return }
      if (openId) {
        setOpenId(null)
        setNotice(null)
        followOutput.current = true
      } else {
        onClose()
      }
      return
    }

    if (isAcceptKey(event) || name === 'right') {
      consumeKey(event)
      if (!openId && selected) {
        setOpenId(selected.id)
        setQuery('')
        setDetail(null)
        setNotice(null)
        setArmedKill(null)
        followOutput.current = true
      }
      return
    }

    if (name === 'left' && openId) {
      consumeKey(event)
      setOpenId(null)
      setNotice(null)
      setArmedKill(null)
      return
    }

    // Mockup 06: "destructive keys are two-step; K exists for the rare force
    // case." Both k and K arm on the first press and execute on the repeat —
    // force is a different signal, not a different level of caution. Any other
    // interaction (Esc, moving selection, opening another terminal) disarms.
    if ((sequence === 'k' && !event.ctrl && !event.meta) || sequence === 'K') {
      consumeKey(event)
      const target = openId ? detail : selected
      const force = sequence === 'K'

      if (!target) return

      if (!target.running) {
        setArmedKill(null)
        setNotice('that terminal has already exited')
        return
      }

      if (!target.canKill) {
        setArmedKill(null)
        setNotice('this terminal cannot be killed from here')
        return
      }

      const at = Date.now()
      const armed =
        armedKill !== null && armedKill.terminalId === target.id && at - armedKill.at <= KILL_ARM_WINDOW_MS
          ? armedKill
          : null

      if (!armed || armed.force !== force) {
        setArmedKill({ at, force, terminalId: target.id })
        setNotice(killPrompt(target.label, force))
        return
      }

      setArmedKill(null)
      act('kill', force)
      return
    }

    if (sequence === 'c' && !event.ctrl && !event.meta) {
      consumeKey(event)
      act('interrupt')
      return
    }

    if (sequence === 'i' && !event.ctrl && !event.meta) {
      consumeKey(event)
      if (!openId || !detail) {
        setNotice('open a terminal first (Enter)')
      } else if (!detail.canWrite) {
        setNotice('only interactive PTY sessions accept input')
      } else {
        setTyping(true)
        setDraft(inputDrafts.get(detail.id) ?? '')
      }
      return
    }

    if (sequence === 'r' && !event.ctrl && !event.meta) {
      consumeKey(event)
      refreshList()
      return
    }

    const scroller = openId ? outputRef : listRef
    if (name === 'up' || name === 'down') {
      consumeKey(event)
      if (openId) {
        followOutput.current = false
        scroller.current?.scrollBy(name === 'up' ? -1 : 1)
      } else {
        // Moving the selection abandons any armed kill along with its
        // now-stale confirm notice.
        setArmedKill(null)
        setNotice(null)
        setSelection(entries[Math.max(0, Math.min(entries.length - 1, selectedIndex + (name === 'up' ? -1 : 1)))]?.id)
      }
    } else if (isPageUpKey(event) || isPageDownKey(event)) {
      consumeKey(event)
      if (openId) followOutput.current = false
      scroller.current?.scrollBy(isPageUpKey(event) ? -page : page)
    } else if (name === 'home') {
      consumeKey(event)
      if (openId) followOutput.current = false
      else {
        setArmedKill(null)
        setNotice(null)
        setSelection(entries[0]?.id)
      }
      scroller.current?.scrollTo(0)
    } else if (name === 'end') {
      consumeKey(event)
      if (openId) followOutput.current = true
      else {
        setArmedKill(null)
        setNotice(null)
        setSelection(entries.at(-1)?.id)
      }
      scroller.current?.scrollTo(Number.MAX_SAFE_INTEGER)
    }
  })

  usePaste(event => {
    if (searching) {
      event.preventDefault(); event.stopPropagation()
      setQuery(value => (value + new TextDecoder().decode(event.bytes).replace(/[\r\n]/g, ' ')).slice(0, 256))
      return
    }
    if (!typing) {
      return
    }

    event.preventDefault()
    event.stopPropagation()
    if (!sending.current) changeDraft(current => current + new TextDecoder().decode(event.bytes))
  })

  const liveCount = allEntries.filter(entry => entry.running).length
  const title = openId ? 'Terminal' : 'Terminals'
  const headerMeta = openId
    ? detail
      ? detail.running ? 'running' : 'ended'
      : 'loading…'
    : loading || listError || !gateway
      ? 'read-only mirror'
      : `${allEntries.length} tracked · ${liveCount} running · read-only mirror`
  const message = notice || (openId ? outputError : listError)

  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      position="absolute"
      top={0}
      width="100%"
      zIndex={186}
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
        {pagedId ? <TerminalOutputPages t={t} terminalId={pagedId} onClose={() => setPagedId(null)} /> : <>
        <SectionRuleHeader label={title} meta={headerMeta} t={t} width={innerWidth} />
        {gateway ? null : (
          <Text color={t.color.warn}>not connected to a daemon — nothing to inspect</Text>
        )}
        {!openId && gateway && !loading && !listError ? (
          <Box
            flexShrink={0}
            marginBottom={fullHeight >= 24 ? 1 : 0}
            onClick={() => {
              setFilter(value => value === 'all' ? 'running' : value === 'running' ? 'finished' : 'all')
              setArmedKill(null)
              setNotice(null)
            }}
          >
            <Text color={t.ds.secondary} wrap="truncate-end">Filter: {filter} · {entries.length} shown</Text>
          </Box>
        ) : null}
        {openId && (searching || query) ? <Text color={t.color.accent} wrap="wrap">Search: {'>'} {query}{searching ? '▎' : ` · ${ESC_BACK_HINT}`}</Text> : null}
        {!gateway || (openId ? outputError && !detail : listError && !entries.length) ? null : openId ? (
          <TerminalDetailView
            arm={activeKillArm(armedKill, detail?.id, now)}
            detail={detail}
            draft={draft}
            now={now}
            outputRef={outputRef}
            query={query}
            t={t}
            typing={typing}
          />
        ) : !entries.length && allEntries.length > 0 ? (
          <Text color={t.color.muted}>No {filter} terminals</Text>
        ) : (
          <TerminalListView
            armedKill={armedKill}
            captionWidth={innerWidth}
            entries={entries}
            loading={loading}
            now={now}
            scrollRef={listRef}
            selectedId={selected?.id}
            t={t}
          />
        )}
        {message ? (
          <Box flexShrink={0} marginTop={1}>
            <Text color={t.color.warn} wrap="truncate-end">
              {message}
            </Text>
          </Box>
        ) : null}
        <Box
          {...(fullHeight > 14 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          marginTop={message || fullHeight <= 16 ? 0 : 1}
          width="100%"
        >
          <KeyboardHintFooter
            optional={
              searching
                ? [{ key: 'Type', action: 'search' }, { key: 'Enter', action: 'apply' }]
                : typing
                  ? [{ key: 'Type', action: 'to send' }, { key: 'Enter', action: 'submit' }]
                  : openId
                    ? [
                        { key: 'K', action: 'force ×2' },
                        { key: 'k', action: 'kill ×2' },
                        { key: 'c', action: 'interrupt' },
                        { key: 'i', action: 'input' },
                        { key: 'v', action: 'pages' },
                        { key: '/', action: 'search' },
                        { key: '⌃b/⌃f', action: 'page' }
                      ]
                    : [
                        { key: 'K', action: 'force ×2' },
                        { key: 'k', action: 'kill ×2' },
                        { key: 'r', action: 'refresh' },
                        { key: 'f', action: 'filter' },
                        { key: '↑↓', action: 'select' },
                        { key: 'Enter', action: 'open' }
                      ]
            }
            pinned={[{ key: 'Esc', action: openId || armedKill ? 'back' : 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
        </>}
      </Box>
    </box>
  )
}
