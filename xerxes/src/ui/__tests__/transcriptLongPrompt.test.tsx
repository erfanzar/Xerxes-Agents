// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Bug A reproduction: long multi-paragraph user prompt must not collapse the assistant response.
import type { ScrollBoxRenderable } from '@opentui/core'
import { act, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { describe, expect, it } from 'vitest'

import { useVirtualHistory } from '../hooks/useVirtualHistory.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import { estimatedMsgHeight, wrappedLines } from '../lib/virtualHeights.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import type { Msg } from '../types.js'
import { expectFrame, type RenderScreen, settle, waitForFrame, withScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
const COLS = 80
const paragraph = (seed: string, sentences: number) =>
  Array.from({ length: sentences }, (_, i) => `${seed} sentence ${i + 1} wraps across the terminal width.`).join(' ')
const longUserText = [
  paragraph('First paragraph of the long user prompt', 6),
  paragraph('Second paragraph with more context for the agent', 6),
  paragraph('Third paragraph spelling out constraints', 6),
  paragraph('Fourth paragraph with the actual ask', 6),
].join('\n\n')
const longAssistantText = [
  '# Answer', '', paragraph('The assistant opens with a summary of the plan', 8), '',
  paragraph('Then it goes into implementation detail', 8), '', 'ASSISTANT_TAIL_MARKER: the response ends here.',
].join('\n')

const scrollAdapter = (sb: ScrollBoxRenderable): ScrollBoxHandle => ({
  getFreshScrollHeight: () => sb.scrollHeight, getLastManualScrollAt: () => 0, getPendingDelta: () => 0,
  getScrollHeight: () => sb.scrollHeight, getScrollTop: () => sb.scrollTop, getViewportHeight: () => sb.viewport.height, getViewportTop: () => sb.scrollTop,
  isSticky: () => sb.scrollTop >= Math.max(0, sb.scrollHeight - sb.viewport.height - 1),
  scrollBy: d => sb.scrollTo(Math.max(0, sb.scrollTop + d)),
  scrollTo: y => sb.scrollTo(Math.max(0, y)),
  scrollToBottom: () => sb.scrollTo(Math.max(0, sb.scrollHeight - sb.viewport.height)),
  scrollToElement: () => {}, setClampBounds: () => {},
  subscribe: listener => {
    const notify = () => listener()
    sb.verticalScrollBar.on('change', notify); sb.on('layout-changed', notify)
    return () => { sb.verticalScrollBar.off('change', notify); sb.off('layout-changed', notify) }
  },
})

interface Turn { live: string; liveSegments?: Msg[]; msgs: Msg[] }
type AdvanceTurn = (turn: Turn | ((current: Turn) => Turn)) => void

function Transcript({ composerRows = 3, turn }: { composerRows?: number; turn: Turn }) {
  const scrollRef = useRef<ScrollBoxHandle | null>(null)
  const rows = useMemo(() => turn.msgs.map((msg, index) => ({ index, key: `k${index}:c${COLS}`, msg })), [turn.msgs])
  const estimateHeight = useCallback(
    (index: number) => estimatedMsgHeight(rows[index]!.msg, COLS, { compact: false, details: true, thinkingVisible: true, toolsVisible: true }),
    [rows],
  )
  const virtual = useVirtualHistory(scrollRef, rows, COLS, { estimateHeight })
  const scrollboxRef = useCallback((sb: ScrollBoxRenderable | null) => virtual.setScrollHandle(sb ? scrollAdapter(sb) : null), [virtual.setScrollHandle])
  useEffect(() => { if (turn.live) queueMicrotask(() => scrollRef.current?.scrollToBottom()) })

  return (
    <box flexDirection="column" flexGrow={1} gap={1} minHeight={0} paddingX={2} paddingY={1}>
      <scrollbox ref={scrollboxRef} stickyScroll stickyStart="bottom" style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
        <box flexDirection="column">
          {virtual.topSpacer > 0 ? <box flexShrink={0} height={virtual.topSpacer} /> : null}
          {rows.slice(virtual.start, virtual.end).map(row => (
            <box flexDirection="column" flexShrink={0} key={row.key} ref={virtual.measureRef(row.key)}><MessageLine msg={row.msg} t={theme} /></box>
          ))}
          {(turn.liveSegments ?? []).map((seg, i) => <MessageLine key={`live-segment:${i}`} msg={seg} t={theme} />)}
          {turn.live ? <MessageLine msg={{ role: 'assistant', text: turn.live }} t={theme} /> : null}
          {virtual.bottomSpacer > 0 ? <box flexShrink={0} height={virtual.bottomSpacer} /> : null}
        </box>
      </scrollbox>
      <box flexDirection="column" flexShrink={0} height={composerRows}><text>composer</text></box>
    </box>
  )
}

async function withTranscript(
  initialMsgs: Msg[],
  fn: (ctx: { advance: AdvanceTurn; screen: RenderScreen; setRows: (rows: number) => void }) => Promise<void>,
  { height = 24, initialComposerRows = 3 }: { height?: number; initialComposerRows?: number } = {},
) {
  let advance: AdvanceTurn = () => {}
  let setRows: (rows: number) => void = () => {}
  function Harness() {
    const [turn, setTurn] = useState<Turn>({ live: '', msgs: initialMsgs })
    const [composerRows, setComposerRows] = useState(initialComposerRows)
    advance = setTurn; setRows = setComposerRows
    return <Transcript composerRows={composerRows} turn={turn} />
  }
  await withScreen(<Harness />, async ({ screen }) => {
    try { await settle(screen, 6); await settle(screen, 4); await fn({ advance, screen, setRows }) }
    finally { await screen.waitForVisualIdle() }
  }, { height, width: COLS })
}

async function streamAndCommit(screen: RenderScreen, advance: AdvanceTurn, finalMsgs: Msg[], stream = true) {
  if (stream) {
    for (const chunk of longAssistantText.split('\n')) {
      act(() => advance(c => ({ ...c, live: c.live ? `${c.live}\n${chunk}` : chunk })))
      await settle(screen)
    }
  }
  act(() => advance({ live: '', msgs: finalMsgs }))
}

describe('transcript after a long multi-paragraph user prompt', () => {
  it('keeps the full assistant response visible after live streaming completes', () =>
    withTranscript([{ role: 'user', text: longUserText }], async ({ advance, screen }) => {
      await waitForFrame(screen, 'Fourth paragraph')
      await streamAndCommit(screen, advance, [{ role: 'user', text: longUserText }, { role: 'assistant', text: longAssistantText }])
      expectFrame(await waitForFrame(screen, 'ASSISTANT_TAIL_MARKER'), ['ASSISTANT_TAIL_MARKER', 'implementation detail'])
    }))

  it('keeps the response visible on a later turn with a thinking trail and prior history', () => {
    const priorTurn: Msg[] = [{ role: 'user', text: 'earlier short question' }, { role: 'assistant', text: 'earlier short answer' }]
    const thinkingTrail: Msg = { kind: 'trail', role: 'system', text: '', thinking: paragraph('Reasoning trace line', 20), thinkingTokens: 500 }
    return withTranscript([...priorTurn, { role: 'user', text: longUserText }], async ({ advance, screen }) => {
      await waitForFrame(screen, 'Fourth paragraph')
      act(() => advance(c => ({ ...c, liveSegments: [thinkingTrail] })))
      await streamAndCommit(screen, advance, [...priorTurn, { role: 'user', text: longUserText }, thinkingTrail, { role: 'assistant', text: longAssistantText }])
      expectFrame(await waitForFrame(screen, 'ASSISTANT_TAIL_MARKER'), ['ASSISTANT_TAIL_MARKER', 'implementation detail'])
    })
  })

  it('keeps a very long markdown response measurable after a long prompt', () => {
    const hugeAssistantText = [
      '# Plan', '', ...Array.from({ length: 12 }, (_, i) => paragraph(`Section ${i + 1} explains step ${i + 1}`, 8)), '',
      '```ts', ...Array.from({ length: 20 }, (_, i) => `const step${i} = compute(${i}) // implementation line ${i}`), '```', '',
      paragraph('Closing summary of the whole answer', 8), '', 'HUGE_TAIL_MARKER: done.',
    ].join('\n\n')
    return withTranscript([{ role: 'user', text: longUserText }], async ({ advance, screen }) => {
      await streamAndCommit(screen, advance, [{ role: 'user', text: longUserText }, { role: 'assistant', text: hugeAssistantText }], false)
      expectFrame(await waitForFrame(screen, 'HUGE_TAIL_MARKER'), ['HUGE_TAIL_MARKER', 'Closing summary'])
    })
  })

  it('estimates CJK/emoji text by display cells, not UTF-16 units', () => {
    expect(wrappedLines('漢字仮名交じり文テスト文字列入力幅計算確認用文章'.repeat(2), 40)).toBe(3)
    expect(wrappedLines('👨‍👩‍👧‍👦🎉🚀✨🔥💡🎯📌'.repeat(4), 8)).toBe(8)
  })

  it('keeps the response visible after a long CJK user prompt', () => {
    const cjkUserText = Array.from({ length: 4 }, (_, i) => `第${i + 1}段落です。`.concat('日本語の長い文章をここに書いて端末幅での折り返しを確認します。'.repeat(4))).join('\n\n')
    return withTranscript([{ role: 'user', text: cjkUserText }], async ({ advance, screen }) => {
      await streamAndCommit(screen, advance, [{ role: 'user', text: cjkUserText }, { role: 'assistant', text: longAssistantText }], false)
      expectFrame(await waitForFrame(screen, 'ASSISTANT_TAIL_MARKER'), ['ASSISTANT_TAIL_MARKER'])
    })
  })

  it('keeps the response visible when the composer shrinks after submitting the long prompt', () =>
    withTranscript([], async ({ advance, screen, setRows }) => {
      act(() => { setRows(3); advance({ live: '', msgs: [{ role: 'user', text: longUserText }] }) })
      await settle(screen, 6)
      await streamAndCommit(screen, advance, [{ role: 'user', text: longUserText }, { role: 'assistant', text: longAssistantText }])
      expectFrame(await waitForFrame(screen, 'ASSISTANT_TAIL_MARKER'), ['ASSISTANT_TAIL_MARKER', 'implementation detail'])
    }, { height: 30, initialComposerRows: 10 }))

  it('reports sane heights for a long user + long assistant pair', () => {
    const userHeight = estimatedMsgHeight({ role: 'user', text: longUserText }, COLS, { compact: false, details: true })
    const assistantHeight = estimatedMsgHeight({ role: 'assistant', text: longAssistantText }, COLS, { compact: false, details: true })
    expect(userHeight).toBeGreaterThan(10); expect(userHeight).toBeLessThan(200)
    expect(assistantHeight).toBeGreaterThan(10); expect(assistantHeight).toBeLessThan(200)
  })
})
