// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, useState } from 'react'
import { describe, expect, it } from 'vitest'
import { AssistantFrame, formatMarkdownForDisplay, MessageLine, StreamingMarkdown } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import { expectFrame, frameText, type RenderScreen, settle, waitForFrame, withScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
const FULL = '# Title\n\nFirst paragraph here.\n\n- one\n- two\n\n```ts\nconst x = 1\n```\n\nTail paragraph.'
const awaitReady = async (screen: RenderScreen, marker: string) => { await waitForFrame(screen, marker, 4500); await screen.waitForVisualIdle(); return frameText(screen) }
const StreamingBlock = ({ text }: { text: string }) => <AssistantFrame t={theme}><StreamingMarkdown text={text} t={theme} /></AssistantFrame>

describe('StreamingMarkdown', () => {
  it('renders the final buffer identically to a whole-buffer markdown message', async () => {
    const settled = await withScreen(<box flexDirection="column"><MessageLine msg={{ role: 'assistant', text: FULL }} t={theme} /></box>, ({ screen }) => awaitReady(screen, 'Tail paragraph'), { height: 40, width: 60 })
    const chunked = await withScreen(<box flexDirection="column"><StreamingBlock text={FULL} /></box>, ({ screen }) => awaitReady(screen, 'Tail paragraph'), { height: 40, width: 60 })
    expect(chunked).toBe(settled)
  })

  it('stays fence-safe and consistent while deltas grow the buffer', async () => {
    let pushDelta = (_t: string) => {}
    function Harness() { const [text, setText] = useState('Working on it'); pushDelta = setText; return <box flexDirection="column"><StreamingBlock text={text} /></box> }
    await withScreen(<Harness />, async ({ screen }) => {
      await awaitReady(screen, 'Working on it')
      for (const delta of [
        'Working on it.\n\nHere comes code:\n\n```ts\nconst x',
        'Working on it.\n\nHere comes code:\n\n```ts\nconst x = 1\n\nconst y = 2',
        'Working on it.\n\nHere comes code:\n\n```ts\nconst x = 1\n\nconst y = 2\n```\n\nDone.',
      ]) { act(() => pushDelta(delta)); await settle(screen) }
      expectFrame(await awaitReady(screen, 'Done.'), ['Working on it.', 'Here comes code:', 'const x = 1', 'const y = 2'], ['```'])
    }, { height: 40, width: 60 })
  })

  it('shows a <br> tag as a line break, never as text, except inside code', async () => {
    const text = 'First line<br/>second line.\n\n<BR>\n\nLast one.'
    await withScreen(<box flexDirection="column"><StreamingBlock text={text} /></box>, async ({ screen }) => {
      expectFrame(await awaitReady(screen, 'Last one.'), ['First line', 'second line.'], ['<br', '<BR', 'First linesecond'])
    }, { height: 20, width: 60 })
    for (const kept of ['use `<br>` here', '```\n<br>\n```', '<br onclick=x>']) expect(formatMarkdownForDisplay(kept)).toBe(kept)
    expect(formatMarkdownForDisplay('| a<br>b | c |')).toBe('| a b | c |')
  })

  it('resets when a new turn reuses the mounted component', async () => {
    let pushDelta = (_t: string) => {}
    function Harness() { const [text, setText] = useState('first reply\n\nwith more'); pushDelta = setText; return <box flexDirection="column"><StreamingBlock text={text} /></box> }
    await withScreen(<Harness />, async ({ screen }) => {
      await awaitReady(screen, 'with more')
      act(() => pushDelta('brand new turn'))
      expectFrame(await awaitReady(screen, 'brand new turn'), [], ['first reply', 'with more'])
    }, { height: 20, width: 60 })
  })
})
