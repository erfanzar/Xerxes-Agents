// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it } from 'vitest'

import { resetUiState } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { VOICE } from '../domain/roles.js'
import { appendTranscriptMessage } from '../lib/messages.js'
import { buildToolTrailLine } from '../lib/text.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import type { Msg } from '../types.js'
import { expectFrame, waitForFrame, withScreen, type RenderScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
interface ChannelBuffer { buffer: Record<string, number> }
interface RawSpan { bg?: ChannelBuffer; fg?: ChannelBuffer; text: string }
interface CapturedSpan { bg: string; fg: string; text: string }

const hex = (channel: ChannelBuffer | undefined): string => {
  const b = channel?.buffer
  if (!b) return ''
  const byte = (i: number) => (b[String(i)] ?? 0).toString(16).padStart(2, '0')
  return `#${byte(0)}${byte(1)}${byte(2)}`
}
const extractSpans = (screen: RenderScreen): CapturedSpan[] =>
  (screen as unknown as { captureSpans: () => { lines: { spans: RawSpan[] }[] } }).captureSpans().lines
    .flatMap(line => line.spans.map(span => ({ bg: hex(span.bg), fg: hex(span.fg), text: span.text })))
const spansOf = (msg: Msg): Promise<CapturedSpan[]> =>
  withScreen(<box flexDirection="column" height="100%" width="100%"><MessageLine msg={msg} t={theme} /></box>, async ({ screen }) => extractSpans(screen), { height: 12, width: 70 })
const findText = (spans: CapturedSpan[], needle: string) => spans.find(s => s.text.includes(needle))

describe('transcript voices', () => {
  afterEach(() => resetUiState())

  it('renders the assistant reply cleanly at column 0 with no leading bullet or Xerxes header', () =>
    withScreen(<box flexDirection="column" height="100%" width="100%"><MessageLine msg={{ role: 'assistant', text: 'Reply body' }} t={theme} /></box>, async ({ screen }) => {
      await waitForFrame(screen, 'Reply body', 3000)
      const spans = extractSpans(screen)
      expect(findText(spans, 'Reply body')).toBeTruthy(); expect(findText(spans, '●')).toBeUndefined(); expect(findText(spans, 'Xerxes')).toBeUndefined()
    }, { height: 12, width: 70 }))

  it('leaves one blank lead gap above column-0 assistant prose at both transcript widths', async () => {
    for (const width of [40, 100]) {
      for (const leadGap of [false, true]) {
        await withScreen(<box flexDirection="column"><text>Previous tool</text><MessageLine leadGap={leadGap} msg={{ role: 'assistant', text: 'Reply body' }} t={theme} /></box>, async ({ screen }) => {
          const rows = (await waitForFrame(screen, 'Reply body', 3000)).split('\n').map(row => row.trimEnd())
          const reply = rows.findIndex(row => row.includes('Reply body'))
          expect(reply).toBe(2); expect(rows[reply - 1]?.trim()).toBe(''); expect(rows[reply]).toBe('Reply body')
        }, { width, height: 12 })
      }
    }
  })

  it('marks the user turn with the accent prompt glyph and accent text on a filled band', async () => {
    const spans = await spansOf({ role: 'user', text: 'refactor the gateway' })
    expect(findText(spans, GLYPH.prompt)?.fg).toBe(theme.color.accent); expect(findText(spans, 'refactor the gateway')?.fg).toBe(theme.color.accent)
  })

  it('renders a successful tool call as ● Tool arg with green dot and primary verb', async () => {
    const spans = await spansOf({ kind: 'trail', role: 'system', text: '', tools: [buildToolTrailLine('read_file', 'src/one.ts', false, '', 0.1)] })
    expect(findText(spans, '●')?.fg).toBe(theme.color.ok); expect(findText(spans, 'Read')?.fg).toBe(theme.color.toolName); expect(findText(spans, 'src/one.ts')?.fg).toBe(theme.ds.secondary)
  })

  it('tints a successful mutating tool call green on the bullet and primary on the name', async () => {
    const spans = await spansOf({ kind: 'trail', role: 'system', text: '', tools: [buildToolTrailLine('bash', 'bun run check', false, '', 22.6)] })
    expect(findText(spans, '●')?.fg).toBe(theme.color.ok); expect(findText(spans, 'Bash')?.fg).toBe(theme.color.toolName); expect(findText(spans, 'bun run check')?.fg).toBe(theme.ds.secondary)
  })

  it('paints failures red on the bullet and 2-space indented diagnostic detail', async () => {
    const spans = await spansOf({ kind: 'trail', role: 'system', text: '', tools: [buildToolTrailLine('bash', 'bun run test', true, '1 fail', 41)] })
    expect(findText(spans, '●')?.fg).toBe(theme.color.error); expect(findText(spans, 'Bash')?.fg).toBe(theme.color.toolName)
    expect(findText(spans, '⎿')).toBeUndefined(); expect(findText(spans, '1 fail')?.fg).toBe(theme.color.error)
  })

  it('paints the system voice with its configured glyph and body colour', async () => {
    const spans = await spansOf({ role: 'system', text: 'context compacted' })
    expect(findText(spans, 'context compacted')?.fg).toBe(VOICE.system(theme).body); expect(findText(spans, VOICE.system(theme).glyph)?.fg).toBe(VOICE.system(theme).glyphColor)
  })

  it('renders compaction events as a centered full-width hairline divider', () =>
    withScreen(<box flexDirection="column" height="100%" width="100%"><MessageLine cols={80} msg={{ kind: 'compaction', role: 'system', text: 'Auto-compacted 42 message(s): 100K → 12K tokens.' }} t={theme} /></box>,
      async ({ screen }) => { expectFrame(screen, [/────+\s+Conversation compacted · 100K → 12K tokens\s+────+/], ['· Auto-compacted']) }, { height: 8, width: 80 }))

  it('collapses back-to-back compaction notices into a single divider preferring token stats', () => {
    let items = appendTranscriptMessage([], { role: 'user', text: 'continue' })
    items = appendTranscriptMessage(items, { kind: 'compaction', role: 'system', text: 'Compaction ended.' })
    items = appendTranscriptMessage(items, { role: 'system', text: 'Auto-compacted 42 message(s): 100K → 12K tokens.' })
    items = appendTranscriptMessage(items, { kind: 'compaction', role: 'system', text: 'Compaction ended.' })
    const dividers = items.filter(msg => msg.kind === 'compaction')
    expect(dividers).toHaveLength(1); expect(dividers[0]?.text).toBe('Auto-compacted 42 message(s): 100K → 12K tokens.')
  })

  it('renders assistant turns with neutral prose and no left bar', async () => {
    const assistant = VOICE.assistant(theme)
    expect(assistant.bar).toBe(''); expect(assistant.body).toBe(theme.ds.prose)
    await withScreen(<box flexDirection="column" height="100%" width="100%"><MessageLine msg={{ role: 'assistant', text: 'Release gate — three commands in order.' }} t={theme} /></box>, async ({ screen }) => {
      expectFrame(await waitForFrame(screen, 'Release gate', 3000), [], ['● Release gate'])
    }, { height: 12, width: 70 })
  })

  it('keeps user, tool, and system voices visually distinct in code mode', () => {
    expect(new Set([VOICE.user(theme).bar, VOICE.assistant(theme).body, VOICE.tool(theme).body, VOICE.system(theme).body]).size).toBeGreaterThanOrEqual(3)
  })
})
