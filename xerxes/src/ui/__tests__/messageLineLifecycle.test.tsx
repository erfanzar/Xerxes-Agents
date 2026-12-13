// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { resetThinkingVisibility, toggleAllThinking } from '../app/thinkingVisibilityStore.js'
import { resetToolStepVisibility, toggleToolStep } from '../app/toolStepStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { buildToolTrailLine } from '../lib/text.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import type { Msg } from '../types.js'
import { expectFrame, frameText, settle, waitForFrame, withScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
const trail = (over: Partial<Msg>): Msg => ({ kind: 'trail', role: 'system', text: '', ...over })

describe('OpenTUI message lifecycle', () => {
  afterEach(() => { resetUiState(); resetThinkingVisibility(); resetTurnState(); resetToolStepVisibility() })

  it('expands archived output using its own records after another turn begins', () => {
    const line = buildToolTrailLine('read_file', 'source.txt', false, '', 0.1)
    toggleToolStep(`saved:${line}`)
    patchTurnState({ toolLineToId: { [line]: 'new' }, toolRecords: { new: { name: 'read_file', result: 'WRONG CURRENT OUTPUT' } } })
    return withScreen(
      <MessageLine msgKey="saved" msg={trail({ tools: [line], toolLineToId: { [line]: 'old' }, toolRecords: { old: { name: 'read_file', result: 'saved first line\nsaved second line' } } })} t={theme} />,
      async ({ screen }) => { expectFrame(screen, ['saved second line'], ['WRONG CURRENT OUTPUT']) },
      { height: 24, width: 80 },
    )
  })

  it('keeps chronological thinking/tool phases while native markdown updates in place', () => {
    let finishMarkdown = () => {}
    toggleAllThinking()
    function Harness() {
      const [markdown, setMarkdown] = useState('# Partial heading')
      finishMarkdown = () => setMarkdown('# Final heading\n\n- first item\n- second item')
      return (
        <box flexDirection="column">
          <MessageLine msg={trail({ thinking: 'First reasoning phase', tools: [buildToolTrailLine('read_file', 'src/one.ts', false, '', 0.1)] })} t={theme} />
          <MessageLine msg={trail({ thinking: 'Second reasoning phase', tools: [buildToolTrailLine('read_file', 'src/two.ts', false, '', 0.2)] })} t={theme} />
          <MessageLine msg={{ role: 'assistant', text: markdown }} t={theme} />
        </box>
      )
    }
    return withScreen(<Harness />, async ({ screen }) => {
      try {
        expectFrame(await waitForFrame(screen, 'Partial heading'), ['First reasoning phase', '● Read src/one.ts', '0.1s', 'Second reasoning phase', '● Read src/two.ts', 'Partial heading'])
        act(finishMarkdown)
        expectFrame(await waitForFrame(screen, 'Final heading'), ['Final heading', '• first item', '• second item', 'First reasoning phase', 'Second reasoning phase'], ['Partial heading'])
      } finally { await screen.waitForVisualIdle() }
    }, { height: 18, width: 80 })
  })

  it('applies /details hidden to settled reasoning and tools while subagents stay in the agent panel', () => {
    patchUiState({ detailsMode: 'hidden', detailsModeCommandOverride: true })
    const msg = trail({
      thinking: 'private reasoning detail',
      tools: [buildToolTrailLine('read_file', 'src/hidden.ts')],
      subagents: [{ depth: 1, goal: 'hidden agent detail', id: 'child-1', index: 0, notes: [], parentId: null, status: 'completed', taskCount: 1, thinking: [], toolCount: 0, tools: [] }],
    })
    return withScreen(<box flexDirection="column"><MessageLine msg={msg} t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, [], ['private reasoning detail', 'src/hidden.ts', 'hidden agent detail'])
      act(() => patchUiState({ detailsMode: 'expanded', detailsModeCommandOverride: true })); await settle(screen)
      expectFrame(screen, ['○ Thought', '● Read src/hidden.ts'], ['hidden agent detail'])
      act(() => toggleAllThinking()); await settle(screen)
      expectFrame(screen, ['  private reasoning detail', '○ Thought'], ['⎿'])
    }, { height: 10, width: 80 })
  })

  it('renders clean agy-style tool activity, inline diff stats, column-0 assistant prose, and silent completed turns', () =>
    withScreen(
      <box flexDirection="column">
        <MessageLine msg={{ role: 'user', text: 'fix scheduler retry' }} t={theme} />
        <MessageLine msg={trail({ tools: [buildToolTrailLine('read_file', 'packages/runtime/scheduler.ts', false, '', 0.2), buildToolTrailLine('edit', 'packages/runtime/scheduler.ts', false, '+21 −6', 0.4)] })} rail="end" t={theme} turnSeconds={11.4} turnTools={2} />
        <MessageLine msg={{ role: 'assistant', text: 'Updated the lease retry loop.' }} t={theme} />
      </box>,
      async ({ screen }) => {
        const frame = expectFrame(
          screen,
          [`${GLYPH.prompt} fix scheduler retry`, '● Read packages/runtime/scheduler.ts 0.2s', '● Edit packages/runtime/scheduler.ts (+21 −6) 0.4s'],
          ['⎿', '✻ Worked for', '✦ Xerxes', '● Updated the lease retry loop.', 'outcome unknown'],
        )
        const rows = frame.split('\n').map(r => r.trim())
        const promptRow = rows.findIndex(r => r.includes('fix scheduler retry'))
        expect(promptRow).toBeGreaterThanOrEqual(1)
        expect(rows[promptRow + 1]).toBe('')
        expect(rows.findIndex(r => r.includes('● Read packages/runtime/scheduler.ts'))).toBe(promptRow + 2)
      },
      { height: 18, width: 80 },
    ))

  it('keeps compact slash echoes flush while spacing thinking, tool runs, and user turns', () =>
    withScreen(
      <box flexDirection="column">
        <MessageLine msg={{ kind: 'slash', role: 'system', text: '/model' }} t={theme} />
        <MessageLine msg={{ role: 'system', text: 'model → claude-code/opus' }} t={theme} />
        <MessageLine msg={{ role: 'user', text: 'follow as the goal says' }} t={theme} />
        <MessageLine msg={trail({ thinking: 'Check the scheduler first', tools: ['a', 'b', 'c', 'd'].map(f => buildToolTrailLine('read_file', `src/${f}.ts`, false, '', 0.1)) })} t={theme} />
      </box>,
      async ({ screen }) => {
        const rows = frameText(screen).split('\n').map(r => r.trim())
        const at = (needle: string) => rows.findIndex(r => r.includes(needle))
        const userRow = at('follow as the goal says')
        const thinkingRow = at('○ Thought')
        expect(at('model → claude-code/opus')).toBe(at('/model') + 1)
        expect(rows[userRow - 1]).toBe('')
        expect(rows[userRow + 1]).toBe('')
        expect(thinkingRow).toBe(userRow + 2)
        expect(at('● Used 4 tools')).toBe(thinkingRow + 1)
      },
      { height: 14, width: 80 },
    ))

  it('leaves a blank row between assistant prose and following tool rows and cleans duplicated/UUID tool labels', () =>
    withScreen(
      <box flexDirection="column">
        <MessageLine msg={{ role: 'user', text: '<turn-context>\nCurrent goal: secret\n</turn-context>\n\nfollow as the goal says' }} t={theme} />
        <MessageLine msg={{ role: 'assistant', text: 'The skill is fixed and lint passes.' }} t={theme} />
        <MessageLine msg={trail({ tools: [buildToolTrailLine('apply_patch', 'apply patch', false, '', 0), buildToolTrailLine('update_goal', 'milestone: Round 63 verified (7995 passed)', false, '', 0)] })} t={theme} />
        <MessageLine msg={trail({ tools: [buildToolTrailLine('check_command', 'proc_id=3ba17e5d1ab5 · wait_ms=60000 · max_output_chars=300', false, '', 0)] })} t={theme} />
      </box>,
      async ({ screen }) => {
        const frame = await waitForFrame(screen, 'The skill is fixed')
        const rows = frame.split('\n').map(r => r.trim())
        const at = (needle: string) => rows.findIndex(r => r.includes(needle))
        const proseRow = at('The skill is fixed')
        const patchRow = at('● Apply Patch')
        expectFrame(frame, ['> follow as the goal says'], ['<turn-context>', 'apply patch', 'proc_id=', '0.0s'])
        expect(proseRow).toBeGreaterThanOrEqual(1)
        expect(rows[proseRow + 1]).toBe('')
        expect(patchRow).toBe(proseRow + 2)
        expect(rows[patchRow]).toBe('● Apply Patch')
        expect(rows[at('● Update Goal')]).toBe('● Update Goal milestone: Round 63 verified (7995 passed)')
        expect(rows[at('● Check Command')]).toBe('● Check Command waiting 60s')
      },
      { height: 16, width: 95 },
    ))

  it('renders static ○ Thought on completed live segments during a busy turn and spins Thinking… only when thinkingActive', async () => {
    patchUiState({ busy: true })
    const finishedStep = trail({ thinking: 'Already finished reasoning step', tools: [buildToolTrailLine('read_file', 'src/done.ts', false, '', 0.1)] })
    const activeStep = trail({ thinking: 'Scanning scheduler invariants', tools: ['Read File("src/scheduler.ts")'] })
    const renderTick = (tick: number) => withScreen(
      <box flexDirection="column">
        <MessageLine msg={finishedStep} msgKey="live-segment:0" shimmerTick={tick} t={theme} />
        <MessageLine msg={activeStep} msgKey="live-segment:1" shimmerTick={tick} t={theme} thinkingActive />
      </box>,
      async ({ screen }) => frameText(screen),
      { height: 12, width: 90 },
    )
    const [frame0, frame6] = [await renderTick(0), await renderTick(6)]
    expectFrame(frame0, ['○ Thought ·', '(Already finished reasoning step)', /[⣿⣷⣯⣟⡿⢿⣻⣽] Thinking…/u, /[⣿⣷⣯⣟⡿⢿⣻⣽] Read src\/scheduler\.ts/u], ['◌'])
    expectFrame(frame6, ['○ Thought ·', /[⣿⣷⣯⣟⡿⢿⣻⣽] Thinking…/u])
    expect(frame6).not.toBe(frame0)
  })

  it('renders inline diffs cleanly indented by 2 spaces without Claude L-hooks', () =>
    withScreen(
      <box flexDirection="column"><MessageLine msg={{ role: 'tool', text: '@@ -10,2 +10,2 @@\n-const oldValue = 1\n+const newValue = 2' }} t={theme} /></box>,
      async ({ screen }) => { expectFrame(screen, ['  @@ -10,2 +10,2 @@', '  -const oldValue = 1', '  +const newValue = 2'], ['⎿']) },
      { height: 10, width: 80 },
    ))
})
