// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act, useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { resetThinkingVisibility, toggleAllThinking } from '../app/thinkingVisibilityStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { toggleToolStep, resetToolStepVisibility } from '../app/toolStepStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { GLYPH } from '../domain/nocturne.js'
import { buildToolTrailLine } from '../lib/text.js'
import { MessageLine } from '../opentui/messageLine.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'

const theme = themeForMode(DEFAULT_THEME, 'code')

describe('OpenTUI message lifecycle', () => {
  it('expands archived output using its own records after another turn begins', async () => {
    const line = buildToolTrailLine('read_file', 'source.txt', false, '', 0.1)
    toggleToolStep(`saved:${line}`)
    patchTurnState({ toolLineToId: { [line]: 'new' }, toolRecords: { new: { name: 'read_file', result: 'WRONG CURRENT OUTPUT' } } })
    const setup = await testRender(<MessageLine msgKey="saved" msg={{ kind: 'trail', role: 'system', text: '', tools: [line], toolLineToId: { [line]: 'old' }, toolRecords: { old: { name: 'read_file', result: 'saved first line\nsaved second line' } } }} t={theme} />, { width: 80, height: 24 })
    try {
      await setup.flush()
      expect(setup.captureCharFrame()).toContain('saved second line')
      expect(setup.captureCharFrame()).not.toContain('WRONG CURRENT OUTPUT')
    } finally { await act(async () => setup.renderer.destroy()); resetTurnState(); resetToolStepVisibility() }
  })
  afterEach(() => {
    resetUiState()
    resetThinkingVisibility()
  })

  it('keeps chronological thinking/tool phases while native markdown updates in place', async () => {
    let finishMarkdown = () => {}

    // Thinking is collapsed by default; expand all so the phases render.
    toggleAllThinking()

    function Harness() {
      const [markdown, setMarkdown] = useState('# Partial heading')

      finishMarkdown = () => setMarkdown('# Final heading\n\n- first item\n- second item')

      return (
        <box flexDirection="column">
          <MessageLine
            msg={{
              kind: 'trail',
              role: 'system',
              text: '',
              thinking: 'First reasoning phase',
              tools: [buildToolTrailLine('read_file', 'src/one.ts', false, '', 0.1)]
            }}
            t={theme}
          />
          <MessageLine
            msg={{
              kind: 'trail',
              role: 'system',
              text: '',
              thinking: 'Second reasoning phase',
              tools: [buildToolTrailLine('read_file', 'src/two.ts', false, '', 0.2)]
            }}
            t={theme}
          />
          <MessageLine msg={{ role: 'assistant', text: markdown }} t={theme} />
        </box>
      )
    }

    const setup = await testRender(<Harness />, { height: 18, width: 80 })
    const waitForText = async (text: string) => {
      for (let pass = 0; pass < 30; pass++) {
        await Bun.sleep(10)
        await setup.flush()

        const frame = setup.captureCharFrame()

        if (frame.includes(text)) {
          return frame
        }
      }

      throw new Error(`timed out waiting for ${text}`)
    }

    try {
      await setup.flush()
      const partial = await waitForText('Partial heading')

      expect(partial).toContain('First reasoning phase')
      expect(partial).toContain('● Read src/one.ts')
      expect(partial).toContain('0.1s')
      expect(partial).toContain('Second reasoning phase')
      expect(partial).toContain('● Read src/two.ts')
      expect(partial).toContain('Partial heading')

      act(finishMarkdown)
      const finished = await waitForText('Final heading')

      expect(finished).toContain('Final heading')
      expect(finished).toContain('• first item')
      expect(finished).toContain('• second item')
      expect(finished).not.toContain('Partial heading')
      expect(finished).toContain('First reasoning phase')
      expect(finished).toContain('Second reasoning phase')
    } finally {
      await setup.waitForVisualIdle()
      act(() => setup.renderer.destroy())
    }
  })

  it('applies /details hidden to settled reasoning and tools while subagents stay in the agent panel', async () => {
    patchUiState({ detailsMode: 'hidden', detailsModeCommandOverride: true })

    const msg = {
      kind: 'trail' as const,
      role: 'system' as const,
      text: '',
      thinking: 'private reasoning detail',
      tools: [buildToolTrailLine('read_file', 'src/hidden.ts')],
      subagents: [
        {
          depth: 1,
          goal: 'hidden agent detail',
          id: 'child-1',
          index: 0,
          notes: [],
          parentId: null,
          status: 'completed' as const,
          taskCount: 1,
          thinking: [],
          toolCount: 0,
          tools: []
        }
      ]
    }
    const setup = await testRender(
      <box flexDirection="column">
        <MessageLine msg={msg} t={theme} />
      </box>,
      { height: 10, width: 80 }
    )

    try {
      await setup.flush()
      const hidden = setup.captureCharFrame()

      expect(hidden).not.toContain('private reasoning detail')
      expect(hidden).not.toContain('src/hidden.ts')
      expect(hidden).not.toContain('hidden agent detail')

      act(() => patchUiState({ detailsMode: 'expanded', detailsModeCommandOverride: true }))
      await setup.flush()
      const expanded = setup.captureCharFrame()

      // The section gate reveals the collapsed thinking header; the full
      // multi-line trace stays folded until the user toggles it.
      expect(expanded).toContain('○ Thought')
      expect(expanded).toContain('● Read src/hidden.ts')
      expect(expanded).not.toContain('hidden agent detail')

      act(() => toggleAllThinking())
      await setup.flush()
      const unfolded = setup.captureCharFrame()

      expect(unfolded).toContain('  private reasoning detail')
      expect(unfolded).toContain('○ Thought')
      expect(unfolded).not.toContain('⎿')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('renders clean agy-style tool activity, inline diff stats, column-0 assistant prose, and silent completed turns', async () => {
    const setup = await testRender(
      <box flexDirection="column">
        <MessageLine msg={{ role: 'user', text: 'fix scheduler retry' }} t={theme} />
        <MessageLine
          msg={{
            kind: 'trail',
            role: 'system',
            text: '',
            tools: [
              buildToolTrailLine('read_file', 'packages/runtime/scheduler.ts', false, '', 0.2),
              buildToolTrailLine('edit', 'packages/runtime/scheduler.ts', false, '+21 −6', 0.4)
            ]
          }}
          rail="end"
          t={theme}
          turnSeconds={11.4}
          turnTools={2}
        />
        <MessageLine msg={{ role: 'assistant', text: 'Updated the lease retry loop.' }} t={theme} />
      </box>,
      { height: 18, width: 80 }
    )

    try {
      await setup.flush()
      const frame = setup.captureCharFrame()

      expect(frame).toContain(`${GLYPH.prompt} fix scheduler retry`)
      expect(frame).toContain('● Read packages/runtime/scheduler.ts 0.2s')
      expect(frame).toContain('● Edit packages/runtime/scheduler.ts (+21 −6) 0.4s')
      expect(frame).not.toContain('⎿')
      expect(frame).not.toContain('✻ Worked for')
      expect(frame).not.toContain('✦ Xerxes')
      expect(frame).not.toContain('● Updated the lease retry loop.')
      expect(frame).not.toContain('outcome unknown')

      const rows = frame.split('\n').map(row => row.trim())
      const promptRow = rows.findIndex(row => row.includes('fix scheduler retry'))
      const firstToolRow = rows.findIndex(row => row.includes('● Read packages/runtime/scheduler.ts'))
      expect(promptRow).toBeGreaterThanOrEqual(1)
      expect(rows[promptRow + 1]).toBe('')
      expect(firstToolRow).toBe(promptRow + 2)
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('keeps compact slash echoes flush while spacing thinking, tool runs, and user turns', async () => {
    const setup = await testRender(
      <box flexDirection="column">
        <MessageLine msg={{ kind: 'slash', role: 'system', text: '/model' }} t={theme} />
        <MessageLine msg={{ role: 'system', text: 'model → claude-code/opus' }} t={theme} />
        <MessageLine msg={{ role: 'user', text: 'follow as the goal says' }} t={theme} />
        <MessageLine
          msg={{
            kind: 'trail',
            role: 'system',
            text: '',
            thinking: 'Check the scheduler first',
            tools: [
              buildToolTrailLine('read_file', 'src/a.ts', false, '', 0.1),
              buildToolTrailLine('read_file', 'src/b.ts', false, '', 0.1),
              buildToolTrailLine('read_file', 'src/c.ts', false, '', 0.1),
              buildToolTrailLine('read_file', 'src/d.ts', false, '', 0.1)
            ]
          }}
          t={theme}
        />
      </box>,
      { height: 14, width: 80 }
    )

    try {
      await setup.flush()
      const rows = setup.captureCharFrame().split('\n').map(row => row.trim())
      const slashRow = rows.findIndex(row => row.includes('/model'))
      const echoRow = rows.findIndex(row => row.includes('model → claude-code/opus'))
      const userRow = rows.findIndex(row => row.includes('follow as the goal says'))
      const thinkingRow = rows.findIndex(row => row.includes('○ Thought'))
      const toolsRow = rows.findIndex(row => row.includes('● Used 4 tools'))

      expect(echoRow).toBe(slashRow + 1)
      expect(rows[userRow - 1]).toBe('')
      expect(rows[userRow + 1]).toBe('')
      expect(thinkingRow).toBe(userRow + 2)
      expect(toolsRow).toBe(thinkingRow + 1)
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('leaves a blank row between assistant prose and following tool rows and cleans duplicated/UUID tool labels', async () => {
    const setup = await testRender(
      <box flexDirection="column">
        <MessageLine
          msg={{ role: 'user', text: '<turn-context>\nCurrent goal: secret\n</turn-context>\n\nfollow as the goal says' }}
          t={theme}
        />
        <MessageLine msg={{ role: 'assistant', text: 'The skill is fixed and lint passes.' }} t={theme} />
        <MessageLine
          msg={{
            kind: 'trail',
            role: 'system',
            text: '',
            tools: [
              buildToolTrailLine('apply_patch', 'apply patch', false, '', 0),
              buildToolTrailLine('update_goal', 'milestone: Round 63 verified (7995 passed)', false, '', 0)
            ]
          }}
          t={theme}
        />
        <MessageLine
          msg={{
            kind: 'trail',
            role: 'system',
            text: '',
            tools: [
              buildToolTrailLine('check_command', 'proc_id=3ba17e5d1ab5 · wait_ms=60000 · max_output_chars=300', false, '', 0)
            ]
          }}
          t={theme}
        />
      </box>,
      { height: 16, width: 95 }
    )

    try {
      for (let pass = 0; pass < 30; pass++) {
        await Bun.sleep(10)
        await setup.flush()
        if (setup.captureCharFrame().includes('The skill is fixed')) break
      }
      const frame = setup.captureCharFrame()
      const rows = frame.split('\n').map(row => row.trim())
      const proseRow = rows.findIndex(row => row.includes('The skill is fixed'))
      const patchRow = rows.findIndex(row => row.includes('● Apply Patch'))
      const goalRow = rows.findIndex(row => row.includes('● Update Goal'))
      const checkRow = rows.findIndex(row => row.includes('● Check Command'))

      expect(frame).toContain('> follow as the goal says')
      expect(frame).not.toContain('<turn-context>')
      expect(proseRow).toBeGreaterThanOrEqual(1)
      expect(rows[proseRow + 1]).toBe('')
      expect(patchRow).toBe(proseRow + 2)
      expect(rows[patchRow]).toBe('● Apply Patch')
      expect(rows[goalRow]).toBe('● Update Goal milestone: Round 63 verified (7995 passed)')
      expect(rows[checkRow]).toBe('● Check Command waiting 60s')
      expect(frame).not.toContain('apply patch')
      expect(frame).not.toContain('proc_id=')
      expect(frame).not.toContain('0.0s')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('renders static ○ Thought on completed live segments during a busy turn and spins Thinking… only when thinkingActive', async () => {
    patchUiState({ busy: true })
    const finishedStep = {
      kind: 'trail' as const,
      role: 'system' as const,
      text: '',
      thinking: 'Already finished reasoning step',
      tools: [buildToolTrailLine('read_file', 'src/done.ts', false, '', 0.1)]
    }
    const activeStep = {
      kind: 'trail' as const,
      role: 'system' as const,
      text: '',
      thinking: 'Scanning scheduler invariants',
      tools: ['Read File("src/scheduler.ts")']
    }
    const s0 = await testRender(
      <box flexDirection="column">
        <MessageLine msg={finishedStep} msgKey="live-segment:0" shimmerTick={0} t={theme} />
        <MessageLine msg={activeStep} msgKey="live-segment:1" shimmerTick={0} t={theme} thinkingActive />
      </box>,
      { height: 12, width: 90 }
    )
    const s6 = await testRender(
      <box flexDirection="column">
        <MessageLine msg={finishedStep} msgKey="live-segment:0" shimmerTick={6} t={theme} />
        <MessageLine msg={activeStep} msgKey="live-segment:1" shimmerTick={6} t={theme} thinkingActive />
      </box>,
      { height: 12, width: 90 }
    )
    try {
      await s0.flush()
      await s6.flush()
      const frame0 = s0.captureCharFrame()
      const frame6 = s6.captureCharFrame()

      expect(frame0).toContain('○ Thought ·')
      expect(frame0).toContain('(Already finished reasoning step)')
      expect(frame0).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽] Thinking…/u)
      expect(frame0).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽] Read src\/scheduler\.ts/u)
      expect(frame0).not.toContain('◌')
      expect(frame6).toContain('○ Thought ·')
      expect(frame6).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽] Thinking…/u)
      expect(frame6).not.toBe(frame0)
    } finally {
      act(() => {
        s0.renderer.destroy()
        s6.renderer.destroy()
      })
    }
  })

  it('renders inline diffs cleanly indented by 2 spaces without Claude L-hooks', async () => {
    const setup = await testRender(
      <box flexDirection="column">
        <MessageLine
          msg={{
            role: 'tool',
            text: ['@@ -10,2 +10,2 @@', '-const oldValue = 1', '+const newValue = 2'].join('\n')
          }}
          t={theme}
        />
      </box>,
      { height: 10, width: 80 }
    )

    try {
      await setup.flush()
      const frame = setup.captureCharFrame()
      expect(frame).toContain('  @@ -10,2 +10,2 @@')
      expect(frame).toContain('  -const oldValue = 1')
      expect(frame).toContain('  +const newValue = 2')
      expect(frame).not.toContain('⎿')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })
})
