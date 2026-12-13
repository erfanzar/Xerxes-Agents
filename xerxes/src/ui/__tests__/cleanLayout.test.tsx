// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { AppLayoutProps } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { $agentRailVisible, resetPanelWidth } from '../app/panelSizeStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { resetToolRunVisibility } from '../app/toolRunStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { EMPTY_PULSE } from '../lib/repoPulse.js'
import { buildToolTrailLine } from '../lib/text.js'
import { AgentPanelHotkey } from '../opentui/agentPanel.js'
import { AppLayout, Composer, StartupWelcome } from '../opentui/appLayout.js'
import { SpawnFleetRoster } from '../opentui/messageLine.js'
import { DARK_THEME, LIGHT_THEME } from '../theme.js'
import {
  clickText, expectFrame, frameText, makeAgentPanelFixtures, makeLayoutFixtures,
  pressKey, pressKeys, settle, waitForCond, withGateway, withScreen,
} from './support/overlayRenderHarness.js'

const noop = () => undefined
const { agent: makeAgent } = makeAgentPanelFixtures()
const layoutProps = (cols: number): AppLayoutProps => {
  const { props } = makeLayoutFixtures(cols)
  return {
    ...props,
    composer: { ...props.composer, compReplace: false as never, empty: false, input: 'Keep cancellation behavior unchanged.', queueEditIdx: -1 },
    status: { ...props.status, cwdLabel: '/repo', statusColor: DARK_THEME.color.muted },
  } as unknown as AppLayoutProps
}
const reset = () => {
  resetUiState(); resetOverlayState(); resetTurnState(); resetToolRunVisibility(); resetPanelWidth(); $agentRailVisible.set(true)
}

beforeEach(() => {
  reset()
  patchUiState({ info: { cwd: '/repo', model: 'sonnet-4.6', mode: 'code', permission_mode: 'default' } as never })
})
afterEach(reset)

it.each([220, 80, 40])('shows current reasoning effort beside the model and updates it at %i columns', width => {
  patchUiState({ info: { cwd: '/repo', model: 'gpt-6-astra', mode: 'code', reasoning_effort: 'high', permission_mode: 'default' } as never })
  return withScreen(<Composer composer={layoutProps(width).composer} />, async ({ screen }) => {
    expect(frameText(screen).replace(/\s+/g, ' ')).toContain('gpt-6-astra · high')
    act(() => patchUiState(s => ({ ...s, info: { ...s.info!, reasoning_effort: 'low' } })))
    await settle(screen)
    expect(frameText(screen).replace(/\s+/g, ' ')).toContain('gpt-6-astra · low')
    expectFrame(screen, [], ['· high'])
    act(() => patchUiState(s => ({ ...s, info: { ...s.info!, reasoning_effort: undefined } })))
    await settle(screen)
    expectFrame(screen, ['gpt-6-astra'], ['· low', 'reasoning: off'])
  }, { width, height: 16 })
})

it.each([[80, 24], [40, 18]])('restores the draft and prior transcript after /xerxes detail and close at %ix%i', (width, height) => {
  patchUiState({ sid: 'review-session' })
  const rpc = vi.fn(async () => ({ ok: true, workspace: '/repo', proposals: [], lessons: [], counts: { pending_proposals: 0, pending_lessons: 0 } }))
  const p = layoutProps(width)
  p.transcript.historyItems = [{ role: 'user', text: 'Preserve this transcript' }]
  p.transcript.virtualRows = [{ index: 0, key: 'kept', leadGap: false, rail: 'none', turnTools: 0, turnSeconds: 0, msg: p.transcript.historyItems[0]! }]
  p.transcript.virtualHistory.end = 1
  return withGateway(<AppLayout {...p} />, async ({ screen }) => {
    act(() => findSlashCommand('xerxes')!.run('', {} as never, '/xerxes'))
    await settle(screen, 4)
    expectFrame(screen, ['What Xerxes learned'])
    await pressKey(screen, 'ESCAPE')
    expectFrame(screen, ['cancellation behavior'], ['What Xerxes learned'])
    expect(p.transcript.historyItems).toEqual([{ role: 'user', text: 'Preserve this transcript' }])
  }, { width, height, kittyKeyboard: true, rpc, services: { gw: undefined as never } })
})

it.each([
  ['runs', 'Runs · Workspace', 'run.list'],
  ['monitors', 'Monitors · 0 watching', 'monitor.list'],
  ['schedules', 'Schedules · current workspace', 'schedule.list'],
  ['loop', 'Follow-ups · this conversation', 'schedule.list'],
])('opens /%s through its registered handler in the full layout and returns to the draft', (command, title, method) => {
  patchUiState({ sid: 'discovery-session' })
  const rpc = vi.fn(async () => ({ ok: true, runs: [], monitors: [], jobs: [] }))
  return withGateway(<AppLayout {...layoutProps(220)} />, async ({ screen }) => {
    act(() => findSlashCommand(command)!.run('', {} as never, '/' + command))
    await settle(screen, 4)
    await waitForCond(() => expect(rpc).toHaveBeenCalledWith(method, expect.any(Object)))
    expectFrame(screen, [title])
    await pressKey(screen, 'ESCAPE')
    expectFrame(screen, ['Keep cancellation behavior unchanged.'], [title])
  }, { width: 220, height: 65, kittyKeyboard: true, rpc, services: { gw: undefined as never } })
})

describe('clean terminal layout', () => {
  it.each([[150, 40], [80, 24], [60, 20], [40, 16]])('keeps draft, busy status, and cancel hint inside %ix%i', (width, height) => {
    patchUiState({ busy: true })
    return withScreen(<AppLayout {...layoutProps(width)} />, async ({ screen }) => {
      expectFrame(screen, width >= 60 ? ['cancellation behavior', 'esc to cancel', 'code', 'sonnet-4.6'] : ['cancellation behavior', 'esc to cancel'], ['╭─'])
    }, { width, height })
  })

  it('renders a crisp text-only flush top-left Xerxes header over pure open canvas across terminal sizes', async () => {
    const emblemRows = (frame: string) => frame.split('\n').filter(line => /[▀▄█▌▐▘▝▖▗▞▚▛▜▙▟]/.test(line)).length
    for (const [width, height, strict] of [[180, 45, true], [80, 24, false], [40, 18, false], [40, 12, false]] as const) {
      await withScreen(<StartupWelcome cols={width} composer={layoutProps(width).composer} pulse={EMPTY_PULSE} rows={height} />, async ({ screen }) => {
        const frame = frameText(screen)
        expect(emblemRows(frame)).toBe(0)
        expectFrame(frame, width <= 40 ? ['Xerxes', 'Many agents, one terminal.'] : ['Many agents, one terminal.'])
        if (strict) {
          expect((frame.split('\n').find(l => l.includes('Xerxes')) ?? '').indexOf('Xerxes')).toBeLessThan(6)
          expectFrame(frame, [], ['START WITH', 'What are we working on?', 'map this repo'])
        }
      }, { width, height })
    }
  })

  it.each([[240, 64], [150, 40], [80, 24], [40, 16]])('renders quiet top bar and full-width edge-to-edge composer at %ix%i', (width, height) => {
    const p = layoutProps(width)
    p.composer.empty = true; p.composer.input = ''
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      const lines = frameText(screen).split('\n')
      expect(lines[0] ?? '').toContain('✦ Xerxes')
      expect(lines.filter(l => l === '─'.repeat(width))).toHaveLength(height >= 24 ? 3 : 2)
      expect(lines.join('\n')).toContain('sonnet-4.6')
    }, { width, height })
  })

  it.each([[240, 64], [150, 40], [80, 24], [40, 16]])('shows and scrolls goals and long todo lists inside the app at %ix%i', (width, height) => {
    patchUiState({ info: { cwd: '/repo', model: 'sonnet-4.6', goal: 'Audit every terminal feature', goal_phase: 'paused' } as never })
    patchTurnState({ todos: Array.from({ length: 40 }, (_, i) => ({ id: String(i), content: 'Verify feature ' + String(i).padStart(2, '0'), status: i === 0 ? 'completed' : i === 1 ? 'in_progress' : 'pending' })) })
    patchOverlayState({ goal: true })
    return withScreen(<AppLayout {...layoutProps(width)} />, async ({ screen }) => {
      expectFrame(screen, ['Goal & Todos', 'Esc close', 'paused'])
      await pressKey(screen, 'END')
      expectFrame(screen, ['Verify feature 39'])
      act(() => resetFlowOverlays())
      expect(getOverlayState().goal).toBe(true)
      await pressKey(screen, 'ESCAPE')
      expect(getOverlayState().goal).toBe(false)
      expectFrame(screen, ['cancellation behavior'])
    }, { width, height, kittyKeyboard: true })
  })

  it.each([[240, 64], [150, 40], [80, 24], [40, 16]])('keeps a busy fleet, goal, todos and draft usable at %ix%i', (width, height) => {
    const p = layoutProps(width)
    p.progress.showProgressArea = true
    patchUiState({ busy: true, info: { cwd: '/repo', model: 'sonnet-4.6', goal: 'Audit all features', goal_phase: 'active' } as never })
    patchTurnState({
      subagents: [
        makeAgent({ id: 'a1', index: 0, name: 'reviewer', title: 'Reviewer', goal: 'Review changes', status: 'running', tools: [], toolCount: 0 }),
        makeAgent({ id: 'a2', index: 1, name: 'tester', title: 'Tester', goal: 'Run tests', status: 'failed', notes: ['Provider unavailable'], tools: [], toolCount: 0 }),
      ],
      todos: [{ id: 'todo1', content: 'Verify fleet rendering', status: 'in_progress' }],
    })
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      expectFrame(screen, ['cancellation behavior', 'Audit all features', 'Tasks 0/1'])
      act(() => patchUiState(s => ({ ...s, info: { ...s.info!, goal: 'Optimize TPU kernels', goal_phase: 'active' } })))
      await settle(screen)
      expectFrame(screen, ['Optimize TPU kernels'], ['Audit all features'])
      await pressKey(screen, 'F10'); expectFrame(screen, ['Verify fleet rendering'])
      await pressKey(screen, 'F10'); expect(getOverlayState().goal).toBe(false)
      await pressKey(screen, 'F6'); expect(getOverlayState().agents).toBe(true); expectFrame(screen, ['Tester'])
      await pressKey(screen, 'F6'); expect(getOverlayState().agents).toBe(false); expectFrame(screen, ['cancellation behavior'])
    }, { width, height, kittyKeyboard: true })
  })

  it('keeps nonempty tasks pinned and preserves the durable F10 plan', () => {
    const p = layoutProps(120)
    p.progress.showProgressArea = true
    patchUiState({ busy: true, info: { cwd: '/repo', model: 'sonnet-4.6', goal: 'Old completed goal', goal_phase: 'active' } as never })
    patchTurnState({ todos: [{ id: 'done', content: 'Finished task', status: 'completed' }] })
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      expectFrame(screen, ['Old completed goal', 'Tasks 1/1'])
      act(() => patchUiState(s => ({ ...s, info: { ...s.info!, goal_phase: 'complete' } })))
      await settle(screen)
      expect(expectFrame(screen, ['Tasks 1/1']).split('\n').filter(l => l.includes('Old completed goal'))).toHaveLength(1)
      await pressKey(screen, 'F10'); expectFrame(screen, ['Goal & Todos', 'Old completed goal'])
      await pressKey(screen, 'F10')
      act(() => patchTurnState({ todos: [{ id: 'done', content: 'Finished task', status: 'completed' }, { id: 'next', content: 'Next unfinished task', status: 'pending' }] }))
      await settle(screen)
      expect(expectFrame(screen, ['Tasks 1/2', 'Next unfinished task']).split('\n').filter(l => l.includes('Old completed goal'))).toHaveLength(1)
    }, { width: 120, height: 30, kittyKeyboard: true })
  })

  it.each(['skillsHub', 'pluginsHub'] as const)('closes %s without erasing the draft', kind => {
    patchOverlayState({ [kind]: true })
    return withScreen(<AppLayout {...layoutProps(80)} />, async ({ screen }) => {
      expectFrame(screen, kind === 'skillsHub' ? ['Native skills', 'Discover'] : ['Native plugins', 'Inspect'])
      await pressKey(screen, 'END'); expectFrame(screen, [kind === 'skillsHub' ? 'Use it' : 'Remove'])
      await pressKey(screen, 'F10'); expect(getOverlayState().goal).toBe(false)
      await pressKey(screen, 'q'); expect(getOverlayState()[kind]).toBe(false)
      expectFrame(screen, ['Keep cancellation behavior unchanged.'])
    }, { width: 80, height: 24, kittyKeyboard: true })
  })

  it('expands successful runs with F9, keeps failures visible, and blocks F9 during a prompt', () => {
    const p = layoutProps(100)
    p.transcript.virtualRows = [{
      key: 'tools', index: 0, leadGap: false, rail: 'none', turnSeconds: 0, turnTools: 0,
      msg: { kind: 'trail', role: 'system', text: '', tools: [...['one.ts', 'two.ts', 'three.ts'].map(f => buildToolTrailLine('read_file', f, false, '', 0.1)), buildToolTrailLine('bash', 'bun test', true, 'cancelled by user', 0.2)] },
    }]
    p.transcript.virtualHistory.end = 1
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      expectFrame(screen, ['3 tools', 'cancelled by user'], ['one.ts'])
      act(() => patchOverlayState({ confirm: { title: 'Confirm action', onConfirm: noop } }))
      await pressKey(screen, 'F9'); expectFrame(screen, [], ['one.ts'])
      act(() => resetOverlayState())
      await pressKey(screen, 'F9'); expectFrame(screen, ['one.ts'], ['····'])
      await pressKey(screen, 'F9'); expectFrame(screen, ['cancelled by user'], ['one.ts'])
    }, { width: 100, height: 32 })
  })

  it('preserves a draft across approval denial and keeps short-screen approval choices visible', () => {
    const p = layoutProps(80)
    p.actions = { answerApproval: () => patchOverlayState({ approval: null }) } as AppLayoutProps['actions']
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      act(() => patchOverlayState({ approval: { command: 'bun test', requestId: 'approval', description: 'Focused tests' } }))
      await settle(screen)
      expectFrame(screen, ['Approve action', 'bun test', 'Deny', 'Esc deny'])
      await pressKey(screen, 'n')
      expectFrame(screen, ['Keep cancellation behavior unchanged.'], ['Approve action'])
    }, { width: 80, height: 24 })
  })

  it('Ctrl+F6 toggles the rail without opening the inspector', () => {
    const [toggle, inspect] = [vi.fn(), vi.fn()]
    return withScreen(<AgentPanelHotkey disabled={false} open={false} onToggle={inspect} onToggleRail={toggle} />, async ({ screen }) => {
      await pressKeys(screen, ['CTRL+F6'])
      expect(toggle).toHaveBeenCalledOnce(); expect(inspect).not.toHaveBeenCalled()
    }, { width: 80, height: 10, kittyKeyboard: true })
  })

  it.each([280, 281])('keeps edge-to-edge composer stable across welcome to busy transition at %i columns', width => {
    const p = layoutProps(width); p.composer.empty = true
    return withScreen(<AppLayout {...p} />, async ({ screen }) => {
      expect(frameText(screen).split('\n').filter(l => l === '─'.repeat(width))).toHaveLength(3)
      act(() => patchUiState({ busy: true })); await settle(screen)
      const after = frameText(screen)
      expect(after.split('\n').filter(l => l === '─'.repeat(width))).toHaveLength(3)
      expect(after).toContain('Keep cancellation behavior unchanged.')
    }, { width, height: 80 })
  })

  it('opens the spawned agent inspector from its transcript status row', () => {
    patchTurnState({ subagents: [makeAgent({ id: 'inspect-me', name: 'reviewer', title: 'Reviewer', goal: 'Review changes', status: 'running', notes: ['raw tool output should stay in the inspector'], tools: [], toolCount: 3 })] })
    return withScreen(<SpawnFleetRoster names={['reviewer']} t={DARK_THEME} />, async ({ screen }) => {
      expectFrame(screen, [], ['raw tool output'])
      await clickText(screen, 'reviewer')
      expect(getOverlayState().agentsInspectId).toBe('inspect-me')
      expect(getOverlayState().agents).toBe(true)
    }, { width: 100, height: 10 })
  })

  it('opens the model picker from the clickable bottom status bar', () =>
    withScreen(<AppLayout {...layoutProps(240)} />, async ({ screen }) => {
      await clickText(screen, 'sonnet-4.6')
      expect(getOverlayState().modelPicker).toBe(true)
    }, { width: 240, height: 64 }))

  it.each([DARK_THEME, LIGHT_THEME])('renders legible composer text in both appearances', theme => {
    patchUiState({ theme })
    return withScreen(<Composer composer={layoutProps(80).composer} />, async ({ screen }) => {
      expectFrame(screen, ['sonnet-4.6'])
      const lum = (hex: string) => {
        const c = [1, 3, 5].map(i => Number.parseInt(hex.slice(i, i + 2), 16) / 255).map(v => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
        return c[0]! * 0.2126 + c[1]! * 0.7152 + c[2]! * 0.0722
      }
      for (const fg of [theme.ds.meta, theme.ds.caption, theme.ds.numeric]) {
        const [hi, lo] = [lum(fg), lum(theme.ds.screen)].sort((a, b) => b - a)
        expect((hi! + 0.05) / (lo! + 0.05)).toBeGreaterThanOrEqual(4.5)
      }
    }, { width: 80, height: 12 })
  })
})
