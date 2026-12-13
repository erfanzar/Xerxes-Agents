// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it } from 'vitest'

import { clearSpawnHistory, pushSnapshot } from '../app/spawnHistoryStore.js'
import { resetToolStepVisibility, toggleToolStep } from '../app/toolStepStore.js'
import { patchTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { subagentCardAccent, subagentCardModel, subagentCardRowCount, subagentCardRows } from '../lib/subagentCards.js'
import { buildToolTrailLine } from '../lib/text.js'
import { MessageLine, SpawnFleetRoster, thinkingHeaderLabel } from '../opentui/messageLine.js'
import { resetShimmerClockForTests } from '../opentui/shimmerText.js'
import { DEFAULT_THEME, themeForMode } from '../theme.js'
import type { SubagentProgress } from '../types.js'
import { advanceTimers, expectFrame, frameText, withFakeTimers, withScreen } from './support/overlayRenderHarness.js'

const theme = themeForMode(DEFAULT_THEME, 'code')
const base = { depth: 0, id: 'child', index: 0, notes: [], parentId: null, taskCount: 1, thinking: [], toolCount: 0, tools: [] } satisfies Partial<SubagentProgress>
const researcher: SubagentProgress = { ...base, goal: 'survey token-parse patterns in the repo', id: 'researcher-2', inputTokens: 8200, name: 'researcher', notes: ['reading src/session/tokenCache.ts'], status: 'running', toolCount: 3 }
const tester: SubagentProgress = { ...base, goal: 'flaky-test triage', id: 'tester-3', inputTokens: 21000, name: 'tester#3', outputTokens: 700, status: 'completed', summary: 'retry budget exhausted by clock skew; fix queued', toolCount: 9 }

describe('spawn fleet roster', () => {
  afterEach(() => { clearSpawnHistory(); resetToolStepVisibility(); resetTurnState(); resetUiState() })

  it('shows actual verdicts for comma-rich titles when explicitly expanded', () => {
    const titles = ['SFT, embedding, reward, PRM trainers', 'On-policy/seq KD, GOLD, SSD']
    const agents: SubagentProgress[] = titles.map((title, i) => ({ ...base, id: `comma-${i}`, name: 'subagent', title, goal: '', status: i ? 'running' : 'completed' }))
    const line = `Spawn Agents("2 agents: ${titles.join(', ')}") ✓`
    toggleToolStep(`comma:${line}`)
    return withScreen(<MessageLine msgKey="comma" msg={{ kind: 'trail', role: 'system', subagents: agents, text: '', tools: [line] }} t={theme} />, async ({ screen }) => {
      expectFrame(screen, [`${titles[0]} · completed`, `${titles[1]} · running`], ['queued', 'status unavailable'])
    }, { width: 220, height: 65 })
  })

  it('paints one status row per spawned agent in SpawnFleetRoster with unified Braille spinner on working rows', () => {
    const done: SubagentProgress = { ...base, goal: '', id: 'a1', name: 'alpha', status: 'completed' }
    const dead: SubagentProgress = { ...base, goal: '', id: 'a2', name: 'beta', status: 'failed' }
    return withScreen(<box flexDirection="column"><SpawnFleetRoster archived={[done, dead]} names={['alpha', 'beta', 'gamma']} t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, ['  ● alpha · completed', '  ● beta · failed', '  ○ gamma · status unavailable'], ['⎿'])
    }, { height: 20, width: 80 })
  })

  it('animates working rows in SpawnFleetRoster using the unified lockstep Braille spinner', () => withFakeTimers(async () => {
    resetShimmerClockForTests()
    const structure: SubagentProgress = { ...base, goal: '', id: 'structure', name: 'structure-analyzer', status: 'completed', title: 'Analyze structure' }
    const security: SubagentProgress = { ...base, goal: '', id: 'security', name: 'security-analyzer', status: 'failed', title: 'Audit security' }
    const testerAgent: SubagentProgress = { ...base, durationSeconds: 20, goal: '', id: 'tester', name: 'test-analyzer', notes: ['running focused tests'], status: 'running', title: 'Test behavior' }
    patchUiState({ sid: 'reattached-session' }); pushSnapshot([structure, security], { sessionId: 'reattached-session' }); patchTurnState({ subagents: [testerAgent] })
    await withScreen(<SpawnFleetRoster names={['Analyze structure', 'Audit security', 'Test behavior']} t={theme} />, async ({ screen }) => {
      const frame = frameText(screen)
      expectFrame(frame, ['● structure-analyzer · completed', '● security-analyzer · failed', 'test-analyzer · running [20s]'])
      const activeGlyph = frame.match(/([⣿⣷⣯⣟⡿⢿⣻⣽]) test-analyzer/u)?.[1]
      expect(activeGlyph).toBeTruthy()
      await advanceTimers(screen, 150)
      const nextGlyph = frameText(screen).match(/([⣿⣷⣯⣟⡿⢿⣻⣽]) test-analyzer/u)?.[1]
      expect(nextGlyph).toBeTruthy(); expect(nextGlyph).not.toBe(activeGlyph)
    }, { height: 12, width: 100 })
  }))

  it('does not duplicate spawned-agent rosters inline in collapsed chat tool runs (bottom dock owns live agents)', () => {
    patchTurnState({ subagents: [{ ...base, durationSeconds: 20, goal: '', id: 'tester', name: 'test-analyzer', status: 'running', title: 'Test behavior' }] })
    const tools = [
      buildToolTrailLine('ReadFile', 'README.md', false, '', 0.1),
      buildToolTrailLine('SpawnAgents', '3 agents: Analyze structure, Audit security, Test behavior', false, '', 184.3),
      buildToolTrailLine('TaskList', '', false, '', 0.1), buildToolTrailLine('ReadFile', 'package.json', false, '', 0.1),
    ]
    return withScreen(<MessageLine msg={{ kind: 'trail', role: 'system', text: '', tools }} t={theme} />, async ({ screen }) => {
      expectFrame(screen, ['Used 4 tools'], ['test-analyzer · running', 'structure-analyzer'])
    }, { height: 20, width: 100 })
  })

  it('keeps other tool rows roster-free', () =>
    withScreen(<box flexDirection="column"><MessageLine msg={{ kind: 'trail', role: 'system', text: '', tools: ['Bash("bun test") ✓'] }} t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, ['Bash'], ['⬢', '◇'])
    }, { height: 8, width: 60 }))
})

describe('subagent card model', () => {
  it('keeps each card at three lines or fewer', () => {
    expect(subagentCardRowCount(researcher)).toBe(3); expect(subagentCardRowCount(tester)).toBe(3); expect(subagentCardRows([researcher, tester])).toBe(6)
  })
  it('counts nothing for an absent tree', () => { expect(subagentCardRows(undefined)).toBe(0); expect(subagentCardRows([])).toBe(0) })
  it('formats the budget line from tokens and tools', () => {
    expect(subagentCardModel(researcher).budget).toBe('8.2k tok · 3 tools'); expect(subagentCardModel(tester).budget).toBe('22k tok · 9 tools')
  })
  it('shows latest activity while running and a result sentence when done', () => {
    const running = subagentCardModel(researcher), done = subagentCardModel(tester)
    expect(running.activity).toBe('reading src/session/tokenCache.ts'); expect(running.result).toBe('')
    expect(done.activity).toBe(''); expect(done.result).toBe('Result: retry budget exhausted by clock skew; fix queued')
  })
  it('derives the headline from the name and the summary from the task', () => {
    const model = subagentCardModel(researcher)
    expect(model.headline).toBe('researcher'); expect(model.summary).toBe('Survey Token Parse Patt…')
  })
  it('never repeats the derived title as the summary', () => {
    const model = subagentCardModel({ ...base, goal: 'audit the runtime', id: 'solo', status: 'running' })
    expect(model.headline).toBe('Audit The Runtime'); expect(model.summary).toBe('')
  })
  it('maps statuses to the agent-panel voice colours', () => {
    expect(subagentCardAccent('running', theme)).toBe(theme.ds.working); expect(subagentCardAccent('queued', theme)).toBe(theme.ds.working)
    expect(subagentCardAccent('completed', theme)).toBe(theme.ds.done)
    expect(subagentCardAccent('failed', theme)).toBe(theme.ds.failed); expect(subagentCardAccent('interrupted', theme)).toBe(theme.ds.failed)
  })
})

describe('inline card rendering', () => {
  afterEach(() => { clearSpawnHistory(); resetTurnState(); resetUiState() })

  it('omits duplicate inline subagent cards from chat trails (shown in bottom dock & F6 panel instead)', () =>
    withScreen(<box flexDirection="column"><MessageLine msg={{ kind: 'trail', role: 'system', text: '', subagents: [researcher, tester] }} t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, [], ['researcher', 'tester#3']); await screen.waitForVisualIdle()
    }, { height: 16, width: 80 }))

  it('/details hidden also keeps chat free of inline subagent cards', () => {
    patchUiState({ detailsMode: 'hidden', detailsModeCommandOverride: true })
    return withScreen(<box flexDirection="column"><MessageLine msg={{ kind: 'trail', role: 'system', text: '', subagents: [researcher] }} t={theme} /></box>, async ({ screen }) => {
      expectFrame(screen, [], ['researcher'])
    }, { height: 10, width: 80 })
  })
})

describe('thinking header', () => {
  it('renders quiet past-tense Thought when finished and Thinking… only when active', () => {
    expect(thinkingHeaderLabel({ expanded: false })).toBe('○ Thought')
    expect(thinkingHeaderLabel({ expanded: true })).toBe('○ Thought')
    expect(thinkingHeaderLabel({ active: true, expanded: false })).toBe('○ Thinking…')
  })
  it('reports the thinking duration when one is known', () => {
    expect(thinkingHeaderLabel({ durationSeconds: 6, expanded: false })).toBe('○ Thought for 6s')
    expect(thinkingHeaderLabel({ durationSeconds: 75, expanded: true })).toBe('○ Thought for 1m 15s')
    expect(thinkingHeaderLabel({ durationSeconds: -3, expanded: false })).toBe('○ Thought for 0s')
  })
})
