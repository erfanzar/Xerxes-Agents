// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, Profiler } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { adjustPanelWidth, resetPanelWidth } from '../app/panelSizeStore.js'
import { agentContentWidth, agentSidebarWidth, shouldMountAgentSidebar } from '../domain/agentPanelLayout.js'
import {
  AgentPanel, AgentPanelHotkey, AgentPanelOverlay, collectAgentPanelRecords,
  formatAgentToolCall, sanitizeAgentSummary, shortAgentTitle, shouldShowAgentSidebar
} from '../opentui/agentPanel.js'
import { DEFAULT_THEME } from '../theme.js'
import {
  advanceTimers, clickText, expectFrame, makeAgentPanelFixtures, pressEscape, pressKey, pressKeys,
  type RenderOptions, type RenderScreen, settle, typeText, waitForFrame, withFakeTimers, withGateway, withScreen
} from './support/overlayRenderHarness.js'

const { agent, auditAgent, snapshot } = makeAgentPanelFixtures()
const withOverlay = (
  props: Partial<React.ComponentProps<typeof AgentPanelOverlay>>,
  fn: (ctx: { screen: RenderScreen; rpc: ReturnType<typeof vi.fn> }) => Promise<void>,
  opts: RenderOptions = {}
) => withGateway(
  <AgentPanelOverlay history={[]} liveAgents={[]} onClose={() => undefined} t={DEFAULT_THEME} {...props} />,
  async ({ screen, rpc }) => fn({ screen, rpc }),
  { width: 96, height: 34, ...opts }
)

describe('agent panel model', () => {
  it('keeps explicit agent titles short and strips runtime id suffixes', () => {
    const title = shortAgentTitle(agent({ title: 'runtime-policy-audit#019f5f030000' }))
    expect(title).toBe('Runtime Policy Audit')
    expect(title.length).toBeLessThanOrEqual(24)
    expect(shortAgentTitle(agent({ goal: 'Review provider routing and authentication boundaries', title: undefined }))).toBe('Review Provider Routing…')
  })

  it('combines live and archived agents once and resolves creator hierarchy', () => {
    const parent = agent({ id: 'parent', name: 'runtime-audit', status: 'running' })
    const child = agent({ creatorId: 'parent', depth: 1, id: 'child', name: 'policy-review', parentId: 'parent' })
    const rows = collectAgentPanelRecords([parent], [snapshot([parent, child])])
    expect(rows).toHaveLength(2)
    expect(rows[0]).toMatchObject({ archived: false, childCount: 1, creatorTitle: 'Xerxes', title: 'Runtime Audit' })
    expect(rows[1]).toMatchObject({ archived: true, creatorTitle: 'Runtime Audit', title: 'Policy Review' })
  })

  it('unmounts the rail while the overlay is open so agents are not listed twice', () => {
    expect([shouldMountAgentSidebar(160, 4, false), shouldMountAgentSidebar(160, 4, true), shouldShowAgentSidebar(160, 4)]).toEqual([true, false, true])
  })

  it('keeps the sidebar at zero width until an agent is actually tracked', () => {
    expect([shouldShowAgentSidebar(95, 4), shouldShowAgentSidebar(96, 0), shouldShowAgentSidebar(96, 1), shouldShowAgentSidebar(120, 1)]).toEqual([false, false, false, true])
    expect([agentSidebarWidth(120), agentContentWidth(96, 0), agentContentWidth(96, 1), agentContentWidth(100, 4), agentContentWidth(120, 4, false), agentContentWidth(120, 4, true, 60)]).toEqual([30, 96, 96, 100, 120, 84])
  })
})

describe('OpenTUI agent panel', () => {
  it('switches to a single inspector when the panel is narrowed on a wide terminal', async () => {
    resetPanelWidth()
    try {
      await withOverlay({ liveAgents: [agent({ status: 'running' })] }, async ({ screen }) => {
        expectFrame(screen, ['FILES TOUCHED'])
        act(() => adjustPanelWidth(-40))
        await settle(screen)
        expectFrame(screen, [], ['FILES TOUCHED'])
        await pressKey(screen, 'RETURN')
        expectFrame(screen, ['FILES TOUCHED', 'Esc back'])
      }, { width: 280, height: 48 })
    } finally { resetPanelWidth() }
  })

  it('folds completed agents until the summary is opened', async () => {
    await withScreen(<box height="100%" width="100%"><AgentPanel history={[snapshot([auditAgent()])]} liveAgents={[]} t={DEFAULT_THEME} /></box>, async ({ screen }) => {
      expectFrame(screen, ['Completed · 1'], ['Policy Audit'])
      await clickText(screen, 'Completed · 1')
      expectFrame(screen, ['Policy Audit', '12s · 1.5k tok', 'Found and documented the missing policy guard.'], ['policy · read-only audit'])
    }, { width: 72, height: 24 })
  })

  it('inspects one agent on Enter and returns to the list on Esc', async () => {
    const started = Date.now() - 10_000
    const parent = auditAgent({
      status: 'running', summary: undefined,
      toolCalls: [
        { endedAt: started + 2_400, id: 'call-1', name: 'ReadFile', ok: true, preview: 'src/auth/policy.ts', startedAt: started },
        { id: 'call-2', name: 'Grep', startedAt: Date.now() - 1_000 }
      ]
    })
    let closed = false
    await withOverlay({ liveAgents: [parent], onClose: () => { closed = true } }, async ({ screen }) => {
      expectFrame(screen, ['1.5k tok'])
      await pressKey(screen, 'RETURN')
      expectFrame(screen, ['Agent', '1.2k in · 340 out · 90 reasoning · 2 API calls', 'TOOL CALLS · 2', 'Read', 'src/auth/policy.ts', /2\.4s/, 'running…'], ['✦ Agent'])
      await pressEscape(screen)
      expect(closed).toBe(false)
      expectFrame(screen, ['Agent View'])
      await pressEscape(screen)
      expect(closed).toBe(true)
    })
  })

  it('opens straight into the agent a rail click named', async () => {
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [auditAgent({ status: 'running', summary: undefined })] }, async ({ screen }) => {
      expectFrame(screen, ['Agent ', 'TOOL CALLS'], ['✦ Agent'])
    }, { height: 30 })
  })

  it.each([96, 160, 280])('scrolls the inspector to its own policy and files at %i columns', async width => {
    await withOverlay({ liveAgents: [auditAgent()] }, async ({ screen }) => {
      await pressKeys(screen, ['RETURN', 'END'])
      expectFrame(screen, ['FILES TOUCHED', '+policy.ts', 'session.ts', 'rules · read-only audit, no network', 'access · ReadFile, Grep'])
    }, { width })
  })

  it('renders no sidebar surface before any agent activity', async () => {
    await withScreen(<box height="100%" width="100%"><AgentPanel history={[]} liveAgents={[]} t={DEFAULT_THEME} /><text>full-width workspace</text></box>, async ({ screen }) => {
      expectFrame(screen, ['full-width workspace'], ['Agent View', 'No agents yet'])
    }, { width: 72, height: 8 })
  })

  it('reports an archived interrupted row as done rather than live', async () => {
    await withScreen(<box height="100%" width="100%"><AgentPanel history={[snapshot([agent({ status: 'interrupted' })])]} liveAgents={[]} t={DEFAULT_THEME} /></box>, async ({ screen }) => {
      expectFrame(screen, ['interrupted'], ['live'])
    }, { width: 72, height: 12 })
  })

  it('does not schedule periodic commits while live-agent props stay stable', async () => {
    await withFakeTimers(async () => {
      let commits = 0
      const liveAgents = [agent({ status: 'running' })]
      await withScreen(<Profiler id="stable-agent-panel" onRender={() => commits++}><AgentPanel history={[]} liveAgents={liveAgents} t={DEFAULT_THEME} /></Profiler>, async ({ screen }) => {
        const initialCommits = commits
        await advanceTimers(screen, 650)
        expect(initialCommits).toBeGreaterThan(0)
        expect(commits).toBe(initialCommits)
      }, { width: 72, height: 18 })
    })
  })

  it('toggles the keyboard-accessible panel with F6', async () => {
    const transitions: boolean[] = []
    await withScreen(<box><AgentPanelHotkey disabled={false} onToggle={o => transitions.push(o)} open={false} /><text>ready</text></box>, async ({ screen }) => {
      await pressKey(screen, 'F6')
      expect(transitions).toEqual([true])
    }, { width: 30, height: 4 })
  })

  it('toggles the panel with Shift+F6 in both terminal encodings', async () => {
    const transitions: boolean[] = []
    await withScreen(<box><AgentPanelHotkey disabled={false} onToggle={o => transitions.push(o)} open={false} /><text>ready</text></box>, async ({ screen }) => {
      await pressKey(screen, 'F6', { shift: true })
      expect(transitions).toEqual([true])
      act(() => { screen.renderer.stdin.emit('data', Buffer.from('\x1b[57381u')) })
      await settle(screen)
      expect(transitions).toEqual([true, true])
    }, { width: 30, height: 4, kittyKeyboard: true })
  })

  it.each([40, 120])('keeps the close hint visible on a populated %i-column agent panel', async width => {
    const many = Array.from({ length: 10 }, (_, i) => agent({ id: `agent-${i}`, status: 'running', title: `Deep Read Subsystem ${i}` }))
    await withOverlay({ liveAgents: many }, async ({ screen }) => {
      const frame = expectFrame(screen, ['Esc close', ...(width >= 120 ? ['10 working'] : [])])
      expect(frame.split('\n').filter(r => r.trim()).length).toBeLessThanOrEqual(40)
    }, { width, height: 40 })
  })

  it('scrolls the default selection into view when it sits below the fold', async () => {
    const many = [...Array.from({ length: 9 }, (_, i) => agent({ id: `ok-${i}`, status: 'completed', title: `Healthy Worker ${i}` })), agent({ id: 'boom', status: 'failed', title: 'Crashed Worker' })]
    await withOverlay({ liveAgents: many }, async ({ screen }) => {
      await settle(screen)
      expectFrame(await waitForFrame(screen, 'Crashed Worker'), ['Crashed Worker'])
    }, { width: 90, height: 30 })
  })

  it('presents the cohesive borderless agent panel: ruled header, section captions, borderless 2-line rows', async () => {
    const many = [
      agent({ id: 'wait-1', notes: ['Asks: proceed?'], status: 'waiting', title: 'Flaky Triage' }),
      agent({ id: 'run-1', status: 'running', title: 'Migration Scripts' }),
      agent({ id: 'done-1', status: 'completed', summary: 'Audited the cron leases.', title: 'Cron Audit' })
    ]
    await withOverlay({ liveAgents: many }, async ({ screen }) => {
      expectFrame(screen, [
        'Agent View', '3 agents · 1 working', 'live', 'NEEDS INPUT · 1', 'WORKING · 1',
        'READY TO REVIEW · 1', '─', '⌃b/⌃f page  ↑↓ select  Enter inspect  Esc close'
      ], ['✦ Agent', '╭', '╰'])
    }, { width: 110, height: 36 })
  })

  it.each([[100, 30], [280, 80], [40, 16]])('renders the empty agent view full-screen borderless at %ix%i', async (width, height) => {
    let closed = false
    await withOverlay({ onClose: () => { closed = true } }, async ({ screen }) => {
      expectFrame(screen, ['No agents yet', 'Delegated work appears here.', 'F6 / Esc close'], ['╭', '╰', 'chats', 'retry', 'Enter inspect'])
      await pressEscape(screen)
      expect(closed).toBe(true)
    }, { width, height })
  })

  it('prints the inspector cost once even when the daemon reports dollars', async () => {
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [auditAgent({ costUsd: 0.041 })] }, async ({ screen }) => {
      await pressKey(screen, 'END')
      expect(screen.captureCharFrame().match(/\$0\.0410/g)).toHaveLength(1)
    })
  })

  it('closes the narrow overlay with its advertised F6 key', async () => {
    let closed = 0
    await withOverlay({ onClose: () => closed++ }, async ({ screen }) => {
      expectFrame(screen, ['No agents yet'])
      await pressKey(screen, 'F6')
      expect(closed).toBe(1)
    }, { width: 20, height: 10 })
  })

  it('advertises cancel in the inspector footer when a gateway is connected', async () => {
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [agent({ status: 'running', summary: undefined })] }, async ({ screen }) => {
      expectFrame(screen, ['c cancel  Esc back'], ['space'])
    }, { height: 30, rpc: vi.fn() })
  })

  it('cancels the inspected agent through the subagent.interrupt path', async () => {
    const rpc = vi.fn(async () => ({ found: true, subagent_id: 'agent-1' }))
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [agent({ status: 'running', summary: undefined })] }, async ({ screen }) => {
      await typeText(screen, 'c')
      expect(rpc).toHaveBeenCalledWith('subagent.interrupt', { task: 'agent-1' })
      await pressKey(screen, 'END')
      expectFrame(screen, ['cancel accepted'])
    }, { height: 30, rpc })
  })

  it('refuses to cancel an agent that already reached a terminal state', async () => {
    const rpc = vi.fn(async () => ({ found: true }))
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [auditAgent()] }, async ({ screen }) => {
      await typeText(screen, 'c')
      expect(rpc).not.toHaveBeenCalled()
      await pressKey(screen, 'END')
      expectFrame(screen, ['cannot cancel: agent already completed'])
    }, { height: 30, rpc })
  })

  it('surfaces a failed cancel request instead of inventing success', async () => {
    const rpc = vi.fn(async () => { throw new Error('Native Bun daemon does not implement subagent.interrupt.') })
    await withOverlay({ initialInspectId: 'agent-1', liveAgents: [agent({ status: 'running', summary: undefined })] }, async ({ screen }) => {
      await typeText(screen, 'c')
      await pressKey(screen, 'END')
      expectFrame(screen, ['cancel unavailable: Native Bun daemon does not implement subagent.interrupt.'])
    }, { height: 30, rpc })
  })
})

it('shows the assigned model, profile and reasoning effort in the agent inspector', async () => {
  await withOverlay({ liveAgents: [agent({ model: 'chosen-model', providerProfile: 'work-profile', reasoningEffort: 'high' })] }, async ({ screen }) => {
    expectFrame(screen, ['chosen-model', 'profile work-profile', 'effort high'])
  }, { width: 160, height: 40 })
})

it('renders the Simurgh crest and visual Roster strip and inspects an agent when its sprite is clicked', async () => {
  const liveAgents = [
    auditAgent({ id: 'a-run', status: 'running', summary: undefined, title: 'Parser Worker' }),
    auditAgent({ id: 'a-wait', notes: ['Need confirmation'], status: 'waiting', summary: undefined, title: 'Deploy Guard' }),
    auditAgent({ id: 'a-done', durationSeconds: 14, status: 'completed', title: 'Lint Check' })
  ]
  await withOverlay({ liveAgents }, async ({ screen }) => {
    const frame = expectFrame(screen, [/[▀▄█]/, 'Roster · 3 agents · 1 working', '● working', '○ waiting', '✓ done', '14s · 3 tools'])
    const lines = frame.split('\n')
    const y = lines.findIndex(l => l.includes('Lint Check') && l.includes('Parser Worker'))
    expect(y).toBeGreaterThan(-1)
    await act(async () => screen.mockMouse.click(lines[y]!.indexOf('Lint Check') + 2, y))
    await settle(screen)
    expectFrame(screen, ['Agent', 'Lint Check', 'TOOL CALLS', 'Esc back'])
  }, { width: 110, height: 36 })
})

it('sanitizes raw JSON/table summaries and formats inspector tool calls & Markdown results cleanly', async () => {
  expect(formatAgentToolCall('GrepTool', 'path=xerxes/src/tools/codingTools.ts, pattern=registry\\.reg')).toEqual({ label: 'Grep', target: 'codingTools.ts' })
  expect(formatAgentToolCall('ApplyPatchTool', 'patch=*** Begin Patch *** Update File: xerxes/src/context/headroom.ts')).toEqual({ label: 'Apply Patch', target: 'headroom.ts' })
  expect(formatAgentToolCall('check_command', 'proc_id=6eff9cd2bd99, wait_ms=60000, max_output_chars=2500')).toEqual({ label: 'Check Command', target: 'waiting 60s' })
  expect(formatAgentToolCall('ReadFileTool', 'file_path=xerxes/src/tools/codingTools.ts, offset=1415, limit=40')).toEqual({ label: 'Read', target: 'codingTools.ts' })
  expect(formatAgentToolCall('exec_command', 'cmd=git, args=diff --check -- xerxes/src/context/headroom.ts')).toEqual({ label: 'Bash', target: 'git diff --check -- xerxes/src/context/headroom.ts' })
  expect(sanitizeAgentSummary('✓ exec_command — {"command":["bun","test","./test/codingToolsAudit.test.ts"]}')).toBe('Bash bun test ./test/codingToolsAudit.test.ts')
  expect(sanitizeAgentSummary('Two names lacked useful hints:\n| Foreign | New hint |\n|---|---|\n| `LS` | `List` |')).toBe('Two names lacked useful hints.')

  const started = Date.now() - 5_000
  const polished = auditAgent({
    agentType: 'coder', goal: 'Repo: /workspace/xerxes (Bun-only strict TypeScript)', model: 'gpt-6.2-astra',
    providerProfile: 'codex-Omid', reasoningEffort: 'medium',
    summary: '## Summary\nRechecked `apply_diff` and **verified** `headroom.ts`.', title: 'Audit Compaction Tool',
    toolCalls: [
      { endedAt: started + 2, id: 'c1', name: 'GrepTool', ok: true, preview: 'path=xerxes/src/tools/codingTools.ts, pattern=reg', startedAt: started },
      { endedAt: started + 7, id: 'c2', name: 'ApplyPatchTool', ok: true, preview: 'patch=*** Begin Patch *** Update File: xerxes/src/context/headroom.ts', startedAt: started },
      { endedAt: started + 7400, id: 'c3', name: 'check_command', ok: true, preview: 'proc_id=6eff9cd2bd99, wait_ms=60000', startedAt: started }
    ]
  })
  await withOverlay({ liveAgents: [polished] }, async ({ screen }) => {
    const frame = await waitForFrame(screen, f => f.includes('Grep') && !f.includes('## Summary'))
    expectFrame(frame, [
      'Grep', 'codingTools.ts', 'Apply Patch', 'headroom.ts', 'Check Command', 'waiting 60s',
      'coder · gpt-6.2-astra', 'profile codex-Omid · effort medium'
    ], ['╭', 'GrepTool', 'ApplyPatchTool', 'proc_id=', '## Summary', '`apply_diff`'])
  }, { width: 160, height: 38 })
})

it('renders full Markdown tables in RESULT without raw pipe separators or mid-word truncation', async () => {
  const longSuffix = 'The regression test verifies both calls fail with a hint when the target is visible, fail without a hint when hidden, and never leak stale names.'
  const summary = [
    'Two names in the supplied audit list lacked useful hints:', '',
    '| Foreign name | New hint | Confirmed target |', '|---|---|---|',
    '| `LS` | `ListDir` | `fileTools.ts` |', '| `MultiEdit` | `ApplyPatchTool` | `applyPatchTool.ts` |', '',
    `${'Details verified across runtime and UI layers. '.repeat(28)}${longSuffix}`
  ].join('\n')
  await withOverlay({ liveAgents: [auditAgent({ summary, title: 'Audit Foreign Tool Names' })] }, async ({ screen }) => {
    const frame = await waitForFrame(screen, f => f.includes('Two names in the supplied audit list lacked useful hints:') && f.includes('ApplyPatchTool') && f.includes('╭─'))
    expectFrame(frame, ['Two names in the supplied audit list lacked useful hints:', 'Foreign name', 'ListDir', 'MultiEdit', 'ApplyPatchTool', '╭─'], ['|---|---|---|'])
    await pressKeys(screen, ['RETURN', 'END'])
    expectFrame(await waitForFrame(screen, 'never leak stale names.'), ['never leak stale names.'])
  }, { width: 160, height: 48 })
})
