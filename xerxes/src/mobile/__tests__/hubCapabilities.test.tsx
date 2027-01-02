// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { parseHistoryPage } from '../../client/hubParsers.js'
import { reduceHub } from '../../client/hubStore.js'
import { userInputOf } from '../../client/sessionFold.js'
import { AgentsSheet } from '../components/Agents.js'
import { DiffSheet } from '../components/DiffSheet.js'
import { EffortSheet, GoalSheet, ManageTaskSheet, ModeSheet, ModelSheet } from '../components/TaskSheets.js'
import { hubEvent, liveState, summary, workspace } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

const noop = () => {}

describe('redesigned Mobile Hub & capabilities', () => {
  it('offers New task and live task search on Tasks', () => {
    const html = plain(render(liveState([summary({ id: 's1', title: 'Audit auth', status: 'working' })], [workspace('w1', 'Mac · app')]), '/tasks'))
    for (const s of ['aria-label="New task"', 'aria-label="Search tasks"']) expect(html).toContain(s)
  })
  it('offers quick prompt chips when Xerxes thread is empty and Stop while working', () => {
    const emptyHtml = plain(render({ ...liveState(), supervisor: { phase: 'ready' as const, messages: [], confirmations: [], busy: false } }, '/xerxes'))
    expect(emptyHtml).toContain('What needs me right now?'); expect(emptyHtml).toContain('Summarize active tasks'); expect(emptyHtml).not.toContain('>Stop<')
    const workingHtml = plain(render({ ...liveState(), supervisor: { phase: 'ready' as const, messages: [], confirmations: [], busy: false, working: true } }, '/xerxes'))
    expect(workingHtml).toContain('>Stop<'); expect(workingHtml).toContain('>Working<')
  })
  it('keeps prior work before an in-flight follow-up and out of the live status', () => {
    const html = plain(render({ ...liveState(), supervisor: {
      phase: 'ready', working: true, busy: false, confirmations: [],
      messages: [{ id: 'm', role: 'user', text: 'Any news?', source: 'text', at: '2026-01-01T10:01:00Z' }],
      steps: [{ id: 'a', turnId: 't', kind: 'say', text: 'Earlier progress', state: 'done', at: '2026-01-01T10:00:00Z' }],
    } }, '/xerxes'))
    expect(html).toMatch(/<details class="thread-progress">.*Earlier progress.*Any news\?/s)
    expect(html.match(/Earlier progress/g)).toHaveLength(1)
  })
  it('renders Machines and devices, with Sign out only for other devices', () => {
    const state = {
      ...liveState([], [workspace('w1', 'Mac · app', 'online'), workspace('w2', 'GPU Box', 'offline')]),
      devices: {
        phase: 'ready' as const, canRevokeAll: true,
        list: [
          { id: 'dev_me', userId: 'u1', displayName: 'Erfan', label: 'This iPhone', status: 'active', createdAt: null, lastSeenAt: null, revokedAt: null, current: true },
          { id: 'dev_old', userId: 'u1', displayName: 'Erfan', label: 'Old iPad', status: 'active', createdAt: null, lastSeenAt: null, revokedAt: null, current: false },
        ],
      },
    }
    const html = plain(render(state, '/devices'))
    expect(html.match(/>Sign out</g)).toHaveLength(1)
    for (const s of ['1 of 2 workspaces online', 'Mac · app', 'GPU Box', '>Offline<', 'This iPhone', 'This device', 'Old iPad']) expect(html).toContain(s)
  })
  it('renders the responsive desktop sidebar rail with offline safety, and a task screen with Back', () => {
    const state = liveState(
      [summary({ id: 's1', workspaceId: 'w1', title: 'Local task', status: 'working' }), summary({ id: 's2', workspaceId: 'w2', title: 'Offline remote task', status: 'idle' })],
      [workspace('w1', 'Mac · app', 'online'), workspace('w2', 'TPU Box', 'offline')],
    )
    const inboxHtml = plain(render(state, '/'))
    for (const s of ['class="app-sidebar"', 'class="app-rail"', 'Local task', 'Offline remote task', 'href="/w/w1/s/s1"']) expect(inboxHtml).toContain(s)
    expect(inboxHtml).not.toContain('href="/w/w2/s/s2"')
    const opened = reduceHub(reduceHub(state, { type: 'select', workspaceId: 'w1', sessionId: 's1' }), { type: 'sessionReady', workspaceId: 'w1', sessionId: 's1' })
    const taskHtml = plain(render(opened, '/w/w1/s/s1'))
    for (const s of ['aria-label="Back"', 'class="task-page"', 'data-view="detail"', 'aria-label="Task details"', 'class="composer-bar"', 'aria-label="Attach photo"', 'class="live-working"', 'xerxes-dot-grid']) expect(taskHtml).toContain(s)
  })
  it('lists active tasks first, then finished ones by day', () => {
    const w = [workspace('w1', 'Mac · app', 'online')]
    const s2 = summary({ id: 's2', workspaceId: 'w1', title: 'Finished chat', status: 'idle' }), s3 = summary({ id: 's3', workspaceId: 'w1', title: 'Older chat', status: 'idle' })
    const mixedHtml = plain(render(liveState([summary({ id: 's1', workspaceId: 'w1', title: 'Active task', status: 'working' }), s2, s3], w), '/tasks'))
    expect(mixedHtml.indexOf('Active task')).toBeGreaterThan(-1); expect(mixedHtml.indexOf('>Active task<')).toBeLessThan(mixedHtml.indexOf('>Finished chat<'))
    expect(mixedHtml).toMatch(/aria-label="(Today|Yesterday)"/)
    const idleHtml = plain(render(liveState([s2, s3], w), '/tasks'))
    expect(idleHtml).not.toContain('aria-label="Active tasks"'); expect(idleHtml).toContain('Finished chat')
  })
  it('renders published ACP/native models, reasoning efforts, modes, diff sheet, task management, and active subagent controls', () => {
    const taskOptions = {
      phase: 'ready' as const,
      options: {
        models: [{ profile: 'antigravity', model: 'gemini-4-neon', label: 'Gemini 4 Neon' }, { profile: 'antigravity', model: 'claude-opus-4-6', label: 'Claude Opus 4.6' }],
        efforts: [{ effort: 'low', label: 'Low', description: 'Fast replies' }, { effort: 'high', label: 'High', description: 'Deep reasoning' }],
        modes: [{ id: 'default', label: 'Default', description: 'Standard coding' }, { id: 'plan', label: 'Plan', description: 'Plan before edits' }],
        effective: { model: 'gemini-4-neon', effort: 'high', mode: 'plan' }, acp: { agentId: 'antigravity', name: 'Antigravity', connected: true },
      },
    }
    const modelHtml = renderEl(<ModelSheet workspace={workspace('w1', 'Mac')} options={taskOptions} field={{ effective: 'gemini-4-neon', phase: 'idle' }} canChange onChoose={noop} onClose={noop} />)
    for (const s of ['Gemini 4 Neon', 'Claude Opus 4.6', 'Runtime: Antigravity']) expect(modelHtml).toContain(s)
    expect(modelHtml).not.toContain('did not publish a list of models')
    const effortHtml = renderEl(<EffortSheet workspace={workspace('w1', 'Mac')} options={taskOptions} field={{ effective: 'high', phase: 'idle' }} canChange onChoose={noop} onClose={noop} />)
    for (const s of ['Low', 'High', 'Deep reasoning']) expect(effortHtml).toContain(s)
    expect(effortHtml).not.toContain('Hub has no command')
    const modeHtml = renderEl(<ModeSheet options={taskOptions} field={{ effective: 'plan', phase: 'idle' }} canChange onChoose={noop} onClose={noop} />)
    expect(modeHtml).toContain('Default'); expect(modeHtml).toContain('Plan')
    const manageHtml = renderEl(<ManageTaskSheet title="Audit auth" running={false} canChange onRename={async () => ({ ok: true })} onDelete={async () => ({ ok: true })} onClose={noop} />)
    expect(manageHtml).toContain('Save title'); expect(manageHtml).toContain('Delete task')
    const diffHtml = renderEl(<DiffSheet diff={{ phase: 'ready', result: { kind: 'ok', diff: { files: 1, insertions: 2, deletions: 1, truncated: false, untracked: ['new-file.ts'], untrackedTruncated: false, lines: [{ kind: 'file', text: 'diff --git a/src/app.ts b/src/app.ts' }, { kind: 'hunk', text: '@@ -1,2 +1,3 @@' }, { kind: 'del', text: '-old line' }, { kind: 'add', text: '+new line 1' }, { kind: 'add', text: '+new line 2' }] } } }} onRefresh={noop} onClose={noop} />)
    for (const s of ['src/app.ts', '+2', '-1', 'new-file.ts']) expect(diffHtml).toContain(s)
    const agent = { id: 'a1', name: 'research', title: 'Audit', status: 'running' as const }
    const runningAgentHtml = renderEl(<AgentsSheet agents={{ phase: 'ready', rows: [agent] }} detail={{ phase: 'ready', agentId: 'a1', agent, steps: [], truncated: false }} now={Date.parse('2026-10-21T12:00:00Z')} canMutate onOpen={noop} onBack={noop} onRetryList={noop} onRetryDetail={noop} onSteerAgent={async () => ({ ok: true })} onInterruptAgent={async () => ({ ok: true })} onClose={noop} />)
    expect(runningAgentHtml).toContain('Message this agent'); expect(runningAgentHtml).toContain('Stop agent')
  })
  it('treats a folder without git as normal, and a git failure as an error', () => {
    const sheet = (message: string) => renderEl(<DiffSheet diff={{ phase: 'ready', result: { kind: 'error', message } }} onRefresh={noop} onClose={noop} />)
    const plainFolder = sheet('not a git repository — the diff viewer needs a git worktree')
    expect(plainFolder).toContain('No change history here'); expect(plainFolder).not.toContain('role="alert"'); expect(plainFolder).not.toContain('worktree')
    const failed = sheet('could not run git: spawn failed')
    expect(failed).toContain('role="alert"'); expect(failed).toContain('could not run git: spawn failed')
  })
  it('says None when a task has no goal', () => {
    const html = renderEl(<GoalSheet field={{ phase: 'idle' }} canChange onSave={noop} onClose={noop} />)
    expect(html).toContain('Current goal: <strong>None</strong>'); expect(html).not.toContain('not reported')
  })
  it('counts omitted image placeholders cleanly and deduplicates multi-image user bubbles across live and history', () => {
    const content = [{ type: 'text', text: 'Check all 3 screenshots' }, { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } }, { type: 'text', text: '[image omitted: 146 KB]' }, { type: 'text', text: '[image omitted: 132 KB]' }]
    const parsedInput = userInputOf(content)
    expect([parsedInput.text, parsedInput.images, parsedInput.imageUrls.length]).toEqual(['Check all 3 screenshots', 3, 1])
    let state = reduceHub(liveState([summary({ id: 's1', title: 'Images', status: 'working' })], [workspace('w1', 'Mac')]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    state = reduceHub(state, { type: 'events', events: [hubEvent('turn_begin', { user_input: 'Check all 3 screenshots', image_count: 3 })] })
    const throughIds = state.selected!.tail.blocks.map(b => b.id)
    const page = parseHistoryPage({ history: { actions: [{ id: 'act-1', messages: [{ role: 'user', content }] }], has_more: false } })
    state = reduceHub(state, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page, throughIds })
    const userBlocks = [...state.selected!.older, ...state.selected!.tail.blocks].filter(b => b.kind === 'user')
    expect(userBlocks).toHaveLength(1); expect([userBlocks[0]!.text, userBlocks[0]!.images]).toEqual(['Check all 3 screenshots', 3])
  })
})
