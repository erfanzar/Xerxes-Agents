// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { parseHistoryPage } from '../../client/hubParsers.js'
import { reduceHub } from '../../client/hubStore.js'
import { userInputOf } from '../../client/sessionFold.js'
import { AgentsSheet } from '../components/Agents.js'
import { DiffSheet } from '../components/DiffSheet.js'
import { HubStatusSheet } from '../components/HubStatusSheet.js'
import { EffortSheet, ManageTaskSheet, ModeSheet, ModelSheet } from '../components/TaskSheets.js'
import { ServicesProvider } from '../context.js'
import { hubEvent, liveState, summary, workspace } from './helpers.js'
import { makeServices, render } from './renderHelpers.js'

const plain = (html: string): string => html.replaceAll('<!-- -->', '')

describe('redesigned Mobile Hub & capabilities', () => {
  it('offers New task, Refresh, and live task search on Inbox', () => {
    const state = liveState([summary({ id: 's1', title: 'Audit auth', status: 'working' })], [workspace('w1', 'Mac · app')])
    const html = plain(render(state, '/'))
    expect(html).toContain('>New task<')
    expect(html).toContain('>Refresh<')
    expect(html).toContain('aria-label="Search tasks"')
    expect(html).toContain('aria-label="Hub and paired devices"')
  })

  it('offers quick prompt chips when XERXES thread is empty and Stop while working', () => {
    const empty = { ...liveState(), supervisor: { phase: 'ready' as const, messages: [], confirmations: [], busy: false } }
    const emptyHtml = plain(render(empty, '/xerxes'))
    expect(emptyHtml).toContain('What needs me right now?')
    expect(emptyHtml).toContain('Summarize active tasks')
    expect(emptyHtml).not.toContain('>Stop<')

    const working = { ...liveState(), supervisor: { phase: 'ready' as const, messages: [], confirmations: [], busy: false, working: true } }
    const workingHtml = plain(render(working, '/xerxes'))
    expect(workingHtml).toContain('>Stop<')
    expect(workingHtml).toContain('>Working<')
  })

  it('renders HubStatusSheet with workspaces and paired devices with Revoke only for other devices', () => {
    const base = liveState([], [workspace('w1', 'Mac · app', 'online'), workspace('w2', 'GPU Box', 'offline')])
    const state = {
      ...base,
      devices: {
        phase: 'ready' as const,
        canRevokeAll: true,
        list: [
          { id: 'dev_me', userId: 'u1', displayName: 'Erfan', label: 'This iPhone', status: 'active', createdAt: null, lastSeenAt: null, revokedAt: null, current: true },
          { id: 'dev_old', userId: 'u1', displayName: 'Erfan', label: 'Old iPad', status: 'active', createdAt: null, lastSeenAt: null, revokedAt: null, current: false },
        ],
      },
    }
    const html = plain(renderToStaticMarkup(
      <ServicesProvider services={makeServices(state, '/')}>
        <HubStatusSheet onClose={() => {}} />
      </ServicesProvider>,
    ))
    expect(html).toContain('1 of 2 workspaces reachable')
    expect(html).toContain('Mac · app')
    expect(html).toContain('GPU Box')
    expect(html).toContain('This iPhone')
    expect(html).toContain('This device')
    expect(html).toContain('Old iPad')
    expect(html).toContain('>Revoke<')
  })

  it('renders the responsive desktop sidebar rail with offline safety and task back-to-Inbox navigation', () => {
    const state = liveState(
      [
        summary({ id: 's1', workspaceId: 'w1', title: 'Local task', status: 'working' }),
        summary({ id: 's2', workspaceId: 'w2', title: 'Offline remote task', status: 'idle' }),
      ],
      [workspace('w1', 'Mac · app', 'online'), workspace('w2', 'TPU Box', 'offline')],
    )
    const inboxHtml = plain(render(state, '/'))
    expect(inboxHtml).toContain('class="app-sidebar"')
    expect(inboxHtml).toContain('class="app-rail"')
    expect(inboxHtml).toContain('Local task')
    expect(inboxHtml).toContain('Offline remote task')
    // Offline tasks in the desktop rail must never render as clickable links.
    expect(inboxHtml).not.toContain('href="/w/w2/s/s2"')
    expect(inboxHtml).toContain('href="/w/w1/s/s1"')

    let opened = reduceHub(state, { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    opened = reduceHub(opened, { type: 'sessionReady', workspaceId: 'w1', sessionId: 's1' })
    const taskHtml = plain(render(opened, '/w/w1/s/s1'))
    expect(taskHtml).toContain('aria-label="Back to Inbox"')
    expect(taskHtml).toContain('class="task-page"')
    expect(taskHtml).toContain('data-thread="open"')
    expect(taskHtml).toContain('class="task-capsule"')
    expect(taskHtml).toContain('aria-label="Task controls"')
    expect(taskHtml).toContain('aria-label="Hub and workspaces"')
    expect(taskHtml).toContain('class="composer-bar"')
    expect(taskHtml).toContain('aria-label="Attach photo"')
    expect(taskHtml).toContain('class="live-working"')
    expect(taskHtml).toContain('xerxes-dot-grid')
  })

  it('folds idle tasks under a Settled accordion only when active tasks are also present', () => {
    const mixed = liveState(
      [
        summary({ id: 's1', workspaceId: 'w1', title: 'Active task', status: 'working' }),
        summary({ id: 's2', workspaceId: 'w1', title: 'Finished chat', status: 'idle' }),
        summary({ id: 's3', workspaceId: 'w1', title: 'Older chat', status: 'idle' }),
      ],
      [workspace('w1', 'Mac · app', 'online')],
    )
    const mixedHtml = plain(render(mixed, '/'))
    expect(mixedHtml).toContain('Settled (2)')
    expect(mixedHtml).toContain('Active task')
    expect(mixedHtml).toContain('Finished chat')

    const idleOnly = liveState(
      [
        summary({ id: 's2', workspaceId: 'w1', title: 'Finished chat', status: 'idle' }),
        summary({ id: 's3', workspaceId: 'w1', title: 'Older chat', status: 'idle' }),
      ],
      [workspace('w1', 'Mac · app', 'online')],
    )
    const idleHtml = plain(render(idleOnly, '/'))
    expect(idleHtml).not.toContain('Settled (')
    expect(idleHtml).toContain('Finished chat')
  })

  it('renders published ACP/native models, reasoning efforts, modes, diff sheet, task management, and active subagent controls', () => {
    const taskOptions = {
      phase: 'ready' as const,
      options: {
        models: [
          { profile: 'antigravity', model: 'gemini-4-neon', label: 'Gemini 4 Neon' },
          { profile: 'antigravity', model: 'claude-opus-4-6', label: 'Claude Opus 4.6' },
        ],
        efforts: [
          { effort: 'low', label: 'Low', description: 'Fast replies' },
          { effort: 'high', label: 'High', description: 'Deep reasoning' },
        ],
        modes: [
          { id: 'default', label: 'Default', description: 'Standard coding' },
          { id: 'plan', label: 'Plan', description: 'Plan before edits' },
        ],
        effective: { model: 'gemini-4-neon', effort: 'high', mode: 'plan' },
        acp: { agentId: 'antigravity', name: 'Antigravity', connected: true },
      },
    }

    const modelHtml = plain(renderToStaticMarkup(
      <ModelSheet
        workspace={workspace('w1', 'Mac')}
        options={taskOptions}
        field={{ effective: 'gemini-4-neon', phase: 'idle' }}
        canChange={true}
        onChoose={() => {}}
        onClose={() => {}}
      />,
    ))
    expect(modelHtml).toContain('Gemini 4 Neon')
    expect(modelHtml).toContain('Claude Opus 4.6')
    expect(modelHtml).toContain('Runtime: Antigravity')
    expect(modelHtml).not.toContain('did not publish a list of models')

    const effortHtml = plain(renderToStaticMarkup(
      <EffortSheet
        workspace={workspace('w1', 'Mac')}
        options={taskOptions}
        field={{ effective: 'high', phase: 'idle' }}
        canChange={true}
        onChoose={() => {}}
        onClose={() => {}}
      />,
    ))
    expect(effortHtml).toContain('Low')
    expect(effortHtml).toContain('High')
    expect(effortHtml).toContain('Deep reasoning')
    expect(effortHtml).not.toContain('Hub has no command')

    const modeHtml = plain(renderToStaticMarkup(
      <ModeSheet
        options={taskOptions}
        field={{ effective: 'plan', phase: 'idle' }}
        canChange={true}
        onChoose={() => {}}
        onClose={() => {}}
      />,
    ))
    expect(modeHtml).toContain('Default')
    expect(modeHtml).toContain('Plan')

    const manageHtml = plain(renderToStaticMarkup(
      <ManageTaskSheet
        title="Audit auth"
        running={false}
        canChange={true}
        onRename={async () => ({ ok: true })}
        onDelete={async () => ({ ok: true })}
        onClose={() => {}}
      />,
    ))
    expect(manageHtml).toContain('Save title')
    expect(manageHtml).toContain('Delete task')

    const diffHtml = plain(renderToStaticMarkup(
      <DiffSheet
        diff={{
          phase: 'ready',
          result: {
            kind: 'ok',
            diff: {
              files: 1,
              insertions: 2,
              deletions: 1,
              truncated: false,
              untracked: ['new-file.ts'],
              untrackedTruncated: false,
              lines: [
                { kind: 'file', text: 'diff --git a/src/app.ts b/src/app.ts' },
                { kind: 'hunk', text: '@@ -1,2 +1,3 @@' },
                { kind: 'del', text: '-old line' },
                { kind: 'add', text: '+new line 1' },
                { kind: 'add', text: '+new line 2' },
              ],
            },
          },
        }}
        onRefresh={() => {}}
        onClose={() => {}}
      />,
    ))
    expect(diffHtml).toContain('src/app.ts')
    expect(diffHtml).toContain('+2')
    expect(diffHtml).toContain('-1')
    expect(diffHtml).toContain('new-file.ts')

    const runningAgentHtml = plain(renderToStaticMarkup(
      <AgentsSheet
        agents={{ phase: 'ready', rows: [{ id: 'a1', name: 'research', title: 'Audit', status: 'running' }] }}
        detail={{ phase: 'ready', agentId: 'a1', agent: { id: 'a1', name: 'research', title: 'Audit', status: 'running' }, steps: [], truncated: false }}
        now={Date.parse('2026-10-21T12:00:00Z')}
        canMutate={true}
        onOpen={() => {}}
        onBack={() => {}}
        onRetryList={() => {}}
        onRetryDetail={() => {}}
        onSteerAgent={async () => ({ ok: true })}
        onInterruptAgent={async () => ({ ok: true })}
        onClose={() => {}}
      />,
    ))
    expect(runningAgentHtml).toContain('Message this agent')
    expect(runningAgentHtml).toContain('Stop agent')
  })

  it('counts omitted image placeholders cleanly and deduplicates multi-image user bubbles across live and history', () => {
    const parsedInput = userInputOf([
      { type: 'text', text: 'Check all 3 screenshots' },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
      { type: 'text', text: '[image omitted: 146 KB]' },
      { type: 'text', text: '[image omitted: 132 KB]' },
    ])
    expect(parsedInput.text).toBe('Check all 3 screenshots')
    expect(parsedInput.images).toBe(3)
    expect(parsedInput.imageUrls).toHaveLength(1)

    let state = liveState([summary({ id: 's1', title: 'Images', status: 'working' })], [workspace('w1', 'Mac')])
    state = reduceHub(state, { type: 'select', workspaceId: 'w1', sessionId: 's1' })
    state = reduceHub(state, {
      type: 'events',
      events: [hubEvent('turn_begin', { user_input: 'Check all 3 screenshots', image_count: 3 })],
    })
    const throughIds = state.selected!.tail.blocks.map(b => b.id)
    const page = parseHistoryPage({
      history: {
        actions: [{
          id: 'act-1',
          messages: [{
            role: 'user',
            content: [
              { type: 'text', text: 'Check all 3 screenshots' },
              { type: 'image_url', image_url: { url: 'data:image/png;base64,iVBORw0KGgo=' } },
              { type: 'text', text: '[image omitted: 146 KB]' },
              { type: 'text', text: '[image omitted: 132 KB]' },
            ],
          }],
        }],
        has_more: false,
      },
    })
    state = reduceHub(state, { type: 'historyLoaded', workspaceId: 'w1', sessionId: 's1', page, throughIds })
    const userBlocks = [...state.selected!.older, ...state.selected!.tail.blocks].filter(b => b.kind === 'user')
    expect(userBlocks).toHaveLength(1)
    expect(userBlocks[0]!.text).toBe('Check all 3 screenshots')
    expect(userBlocks[0]!.images).toBe(3)
  })
})
