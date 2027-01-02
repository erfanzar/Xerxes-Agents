// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { createDraftStore } from '../../client/drafts.js'
import { reduceHub, type HubState } from '../../client/hubStore.js'
import { taskKey } from '../../client/hubTypes.js'
import type { PendingInteraction } from '../../client/sessionFold.js'
import type { VoiceControl } from '../../client/voiceControl.js'
import { PairView } from '../components/PairPage.js'
import { RequestCard } from '../components/RequestCard.js'
import { TalkButton } from '../components/TalkButton.js'
import { TaskSettingsSheet } from '../components/TaskTab.js'
import { parseRoute, routeHref } from '../routes.js'
import { hubEvent, liveState, minutesAgo, summary, workspace } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

const noop = (): void => {}
const has = (h: string, xs: readonly string[]) => { for (const x of xs) expect(h).toContain(x) }
const pr = (s: HubState, p: string, e?: Parameters<typeof render>[2]) => plain(render(s, p, e))
/** The screen itself, without the navigation and the wide-screen task list around it. */
const screen = (s: HubState, p: string): string => { const html = pr(s, p); return html.slice(html.indexOf('<main'), html.indexOf('</main>')) }
const taskState = (events: ReturnType<typeof hubEvent>[], extra: (s: HubState) => HubState = s => s): HubState => {
  let s = reduceHub(liveState([summary({ id: 's1', title: 'Fix bug', status: 'working' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
  s = reduceHub(s, { type: 'events', events })
  return extra(reduceHub(s, { type: 'sessionReady', workspaceId: 'w1', sessionId: 's1' }))
}

describe('app shell', () => {
  it('has landmarks, a labelled main navigation with three tabs and a polite status region', () => {
    expect(pr(liveState(), '/')).not.toContain('>Live<'); expect(parseRoute('/live')).toEqual({ name: 'inbox' })
    has(pr(liveState(), '/'), ['<main', '<nav aria-label="Main"', '>For you<', '>Tasks<', '>You<', 'href="/xerxes"', 'role="status" aria-live="polite"', 'aria-current="page"'])
  })
  it('announces a reconnecting link and a revoked one without reconnect promises', () => {
    expect(pr({ ...liveState(), connection: { state: 'reconnecting', attempt: 2 } }, '/')).toContain('Reconnecting — status may be outdated')
    has(pr({ ...liveState(), connection: { state: 'revoked', reason: 'Signed out. Pair this device again.' } }, '/'), ['Signed out', 'will not reconnect on its own'])
  })
  it('parses deep links and builds them back', () => {
    expect([parseRoute('/w/w1/s/s%201'), routeHref({ name: 'task', workspaceId: 'w1', sessionId: 's 1' }), parseRoute('/w/only'), parseRoute('/w/%E0%A4%A/s/x'), parseRoute('/pair'), parseRoute('/nope')])
      .toEqual([{ name: 'task', workspaceId: 'w1', sessionId: 's 1' }, '/w/w1/s/s%201', { name: 'inbox' }, { name: 'inbox' }, { name: 'pair' }, { name: 'inbox' }])
  })
})

describe('For you', () => {
  const command: PendingInteraction = { id: 'r1', kind: 'permission', toolName: 'exec_command', title: 'Allow this action?', description: '', command: 'rm -rf build', inputs: [], workspace: '/proj', detailsHidden: false, questions: [] }
  const home = (item: PendingInteraction | undefined, patch: Partial<HubState> = {}): string => {
    const s = liveState([summary({ id: 's1', title: 'Clean up', status: 'needs_you', pendingCount: 1, interactionIds: ['r1'] })])
    const requests: HubState['requests'] = item === undefined ? {} : { [taskKey('w1', 's1')]: { phase: 'ready', signature: '1:r1', items: [item], complete: true, decisions: {} } }
    return screen({ ...s, requests, ...patch }, '/')
  }
  it('shows exactly what the oldest request would do next to its buttons', () => {
    has(home(command), ['1 needs you', 'Clean up', 'aria-label="Command">rm -rf build</pre>', '/proj', '>Allow once<', '>Deny<', 'href="/w/w1/s/s1"'])
  })
  it('offers no approval until the request has been read', () => {
    const html = home(undefined); expect(html).toContain('Reading the request…'); expect(html).not.toContain('Allow')
  })
  it('offers no approval for a request that is hidden or too long to show whole', () => {
    for (const item of [{ ...command, detailsHidden: true }, { ...command, cut: true as const }]) { const html = home(item); expect(html).not.toContain('Allow once'); expect(html).toContain('>Deny<') }
  })
  it('locks decisions while the link is down', () => {
    const html = home(command, { connection: { state: 'reconnecting', attempt: 1 } })
    expect(html).toContain('Decisions need a live connection'); expect(html).toMatch(/<button[^>]*disabled[^>]*>Allow once/)
  })
  it('never says All clear while disconnected or while a task needs checking', () => {
    const s = liveState([summary({ id: 'f', title: 'Broken', status: 'failed' })])
    expect(screen(s, '/')).toContain('>1 to check<'); expect(screen(liveState(), '/')).toContain('>All clear<')
    const lost = screen({ ...liveState(), connection: { state: 'reconnecting', attempt: 1 } }, '/')
    expect(lost).toContain('>Not connected<'); expect(lost).not.toContain('All clear')
  })
  it('keeps tasks on unreachable machines off the home screen', () => {
    expect(screen(liveState([summary({ id: 'b', title: 'Remote job', workspaceId: 'w2', status: 'working' })], [workspace('w1', 'Mac'), workspace('w2', 'Server', 'offline')]), '/')).not.toContain('Remote job')
  })
})

describe('Tasks tab', () => {
  it('shows workspace, title, status text, and marks offline workspaces unavailable', () => {
    const html = pr(liveState([summary({ id: 'a', title: 'Needs approval', status: 'needs_you', pendingCount: 1, updatedAt: minutesAgo(3) }), summary({ id: 'b', title: 'Remote job', workspaceId: 'w2', status: 'working' })], [workspace('w1', 'Mac'), workspace('w2', 'Build server', 'offline')]), '/tasks')
    has(html, ['Mac', 'Needs approval', 'Needs you', '3m ago', '1 on machines that are offline', 'This workspace is offline</span> · Build server', 'href="/w/w1/s/a"']); expect(html).not.toContain('href="/w/w2/s/b"')
  })
  it('has filters and a workspace selector only when there is more than one workspace', () => {
    const tasks = [summary({ id: 'a' })]
    expect(pr(liveState(tasks), '/tasks')).not.toContain('Workspace: all workspaces')
    has(pr(liveState(tasks, [workspace('w1', 'Mac'), workspace('w2', 'Server')]), '/tasks'), ['Workspace: all workspaces', 'aria-pressed="true"'])
  })
  it('says so when there is nothing to show, and shows load errors with a retry', () => {
    expect(pr(liveState(), '/tasks')).toContain('No tasks yet'); expect(pr(liveState(), '/')).toContain('All clear')
    for (const path of ['/', '/tasks']) has(pr({ ...liveState(), inboxError: 'boom' }, path), ['Could not load tasks: boom', 'Try again'])
  })
})

describe('Task tab', () => {
  it('keeps Stop in its own place beside Steer, with or without a draft', () => {
    const running = taskState([hubEvent('turn_begin', { user_input: 'fix it' })]), drafts = createDraftStore()
    drafts.set('task:w1:s1', 'focus on the parser')
    const typed = pr(running, '/w/w1/s/s1', { drafts }), blank = pr(running, '/w/w1/s/s1')
    for (const [html, last] of [[typed, '>Steer<'], [blank, 'class="composer-voice"']] as const) {
      has(html, ['>Stop<', last]); expect(html.indexOf('>Stop<')).toBeLessThan(html.indexOf(last))
    }
  })
  it('shows the tail with collapsible thinking and tools, and stop while running', () => {
    has(pr(taskState([hubEvent('turn_begin', { user_input: 'fix it' }), hubEvent('think_part', { think: 'hmm' }), hubEvent('tool_call', { id: 't1', name: 'exec_command', arguments: '{"command":"bun test"}' })]), '/w/w1/s/s1'),
      ['Fix bug', '<details', 'Running a command', 'Steer this task…', '>Stop<', 'Camera', 'Photos'])
  })
  it('offers Send, not Steer or Stop, for an idle task', () => {
    const drafts = createDraftStore(); drafts.set('task:w1:s1', 'next')
    const html = pr(taskState([hubEvent('turn_begin', { user_input: 'hi' }), hubEvent('turn_end', {})]), '/w/w1/s/s1', { drafts })
    expect(html).toContain('>Send<'); expect(html).not.toContain('>Stop<')
  })
  it('disables sending while the link is down and keeps the page readable', () => {
    const html = pr(taskState([hubEvent('text_part', { text: 'partial answer' })], s => ({ ...s, connection: { state: 'reconnecting', attempt: 1 } })), '/w/w1/s/s1')
    has(html, ['partial answer', 'may be outdated']); expect(html).toMatch(/<button type="button" class="btn composer-disc composer-stop" disabled/)
  })
  it('lists a pending approval, a failed decision that stays visible, and who resolved another', () => {
    const html = pr(taskState([hubEvent('approval_request', { id: 'r1', tool_name: 'exec_command', arguments: { command: 'rm -rf build' } })], s => reduceHub(s, { type: 'decision', interactionId: 'r1', state: { phase: 'failed', decision: 'once', message: 'Hub unavailable' } })), '/w/w1/s/s1')
    has(html, ['aria-label="Waiting for you"', 'rm -rf build', '>Allow once<', '>Deny<', 'aria-label="More choices"', 'Not applied: Hub unavailable'])
    expect(pr(taskState([], s => reduceHub(s, { type: 'decision', interactionId: 'r9', state: { phase: 'resolved', decision: 'once', already: true, by: 'Bob' } })), '/w/w1/s/s1')).toContain('Already resolved by Bob.')
  })
  it('shows requested and effective model apart in Task settings', () => {
    const s = taskState([hubEvent('status_update', { model: 'model-a' })], s => reduceHub(s, { type: 'config', field: 'model', value: { requested: 'model-b', phase: 'requested' } }))
    expect(renderEl(<TaskSettingsSheet selected={s.selected!} onPick={noop} onClose={noop} />)).toContain('>model-a, changing to model-b<')
  })
  it('opens Tasks from the old address without a task', () => { expect(pr(liveState(), '/task')).toContain('id="tasks-title"') })
})

describe('request card', () => {
  const item = { id: 'r1', kind: 'permission' as const, toolName: 'exec_command', title: 'Run this command?', description: '', command: 'rm -rf build', inputs: [['cwd', '/proj'] as const], workspace: '/proj', detailsHidden: false, questions: [], requestedBy: 'Xerxes for Ann' }
  const ap = (p?: Partial<Parameters<typeof RequestCard>[0]>) => renderEl(<RequestCard item={item} canRespond onDecide={noop} onAnswer={noop} onRevise={noop} {...p} />)
  it('shows the real command, inputs, folder and requester, and no session-wide approval up front', () => {
    const html = ap(); has(html, ['rm -rf build', '/proj', 'Asked by', 'Xerxes for Ann', '>Allow once<', '>Deny<']); expect(html).not.toMatch(/session/i)
  })
  it('never offers a session-wide approval for a request that must be asked every time', () => {
    const html = ap({ item: { ...item, onceOnly: true }, initialStep: 'session' })
    expect(html).toContain('>Allow once<'); expect(html).not.toContain('Allow for session'); expect(html).not.toContain('More choices')
  })
  it('starts a plan only with its text on screen, and takes a note to change it', () => {
    const { command: _command, ...rest } = item, plan = { ...rest, toolName: 'ExitPlanModeTool', inputs: [] }
    has(ap({ item: { ...plan, plan: { title: 'Cache', text: '1. Add a cache' } } }), ['Add a cache', '>Start plan<', '>Ask for changes<'])
    const blind = ap({ item: plan }); expect(blind).not.toContain('Start plan'); expect(blind).toContain('Open the task to read it first')
    expect(ap({ item: { ...plan, plan: { title: 'Cache', text: 'x' } }, initialStep: 'change' })).toMatch(/<button[^>]*disabled[^>]*>Send feedback/)
  })
  it('needs a second confirmation for a session-wide approval', () => {
    const html = ap({ initialStep: 'session' }); has(html, ['for the whole session?', 'rm -rf build', '>Allow for session<', 'Go back']); expect(html).not.toContain('>Allow once<')
  })
  it('shows a failed decision and keeps the buttons usable, and locks after it is resolved', () => {
    const failed = ap({ decision: { phase: 'failed', decision: 'once', message: 'Hub unavailable' } })
    expect(failed).toContain('Not applied: Hub unavailable'); expect(failed).not.toMatch(/<button[^>]*disabled[^>]*>Allow once/)
    const resolved = ap({ decision: { phase: 'resolved', decision: 'once', already: true, by: 'Bob' } })
    expect(resolved).toContain('Already resolved by Bob.'); expect(resolved).toMatch(/<button[^>]*disabled[^>]*>Allow once/)
  })
  it('says when the Hub withheld the details and disables deciding offline', () => {
    const hiddenItem = { ...item, command: undefined as unknown as string, inputs: [], detailsHidden: true }
    const hidden = ap({ item: hiddenItem, canRespond: false, disabledReason: 'Decisions need a live connection.' })
    has(hidden, ['you can’t approve it here', 'Decisions need a live connection.']); expect(hidden).toMatch(/<button[^>]*disabled[^>]*>Deny/)
    const blind = ap({ item: hiddenItem })
    expect(blind).not.toContain('Allow once'); expect(blind).not.toContain('More choices'); expect(blind).toMatch(/<button type="button" class="btn">Deny/)
  })
})

describe('Xerxes tab', () => {
  it('says plainly that the supervisor is not available on this hub', () => {
    const html = pr({ ...liveState(), supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } }, '/xerxes')
    expect(html).toContain('Supervisor not available on this hub'); expect(html).not.toContain('Ask Xerxes…')
  })
  it('renders the thread with confirmation cards that need Confirm or Cancel', () => {
    const html = pr({ ...liveState(), supervisor: { phase: 'ready', busy: false, messages: [{ id: 'm1', role: 'xerxes', text: 'Task B is blocked.', at: minutesAgo(1), source: 'text' }], confirmations: [{ id: 'c1', tool: 'task.stop', summary: 'Stop task B', targets: ['Mac / Task B'], requestedBy: 'Ann', state: 'pending' }, { id: 'c2', tool: 'task.steer', summary: 'Steer task C', targets: [], state: 'confirmed' }] } }, '/xerxes')
    has(html, ['Task B is blocked.', 'Xerxes proposes: task.stop', '>Confirm<', '>Cancel<', 'Nothing runs until you confirm', 'Confirmed: task.steer: Steer task C']); expect(html).not.toContain('Xerxes proposes: task.steer')
  })
  it('hides the talk button without a voice control and shows it with one', () => {
    const ready: HubState = { ...liveState(), supervisor: { phase: 'ready', messages: [], confirmations: [], busy: false } }
    expect(pr(ready, '/xerxes')).not.toContain('Hold to talk')
    const voice: VoiceControl = { start: async () => {}, stop: async () => 'hello', cancel: () => {} }
    expect(pr(ready, '/xerxes', { voice })).toContain('Hold to talk'); expect(renderEl(<TalkButton voice={undefined} onTranscript={noop} />)).toBe('')
  })
})

describe('Usage tab', () => {
  const base = { calls: 1, input: 1000, output: 10, cacheRead: 0, cacheWrite: 0 }
  it('labels plan-paid usage "Included in plan" and unpriced usage "Price unknown", never an invented $0', () => {
    const html = pr({ ...liveState(), usage: { phase: 'ready', report: { fetchedAt: 1, profiles: [{ profile: 'p', label: 'Claude Max', provider: 'anthropic', model: 'x', active: true, source: 'claude', status: 'ok', plan: 'Max', windows: [{ label: '5-hour', usedPercent: 42.4 }, { label: 'weekly', usedPercent: 10 }] }], models: [{ ...base, model: 'plan-model', costUsd: 3, costBasis: 'subscription' }, { ...base, model: 'free-model' }, { ...base, model: 'paid-model', costUsd: 1.5 }] }, extras: { inputTokens: 3000, outputTokens: 30, billableCostUsd: 1.5, subscriptionLabel: 'Included in plan', unavailable: ['w2'] } } }, '/usage')
    has(html, ['Included in plan', 'Price unknown', '$1.50', '42% used', 'did not report usage: 1 other workspace.', 'Billed, at least'])
    expect(html).not.toContain('$3.00'); expect(html).not.toContain('w2')
  })
  it('names unavailable workspaces by label and repeats the profile only for duplicate model rows', () => {
    const html = pr({ ...liveState([], [workspace('w1', 'Mac'), workspace('m-d12a2c7d-3e7b31b91354', 'TPU box')]), usage: { phase: 'ready', report: { fetchedAt: 1, profiles: [], models: [{ ...base, model: 'claude-code/opus', profile: 'cc' }, { ...base, model: 'claude-code/opus', profile: 'cc-work' }, { ...base, model: 'gpt-6.1-sol' }] }, extras: { inputTokens: 3000, outputTokens: 30, unavailable: ['m-d12a2c7d-3e7b31b91354'] } } }, '/usage')
    has(html, ['did not report usage: TPU box.', 'tokens · cc<', 'tokens · cc-work<']); expect(html).not.toContain('m-d12a2c7d')
  })
  it('calls a model on your own machine Local, not Price unknown, and writes plan codes as words', () => {
    const html = pr({ ...liveState(), usage: { phase: 'ready', report: { fetchedAt: 1, profiles: [{ profile: 'c', label: 'codex', provider: 'openai-codex', model: 'x', active: true, source: 'codex', status: 'ok', plan: 'self_serve_business', windows: [{ label: 'weekly', usedPercent: 9 }] }], models: [{ ...base, model: 'own-model', local: true }] } } }, '/usage')
    has(html, ['>Local<', 'ChatGPT · Self serve business']); expect(html).not.toContain('Price unknown')
  })
  it('shows an error with the last result kept', () => {
    has(pr({ ...liveState(), usage: { phase: 'error', message: 'offline', report: { fetchedAt: 1, profiles: [], models: [{ model: 'm', calls: 1, input: 1, output: 1, cacheRead: 0, cacheWrite: 0 }] } } }, '/usage'), ['showing the last result', 'Price unknown'])
  })
})

describe('pair view', () => {
  it('shows the comparison code and waits for confirmation on the desktop', () => {
    has(renderEl(<PairView state={{ phase: 'waiting', comparison: '4829' }} onRetry={noop} />), ['Waiting for confirmation on the desktop', '4829', 'Comparison code'])
  })
  it('states each failure without leaking a secret', () => {
    for (const [state, text] of [[{ phase: 'missing' as const }, 'needs a pairing link'], [{ phase: 'invalid' as const }, 'incomplete'], [{ phase: 'rejected' as const, message: 'Code expired' }, 'Code expired'], [{ phase: 'unavailable' as const, message: 'Hub down' }, 'Try again'], [{ phase: 'timeout' as const }, 'did not confirm in time']] as const) expect(renderEl(<PairView state={state} onRetry={noop} />)).toContain(text)
  })
})
