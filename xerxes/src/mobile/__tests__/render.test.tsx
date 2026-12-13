// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { reduceHub, type HubState } from '../../client/hubStore.js'
import type { VoiceControl } from '../../client/voiceControl.js'
import { ApprovalPanel, approvalStep } from '../components/ApprovalSheet.js'
import { PairView } from '../components/PairPage.js'
import { TalkButton } from '../components/TalkButton.js'
import { parseRoute, routeHref } from '../routes.js'
import { hubEvent, liveState, minutesAgo, summary, workspace } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

const noop = (): void => {}
const has = (h: string, xs: readonly string[]) => { for (const x of xs) expect(h).toContain(x) }
const pr = (s: HubState, p: string, e?: Parameters<typeof render>[2]) => plain(render(s, p, e))
const taskState = (events: ReturnType<typeof hubEvent>[], extra: (s: HubState) => HubState = s => s): HubState => {
  let s = reduceHub(liveState([summary({ id: 's1', title: 'Fix bug', status: 'working' })]), { type: 'select', workspaceId: 'w1', sessionId: 's1' })
  s = reduceHub(s, { type: 'events', events })
  return extra(reduceHub(s, { type: 'sessionReady', workspaceId: 'w1', sessionId: 's1' }))
}

describe('app shell', () => {
  it('has landmarks, a labelled main navigation with four tabs and a polite status region', () => {
    has(pr(liveState(), '/'), ['role="banner"', '<main', '<nav aria-label="Main"', '>Inbox', '>Task', '>Xerxes', '>Usage', 'role="status" aria-live="polite"', 'aria-current="page"'])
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

describe('Inbox tab', () => {
  it('shows workspace, title, status text, badge, and marks offline workspaces unavailable', () => {
    const html = pr(liveState([summary({ id: 'a', title: 'Needs approval', status: 'needs_you', pendingCount: 1, updatedAt: minutesAgo(3) }), summary({ id: 'b', title: 'Remote job', workspaceId: 'w2', status: 'working' })], [workspace('w1', 'Mac'), workspace('w2', 'Build server', 'offline')]), '/')
    has(html, ['Mac', 'Needs approval', 'Needs you', '3m ago', '1 task needs you', 'Build server is unavailable', 'Unavailable. This workspace is offline', 'href="/w/w1/s/a"']); expect(html).not.toContain('href="/w/w2/s/b"')
  })
  it('has filters and a workspace selector only when there is more than one workspace', () => {
    expect(pr(liveState(), '/')).not.toContain('All workspaces')
    has(pr(liveState([], [workspace('w1', 'Mac'), workspace('w2', 'Server')]), '/'), ['All workspaces', 'aria-pressed="true"'])
  })
  it('says so when there is nothing to show, and shows load errors with a retry', () => {
    expect(pr(liveState(), '/')).toContain('No tasks yet')
    has(pr({ ...liveState(), inboxError: 'boom' }, '/'), ['Could not load tasks: boom', 'Try again'])
  })
})

describe('Task tab', () => {
  it('shows the tail with collapsible thinking and tools, steer and stop while running', () => {
    has(pr(taskState([hubEvent('turn_begin', { user_input: 'fix it' }), hubEvent('think_part', { think: 'hmm' }), hubEvent('tool_call', { id: 't1', name: 'exec_command', arguments: '{"command":"bun test"}' })]), '/w/w1/s/s1'),
      ['Fix bug', '<details', 'Running a command', '>Steer<', '>Stop<', 'Camera', 'Photos'])
  })
  it('offers Send, not Steer or Stop, for an idle task', () => {
    const html = pr(taskState([hubEvent('turn_begin', { user_input: 'hi' }), hubEvent('turn_end', {})]), '/w/w1/s/s1')
    expect(html).toContain('>Send<'); expect(html).not.toContain('>Stop<')
  })
  it('disables sending while the link is down and keeps the page readable', () => {
    const html = pr(taskState([hubEvent('text_part', { text: 'partial answer' })], s => ({ ...s, connection: { state: 'reconnecting', attempt: 1 } })), '/w/w1/s/s1')
    has(html, ['partial answer', 'may be outdated']); expect(html).toMatch(/<button type="submit" class="btn btn-primary" disabled/)
  })
  it('lists a pending approval, a failed decision that stays visible, and who resolved another', () => {
    const html = pr(taskState([hubEvent('approval_request', { id: 'r1', tool_name: 'exec_command', arguments: { command: 'rm -rf build' } })], s => reduceHub(s, { type: 'decision', interactionId: 'r1', state: { phase: 'failed', decision: 'once', message: 'Hub unavailable' } })), '/w/w1/s/s1')
    expect(html).not.toContain('Review and decide')
    has(html, ['aria-label="Waiting for you"', 'rm -rf build', '>Allow<', '>Allow for session<', '>Deny<', 'Not applied: Hub unavailable', 'Permission'])
    expect(pr(taskState([], s => reduceHub(s, { type: 'decision', interactionId: 'r9', state: { phase: 'resolved', decision: 'once', already: true, by: 'Bob' } })), '/w/w1/s/s1')).toContain('Already resolved by Bob.')
  })
  it('shows requested and effective model apart on the model button state', () => {
    const html = pr(taskState([hubEvent('status_update', { model: 'model-a' })], s => reduceHub(s, { type: 'config', field: 'model', value: { requested: 'model-b', phase: 'requested' } })), '/w/w1/s/s1')
    expect(html).toContain('Model: model-a'); expect(html).not.toContain('Model: model-b')
  })
  it('asks for a choice when no task is open', () => { expect(pr(liveState(), '/task')).toContain('Choose a task from the Inbox') })
})

describe('approval sheet', () => {
  const item = { id: 'r1', kind: 'permission' as const, toolName: 'exec_command', title: 'Run this command?', description: '', command: 'rm -rf build', inputs: [['cwd', '/proj'] as const], workspace: '/proj', detailsHidden: false, questions: [], requestedBy: 'XERXES for Ann' }
  const ap = (p?: Partial<Parameters<typeof ApprovalPanel>[0]>) => renderEl(<ApprovalPanel item={item} canRespond onDecide={noop} onAnswer={noop} {...p} />)
  it('shows the real command, inputs, workspace and requester, with Allow once and Deny before session-wide', () => {
    const html = ap(); has(html, ['rm -rf build', '/proj', 'requested by XERXES for Ann'])
    const once = html.indexOf('Allow once'), deny = html.indexOf('>Deny<'), session = html.indexOf('Allow for this session')
    expect(once).toBeGreaterThan(-1); expect(deny).toBeGreaterThan(once); expect(session).toBeGreaterThan(deny)
  })
  it('needs a second confirmation for a session-wide approval', () => {
    expect([approvalStep('choose', 'session'), approvalStep('choose', 'once'), approvalStep('choose', 'deny'), approvalStep('choose', 'confirm-session'), approvalStep('confirm-session', 'confirm-session'), approvalStep('confirm-session', 'back')])
      .toEqual([{ step: 'confirm-session' }, { step: 'choose', decide: 'once' }, { step: 'choose', decide: 'deny' }, { step: 'choose' }, { step: 'choose', decide: 'session' }, { step: 'choose' }])
    const html = ap({ initialStep: 'confirm-session' }); has(html, ['Yes, allow for this session', 'Go back']); expect(html).not.toContain('>Allow once<')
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
    has(hidden, ['cannot be approved blind', 'Decisions need a live connection.']); expect(hidden).toMatch(/<button[^>]*disabled[^>]*>Deny/)
    const blind = ap({ item: hiddenItem })
    expect(blind).not.toContain('Allow once'); expect(blind).not.toContain('Allow for this session'); expect(blind).toMatch(/<button type="button" class="btn btn-danger">Deny/)
  })
})

describe('Xerxes tab', () => {
  it('says plainly that the supervisor is not available on this hub', () => {
    const html = pr({ ...liveState(), supervisor: { phase: 'unsupported', messages: [], confirmations: [], busy: false } }, '/xerxes')
    expect(html).toContain('Supervisor not available on this hub'); expect(html).not.toContain('Ask XERXES…')
  })
  it('renders the thread with confirmation cards that need Confirm or Cancel', () => {
    const html = pr({ ...liveState(), supervisor: { phase: 'ready', busy: false, messages: [{ id: 'm1', role: 'xerxes', text: 'Task B is blocked.', at: minutesAgo(1), source: 'text' }], confirmations: [{ id: 'c1', tool: 'task.stop', summary: 'Stop task B', targets: ['Mac / Task B'], requestedBy: 'Ann', state: 'pending' }, { id: 'c2', tool: 'task.steer', summary: 'Steer task C', targets: [], state: 'confirmed' }] } }, '/xerxes')
    has(html, ['Task B is blocked.', 'XERXES proposes: task.stop', '>Confirm<', '>Cancel<', 'Nothing runs until you confirm', 'Confirmed: task.steer: Steer task C']); expect(html).not.toContain('XERXES proposes: task.steer')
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
  it('labels plan-paid usage "Included in plan" and unpriced usage "price unknown", never an invented $0', () => {
    const html = pr({ ...liveState(), usage: { phase: 'ready', report: { fetchedAt: 1, profiles: [{ profile: 'p', label: 'Claude Max', provider: 'anthropic', model: 'x', active: true, source: 'claude', status: 'ok', plan: 'Max', windows: [{ label: '5-hour', usedPercent: 42.4 }, { label: 'weekly', usedPercent: 10 }] }], models: [{ ...base, model: 'plan-model', costUsd: 3, costBasis: 'subscription' }, { ...base, model: 'free-model' }, { ...base, model: 'paid-model', costUsd: 1.5 }] }, extras: { inputTokens: 3000, outputTokens: 30, billableCostUsd: 1.5, subscriptionLabel: 'Included in plan', unavailable: ['w2'] } } }, '/usage')
    has(html, ['Included in plan', 'price unknown', '$1.50', '42% used', 'Usage is not available yet for 1 other workspace.', 'listed once'])
    expect(html).not.toContain('$3.00'); expect(html).not.toContain('w2')
  })
  it('names unavailable workspaces by label and repeats the profile only for duplicate model rows', () => {
    const html = pr({ ...liveState([], [workspace('w1', 'Mac'), workspace('m-d12a2c7d-3e7b31b91354', 'TPU box')]), usage: { phase: 'ready', report: { fetchedAt: 1, profiles: [], models: [{ ...base, model: 'claude-code/opus', profile: 'cc' }, { ...base, model: 'claude-code/opus', profile: 'cc-work' }, { ...base, model: 'gpt-6.1-sol' }] }, extras: { inputTokens: 3000, outputTokens: 30, unavailable: ['m-d12a2c7d-3e7b31b91354'] } } }, '/usage')
    has(html, ['Usage is not available yet for TPU box.', 'Profile: cc<', 'Profile: cc-work<']); expect(html).not.toContain('m-d12a2c7d')
  })
  it('shows an error with the last result kept', () => {
    has(pr({ ...liveState(), usage: { phase: 'error', message: 'offline', report: { fetchedAt: 1, profiles: [], models: [{ model: 'm', calls: 1, input: 1, output: 1, cacheRead: 0, cacheWrite: 0 }] } } }, '/usage'), ['showing the last result', 'price unknown'])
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
