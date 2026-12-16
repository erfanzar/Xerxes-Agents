// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { parseElicitationRequest } from '../src/acp/client.js'
import { createAcpElicitationHandler, createAcpPermissionHandler } from '../src/daemon/serverAcp.js'
import type { DaemonEvent, DaemonSession } from '../src/daemon/runtime.js'
import type { DaemonServerHost } from '../src/daemon/serverHost.js'
import { selectAcpPermissionOption } from '../src/daemon/serverHelpers.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { recommendedOption } from '../src/daemon/turnRunner.js'
import { ApprovalScope, ApprovalStore } from '../src/security/approvals.js'
import type { PermissionRequest } from '../src/streaming/events.js'

test('an unanswered question with autoAnswer resolves on its timeout and tells every client', async () => {
  const board = new DaemonInteractionBoard(); const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const release = board.bind('session-auto', event => events.push(event))
  try {
    const pending = board.askDetailed('session-auto', { question: 'Which build?', options: ['release (Recommended)', 'nightly'], allowFreeform: false, autoAnswer: { afterMs: 20, answer: 'release (Recommended)' } })
    const requestId = String(events[0]?.payload.id); await expect(pending).resolves.toEqual({ answer: 'release (Recommended)', auto: true })
    expect(events[1]).toEqual({ type: 'question_response', payload: { id: requestId, answers: { answer: 'release (Recommended)' }, auto: true } })
    expect(board.pendingQuestionIds()).toEqual([])
    expect(board.respondQuestion(requestId, { answer: 'nightly' })).toBe(false)
  } finally {
    release()
  }
})

test('the auto answer is the option marked (Recommended), else the first; open questions get none', () => {
  expect(recommendedOption(['nightly', 'release (Recommended)'])).toBe('release (Recommended)')
  expect(recommendedOption(['  ', 'nightly', 'release'])).toBe('nightly'); expect(recommendedOption([])).toBeUndefined()
  expect(recommendedOption(undefined)).toBeUndefined()
})

test('a human answer before the timeout wins and cancels the auto answer', async () => {
  const board = new DaemonInteractionBoard(); const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const release = board.bind('session-human', event => events.push(event))
  try {
    const pending = board.askDetailed('session-human', { question: 'Which build?', options: ['release', 'nightly'], autoAnswer: { afterMs: 30, answer: 'release' } })
    expect(board.respondQuestion(String(events[0]?.payload.id), { answer: 'nightly' })).toBe(true)
    await expect(pending).resolves.toEqual({ answer: 'nightly', auto: false }); await new Promise(resolve => setTimeout(resolve, 60))
    expect(events.filter(event => event.type === 'question_response')).toEqual([])
  } finally {
    release()
  }
})

test('daemon interaction board persists approve-for-session only until the session is discarded', async () => {
  const board = new DaemonInteractionBoard(); const sessionId = 'session-1'
  const request: PermissionRequest = {
    requestId: 'permission-1', description: 'write a file', inputs: {},
    toolCall: { id: 'call-1', type: 'function', function: { name: 'WriteFile', arguments: {} } }
  }
  const first = board.permissionBroker(sessionId).request(request); expect(board.respondPermission(request.requestId, 'approve_for_session')).toBe(true)
  await expect(first).resolves.toBe('approve_for_session')
  const repeated = await board.permissionBroker(sessionId).request({ ...request, requestId: 'permission-2' }); expect(repeated).toBe('approve')
  expect(board.pendingPermissionIds()).toEqual([]); board.cancelSession(sessionId)
  const third = board.permissionBroker(sessionId).request({ ...request, requestId: 'permission-3' })
  expect(board.pendingPermissionIds()).toEqual(['permission-3']); expect(board.respondPermission('permission-3', 'reject')).toBe(true)
  await expect(third).resolves.toBe('reject')
})

test('daemon interaction board validates choice-only questions and emits a v35 request', async () => {
  const board = new DaemonInteractionBoard(); const events: Array<{ type: string; payload: Record<string, unknown> }> = []
  const release = board.bind('session-2', event => events.push(event))
  try {
    const pending = board.ask('session-2', { question: 'Pick one', options: ['yes', 'no'], allowFreeform: false })
    const requestId = String(events[0]?.payload.id)
    expect(events).toEqual([{
      type: 'question_request',
      payload: { id: requestId, tool_call_id: '', questions: [{ id: 'answer', question: 'Pick one', options: ['yes', 'no'], allow_free_form: false }] },
    }])
    expect(board.respondQuestion(requestId, { answer: 'other' })).toBe(false); expect(board.respondQuestion(requestId, { answer: 'yes' })).toBe(true)
    await expect(pending).resolves.toBe('yes')
  } finally {
    release()
  }
})

test('a stale connection unbind leaves the replacement binding turn untouched', async () => {
  const board = new DaemonInteractionBoard(); const staleRelease = board.bind('session-stale', () => undefined)
  const events: Array<{ type: string; payload: Record<string, unknown> }> = []; const activeRelease = board.bind('session-stale', event => events.push(event))
  const request: PermissionRequest = {
    requestId: 'stale-permission', description: 'write a file', inputs: {},
    toolCall: { id: 'call-stale', type: 'function', function: { name: 'WriteFile', arguments: {} } }
  }
  const pendingDecision = board.permissionBroker('session-stale').request(request)
  const pendingQuestion = board.ask('session-stale', { question: 'Continue?' })

  staleRelease(); expect(board.pendingPermissionIds()).toEqual(['stale-permission']); expect(board.pendingQuestionIds()).toHaveLength(1)
  expect(board.respondPermission('stale-permission', 'approve')).toBe(true); await expect(pendingDecision).resolves.toBe('approve')
  const questionId = String(events.find(event => event.type === 'question_request')?.payload.id)
  expect(board.respondQuestion(questionId, { answer: 'yes' })).toBe(true); await expect(pendingQuestion).resolves.toBe('yes')

  const followUp = board.permissionBroker('session-stale').request({ ...request, requestId: 'stale-permission-2' }); activeRelease()
  await expect(followUp).resolves.toBe('reject'); expect(board.pendingPermissionIds()).toEqual([])
})

test('daemon interaction board can use an explicit persistent approval store without exposing call arguments', async () => {
  const store = new ApprovalStore(); const board = new DaemonInteractionBoard({ approvalStore: store }); const sessionId = 'persistent-session'
  const request: PermissionRequest = {
    requestId: 'persistent-1', description: 'write a file', inputs: { api_key: 'not-persisted' },
    toolCall: { id: 'call-1', type: 'function', function: { name: 'WriteFile', arguments: { api_key: 'not-persisted' } } }
  }
  const first = board.permissionBroker(sessionId).request(request); expect(board.respondPermission(request.requestId, 'always')).toBe(true)
  await expect(first).resolves.toBe('approve_for_session'); expect(store.list()).toHaveLength(1)
  expect(store.list()[0]).toMatchObject({ toolName: 'WriteFile', scope: ApprovalScope.ALWAYS, granted: true })
  expect(JSON.stringify(store.list())).not.toContain('not-persisted')
  const repeated = await board.permissionBroker('fresh-session').request({ ...request, requestId: 'persistent-2' }); expect(repeated).toBe('approve')
  expect(board.pendingPermissionIds()).toEqual([])
})

test('attention summaries are session scoped, omit arguments and disappear after cancellation or response', async () => {
  const board = new DaemonInteractionBoard(); const controller = new AbortController(); const release = board.bind('owner', () => {})
  try {
    const permission = board.permissionBroker('owner').request({ requestId: 'approval', description: 'Write report', inputs: { secret: 'not-for-summary' },
      toolCall: { id: 'call', type: 'function', function: { name: 'WriteFile', arguments: { secret: 'not-for-summary' } } } }, controller.signal)
    const answer = board.ask('owner', { question: 'Which report?' }); expect(board.pendingAttention('other')).toEqual([])
    const summary = board.pendingAttention('owner'); expect(summary.map(row => row.kind)).toEqual(['approval', 'question'])
    expect(JSON.stringify(summary)).not.toContain('not-for-summary'); controller.abort(); await permission
    expect(board.pendingAttention('owner')).toHaveLength(1); board.respondQuestion(summary[1]!.id, { answer: 'Daily' })
    await expect(answer).resolves.toBe('Daily'); expect(board.pendingAttention('owner')).toEqual([])
  } finally { release() }
})

test('only an explicitly delegable question in the exact session accepts a Superagent answer once', async () => {
  const board = new DaemonInteractionBoard(), release = board.bind('local', () => {})
  try {
    const consent = board.ask('local', { question: 'Approve outbound message?', options: ['Allow', 'Deny'] })
    const model = board.askDetailed('local', { question: 'Format?', questionId: 'fmt', options: ['Text', 'HTML'], allowFreeform: false, delegable: true })
    const [privateId, id] = board.pendingQuestionIds()
    expect(board.delegatedQuestions('other')).toEqual([])
    expect(board.delegatedQuestions('local')).toEqual([{ request_id: id!, questions: [{ id: 'fmt', question: 'Format?', options: ['Text', 'HTML'], allow_free_form: false }] }])
    expect(board.respondQuestion(privateId!, { answer: 'Allow' }, 'local')).toBe(false)
    expect(board.respondQuestion(id!, { fmt: 'Text' }, 'other')).toBe(false)
    expect(board.respondQuestion(id!, { fmt: 'Doc' }, 'local')).toBe(false)
    expect(board.respondQuestion(id!, { fmt: 'Text' }, 'local')).toBe(true)
    expect(board.respondQuestion(id!, { fmt: 'HTML' })).toBe(false)
    expect(await model).toEqual({ answer: 'Text', auto: false, answeredBy: 'superagent' })
    expect(board.respondQuestion(privateId!, { answer: 'Deny' })).toBe(true)
    expect(await consent).toBe('Deny')
    expect(board.delegatedQuestions('local')).toEqual([])
  } finally { release() }
})

test('the daemon plan route binds the actual pending tool and session, never its displayed inputs', async () => {
  const board = new DaemonInteractionBoard(), broker = board.permissionBroker('mine')
  for (const name of ['SetInteractionModeTool', 'exec_command', 'ExitPlanMode', 'ExitPlanModeTool']) {
    const pending = broker.request({ requestId: name, description: 'Plan ready', inputs: {}, toolCall: { id: name, type: 'function', function: { name, arguments: {} } } })
    expect(board.respondPlan('other', name, 'continue')).toBeFalse()
    expect(board.respondPlan('mine', name, 'revise', ' ')).toBeFalse()
    expect(board.respondPlan('mine', name, 'continue')).toBe(name === 'ExitPlanModeTool')
    expect(board.respondPermission(name, 'reject')).toBe(name !== 'ExitPlanModeTool')
    expect(await pending).toBe(name === 'ExitPlanModeTool' ? 'approve' : 'reject')
    expect(board.respondPlan('mine', name, 'continue')).toBeFalse()
  }
})

test('a session grant never silently approves a second plan', async () => {
  const board = new DaemonInteractionBoard()
  const broker = board.permissionBroker('plan')
  const ask = (requestId: string) => broker.request({ requestId, description: 'Exit plan', inputs: {}, toolCall: { id: requestId, type: 'function', function: { name: 'ExitPlanModeTool', arguments: {} } } })
  const a = ask('first')
  expect(board.respondPermission('first', 'approve_for_session')).toBe(true)
  await a
  const b = ask('revised')
  expect(board.pendingPermissionIds()).toEqual(['revised'])
  board.respondPermission('revised', 'reject'); expect(await b).toBe('reject')
})

function acpInteractionFixture() {
  const events: DaemonEvent[] = []
  const host = {
    interactions: new DaemonInteractionBoard(),
    pendingAcpQuestions: new Map(), pendingAcpApprovalIds: new Map(), questionOwners: new Map(),
    approvalOwners: new Map(), pendingInteractionFrames: new Map(), acpApprovalOptionChoices: new Map(), acpNonPermanentApprovals: new Set(),
    acpBridgeHost: { getBinding: () => undefined, isTurboMode: () => true }, touchAcpOutOfTurnWakeup: () => {},
  } as unknown as DaemonServerHost
  const input = { session: { id: 's', cwd: '/tmp' } as DaemonSession, emit: (e: DaemonEvent) => { events.push(e) }, effectivePermissionMode: 'accept-all' }
  const answer = (answers: Record<string, string>) => {
    const id = String(events.at(-1)?.payload.id)
    const pending = host.pendingAcpQuestions.get(id)
    expect(pending).toBeDefined()
    host.pendingAcpQuestions.delete(id); pending!.resolve(answers)
  }
  return { host, events, answer, elicit: createAcpElicitationHandler(host, input), permit: createAcpPermissionHandler(host, input) }
}

test('ACP empty forms need explicit confirmation, and unrelated text does not authorize an external link', async () => {
  const { events, answer, elicit } = acpInteractionFixture()
  const form = parseElicitationRequest({ sessionId: 's', mode: 'form', message: 'Continue?', requestedSchema: { type: 'object', properties: {} } })
  const no = elicit(form)
  expect(events[0]?.payload.questions).toMatchObject([{ id: 'confirmation', options: ['Continue', 'Decline'] }])
  answer({ confirmation: 'Decline' }); expect(await no).toEqual({ action: 'decline' })
  const yes = elicit(form)
  answer({ confirmation: 'Continue' }); expect(await yes).toEqual({ action: 'accept', content: {} })
  const url = elicit({ ...form, mode: 'url', url: 'https://example.test/authorize' })
  answer({ unrelated: 'yes' }); expect(await url).toEqual({ action: 'decline' })
})

test('ACP Turbo waits for user choices and plan reviews without converting a single grant to permanent access', async () => {
  const { events, host, answer, permit } = acpInteractionFixture()
  const options = [{ optionId: 'a', name: 'Report' }, { optionId: 'b', name: 'Report' }]
  const pending = permit({ sessionId: 's', title: 'Choose', toolCallId: 'interaction_choice', toolName: 'Pick', options })
  expect(events[0]?.type).toBe('question_request')
  answer({ interaction_choice: '2. Report' })
  expect(await pending).toEqual({ outcome: 'selected', optionId: 'b' })
  const review = permit({ sessionId: 's', title: 'Review', toolCallId: 'plan', toolName: 'ExitPlanMode', options: [{ optionId: 'yes', name: 'Allow', kind: 'allow_once' }] })
  expect(events.at(-1)?.type).toBe('approval_request')
  host.interactions.respondPermission(String(events.at(-1)?.payload.id), 'reject')
  expect(await review).toEqual({ outcome: 'cancelled' })
  expect(selectAcpPermissionOption([{ optionId: 'forever', name: 'Always allow', kind: 'allow_always' }], 'approve')).toEqual({ outcome: 'cancelled' })
})
