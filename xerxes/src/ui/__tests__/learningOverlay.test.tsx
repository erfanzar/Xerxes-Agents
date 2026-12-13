// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { EventEmitter } from 'node:events'
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useLearningSync } from '../app/useLearningSync.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { LearningListResponse } from '../gatewayTypes.js'
import { SessionHeader } from '../opentui/appChrome.js'
import { LearningOverlay } from '../opentui/learningOverlay.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, frameText, makeDeferred, pressEscape, pressKey, pressKeys, settle, withGateway, withScreen } from './support/overlayRenderHarness.js'

const catalog = (): Extract<LearningListResponse, { ok: true }> => ({
  ok: true, workspace: '/repo', counts: { pending_proposals: 1, pending_lessons: 1 },
  proposals: [{ id: 'p1', workspace: '/repo', status: 'pending', createdAt: 1, updatedAt: 1,
    proposal: { kind: 'skill_create', target: 'safe-build', rationale: 'Use the verified [OBSERVATION]', evidence: ['[OBSERVATION] build passed'], skill: { description: 'Build safely', instructions: 'Run the focused checks.', files: { 'examples/test.ts': 'exact file content' } } } }],
  lessons: [
    { id: 'l1', workspace: '/repo', cue: 'before build', lesson: 'Check the runtime', confidence: 0.9, reviewStatus: 'pending', agentId: 'main', createdAt: 1, evidence: { kind: 'test', command: 'bun test', exitCode: 0, summary: 'tests pass' } },
    { id: 'l2', workspace: '/repo', cue: 'approved cue', lesson: 'Keep native tools', confidence: 1, reviewStatus: 'approved', agentId: 'main', createdAt: 2, evidence: { kind: 'tool_call', toolCallId: 't1', toolName: 'ReadFile', summary: 'checked' } },
  ],
})
afterEach(() => { resetOverlayState(); resetUiState() })

const openLearning = <T,>(fn: Parameters<typeof withGateway<T>>[1], width = 80, height = 24, reject = false) => {
  const data = catalog()
  patchUiState({ sid: 's1', info: { model: 'model', tools: {}, skills: {}, cwd: '/repo' } })
  patchOverlayState({ learning: true })
  return withGateway(<LearningOverlay />, fn, {
    width, height, kittyKeyboard: true,
    rpc: async (method, params) => {
      if (method === 'learning.list') return data
      if (method === 'learning.review') {
        if (reject) return { ok: false, report: 'Lint: missing description', error: 'Cannot apply proposal' }
        if (params?.target === 'proposal') data.proposals = data.proposals.map(p => ({ ...p, status: 'applied' }))
        data.counts = { pending_proposals: 0, pending_lessons: 0 }
        return { ok: true, report: 'Human review saved' }
      }
      throw new Error('Unexpected RPC ' + method)
    },
  })
}

it.each([[80, 24], [40, 18]])('lists proposals and lessons and keeps navigation visible at %ix%i', (width, height) => openLearning(async ({ screen, rpc }) => {
  expect(rpc).toHaveBeenCalledWith('learning.list', { session_key: 's1' }, { reportError: false })
  expectFrame(screen, ['Proposals', 'Lessons', 'safe-build', 'Esc'])
  await pressKey(screen, 'RETURN'); expectFrame(screen, ['skill_create'])
  await pressEscape(screen); expect(getOverlayState().learning).toBe(true)
  await pressKey(screen, 'TAB'); expectFrame(screen, ['before build'])
  act(() => resetFlowOverlays()); expect(getOverlayState().learning).toBe(true)
  await pressEscape(screen); expect(getOverlayState().learning).toBe(false)
}, width, height))

it('shows the full proposed content and quoted evidence with keyboard scrolling', () => openLearning(async ({ screen }) => {
  await pressKey(screen, 'RETURN'); expectFrame(screen, ['[OBSERVATION] build passed'])
  await pressKey(screen, 'END'); expectFrame(screen, ['exact file content'])
}))

it('approves once, refreshes counts, keeps the result and disallows further actions on outcomes', () => openLearning(async ({ screen, rpc }) => {
  act(() => { screen.mockInput.pressKey('a'); screen.mockInput.pressKey('a') }); await settle(screen)
  const reviews = rpc.mock.calls.filter(([m]) => m === 'learning.review')
  expect(reviews).toHaveLength(1)
  expect(reviews[0]).toEqual(['learning.review', { session_key: 's1', target: 'proposal', id: 'p1', action: 'approve' }, { reportError: false }])
  expectFrame(screen, ['Human review saved', 'applied'])
  expect(getUiState().pendingProposals + getUiState().pendingLessons).toBe(0)
  await pressKeys(screen, ['a', 'r', 'b'])
  expect(rpc.mock.calls.filter(([m]) => m === 'learning.review')).toHaveLength(1)
}))

it('renders the report and error exactly once in the scrollable detail', () => openLearning(async ({ screen }) => {
  await pressKeys(screen, ['RETURN', 'a', 'END'])
  const frame = frameText(screen)
  expect(frame.match(/Lint: missing description/g)).toHaveLength(1)
  expect(frame.match(/Cannot apply proposal/g)).toHaveLength(1)
}, 100, 50, true))

it('requires a reason before submitting a rejection', () => openLearning(async ({ screen, rpc }) => {
  await pressKeys(screen, ['r', 'RETURN']); await settle(screen)
  expect(rpc.mock.calls.filter(([m]) => m === 'learning.review')).toHaveLength(0)
  const reasonFrame = frameText(screen)
  expectFrame(reasonFrame, ['Reason required'], ['█'])
  expect(reasonFrame.replace(/\n$/, '').split('\n').at(-1)?.trim()).toBe('')
  await pressKeys(screen, [{ type: 'Not reusable' }, 'RETURN'])
  expect(rpc).toHaveBeenCalledWith('learning.review', { session_key: 's1', target: 'proposal', id: 'p1', action: 'reject', reason: 'Not reusable' }, { reportError: false })
  expectFrame(screen, ['Cannot apply proposal', 'Lint: missing description'])
  expect(getOverlayState().learning).toBe(true)
}, 80, 24, true))

it('pages an approved lesson with Ctrl+B without opening rollback', () => openLearning(async ({ screen }) => {
  await pressKeys(screen, ['TAB', { arrow: 'down' }, 'RETURN', 'END'])
  expectFrame(screen, [], ['Cue: approved cue'])
  await pressKey(screen, 'b', { ctrl: true })
  expectFrame(screen, ['Cue: approved cue'], ['Rollback reason'])
}, 40, 10))

it('allows rollback only for approved lessons with a reason', () => openLearning(async ({ screen, rpc }) => {
  await pressKeys(screen, ['b', 'TAB', 'b']); expectFrame(screen, [], ['Rollback reason'])
  await pressKeys(screen, [{ arrow: 'down' }, 'b', 'RETURN'])
  expect(rpc.mock.calls.filter(([m]) => m === 'learning.review')).toHaveLength(0)
  await pressKeys(screen, [{ type: 'Outdated' }, 'RETURN'])
  expect(rpc).toHaveBeenCalledWith('learning.review', { session_key: 's1', target: 'lesson', id: 'l2', action: 'rollback', reason: 'Outdated' }, { reportError: false })
}))

it('keeps a list failure inline and remains cancellable without approval', async () => {
  patchUiState({ sid: 's1' }); patchOverlayState({ learning: true })
  await withGateway(<LearningOverlay />, async ({ screen, rpc }) => {
    expectFrame(screen, ['Learning store unavailable', 'Ctrl+R retry'])
    await pressKey(screen, 'a'); expect(rpc).toHaveBeenCalledTimes(1)
    await pressEscape(screen); expect(getOverlayState().learning).toBe(false)
  }, { width: 40, height: 18, kittyKeyboard: true, rpc: async () => { throw new Error('Learning store unavailable') } })
})

it('does not regress count broadcasts with a stale list or leak responses across session switches', async () => {
  const events = new EventEmitter(), initial = makeDeferred<LearningListResponse>(), replacement = makeDeferred<LearningListResponse>()
  const request = vi.fn().mockReturnValueOnce(initial.promise).mockReturnValueOnce(replacement.promise)
  const Probe = () => { useLearningSync(Object.assign(events, { request }) as unknown as GatewayClient); return null }
  patchUiState({ sid: 's1', info: { model: '', skills: {}, tools: {}, cwd: '/repo' } })
  await withScreen(<Probe />, async ({ screen }) => {
    act(() => events.emit('event', { type: 'learning.changed', payload: { workspace: '/repo', counts: { pending_proposals: 4, pending_lessons: 3 } } }))
    await act(async () => { initial.resolve(catalog()) })
    expect(getUiState().pendingProposals + getUiState().pendingLessons).toBe(7)
    act(() => patchUiState({ sid: 's2' })); await settle(screen)
    act(() => patchUiState({ sid: 's3' }))
    await act(async () => { replacement.resolve(catalog()) })
    expect(getUiState().pendingProposals + getUiState().pendingLessons).toBe(7)
  }, { width: 40, height: 18 })
  expect(events.listenerCount('event')).toBe(0)
})

it.each([[80, 24], [40, 18]])('fetches on connect/session switch, uses broadcasts without polling and hides a zero chip at %ix%i', async (width, height) => {
  const events = new EventEmitter(), request = vi.fn(async () => catalog())
  const Probe = () => { useLearningSync(Object.assign(events, { request }) as unknown as GatewayClient); return <SessionHeader t={DEFAULT_THEME} sessionTitle="Existing chat" /> }
  const emitChanged = (workspace: string, p: number, l: number) => act(() => { events.emit('event', { type: 'learning.changed', payload: { workspace, counts: { pending_proposals: p, pending_lessons: l } } }) })
  patchUiState({ sid: 's1', info: { model: '', skills: {}, tools: {}, cwd: '/repo' } })
  await withScreen(<Probe />, async ({ screen }) => {
    expectFrame(screen, ['2 to review'])
    act(() => { events.emit('event', { type: 'gateway.ready' }) }); await settle(screen)
    expect(request).toHaveBeenCalledTimes(2)
    act(() => patchUiState({ sid: 's2' })); await settle(screen)
    expect(request).toHaveBeenLastCalledWith('learning.list', { session_key: 's2' })
    const before = request.mock.calls.length
    emitChanged('/other', 99, 99); await settle(screen); expectFrame(screen, ['2 to review'])
    emitChanged('/repo', 3, 1); await settle(screen); expectFrame(screen, ['4 to review'])
    const state = getUiState()
    emitChanged('/repo', 3, 1); expect(getUiState()).toBe(state)
    emitChanged('/repo', 0, 0); await settle(screen); expectFrame(screen, [], ['to review'])
    expect(request).toHaveBeenCalledTimes(before)
  }, { width, height })
})
