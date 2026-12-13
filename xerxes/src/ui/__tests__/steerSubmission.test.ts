// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { testRender } from '@opentui/react/test-utils'
import { act, createElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { addAttachment, clearAttachments, getAttachments, type PendingAttachment } from '../app/attachmentsStore.js'
import type { ComposerActions, ComposerRefs, ComposerState } from '../app/interfaces.js'
import { turnController } from '../app/turnController.js'
import { steerWasAccepted, useSubmission } from '../app/useSubmission.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { queuedMessage } from '../domain/queuedMessage.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { Msg } from '../types.js'

const deferred = <T,>() => Promise.withResolvers<T>()
const attachment: PendingAttachment = { data: 'iVBORw0KGgo=', mediaType: 'image/png', name: 'retry.png', path: '/tmp/retry.png', size: 8 }
const imgPayload = [{ data: attachment.data, media_type: attachment.mediaType }]

async function withSubmission(
  request: ReturnType<typeof vi.fn>,
  uiPatch: Parameters<typeof patchUiState>[0],
  fn: (f: {
    composerActions: ComposerActions; composerRefs: ComposerRefs; messages: Msg[]
    queueRef: { current: ReturnType<typeof queuedMessage>[] }; rendered: Awaited<ReturnType<typeof testRender>>
    submission: ReturnType<typeof useSubmission>; sys: ReturnType<typeof vi.fn>
    dispatch: (text: string) => void; flush: () => Promise<void>
  }) => Promise<void> | void
) {
  patchUiState(uiPatch)
  const messages: Msg[] = [], queueRef = { current: [] as ReturnType<typeof queuedMessage>[] }
  const submitRef = { current: (_v: string) => undefined }, slashRef = { current: (_v: string) => true }, sys = vi.fn()
  const composerActions = {
    clearIn: vi.fn(), enqueue: vi.fn((s: string, d = s) => { queueRef.current.push(queuedMessage(d, s)) }),
    holdForSwitch: vi.fn((m: ReturnType<typeof queuedMessage>) => { queueRef.current.push(m) }),
    pushHistory: vi.fn(), setInput: vi.fn(), setInputBuf: vi.fn(), setQueueEdit: vi.fn(), syncQueue: vi.fn()
  } as unknown as ComposerActions
  const composerRefs = { historyDraftRef: { current: '' }, historyRef: { current: [] }, queueEditRef: { current: null as null | number }, queueRef, submitRef } satisfies ComposerRefs
  const composerState = { compIdx: 0, compReplace: 0, completions: [], historyIdx: null, input: '', inputBuf: [], pasteSnips: [], queueEditIdx: null, queuedDisplay: [] } satisfies ComposerState
  let submission: ReturnType<typeof useSubmission> | undefined
  const Probe = () => {
    submission = useSubmission({
      appendMessage: m => messages.push(m), composerActions, composerRefs, composerState,
      gw: { request } as unknown as GatewayClient, maybeGoodVibes: vi.fn(),
      removeMessage: m => { const i = messages.indexOf(m); if (i >= 0) messages.splice(i, 1) },
      setLastUserMsg: vi.fn(), slashRef, submitRef, sys
    })
    return null
  }
  const rendered = await testRender(createElement(Probe), { height: 6, width: 40 })
  await rendered.flush()
  if (!submission) throw new Error('submission hook did not mount')
  const dispatch = (text: string) => act(() => submission!.dispatchSubmission(text))
  try { await fn({ composerActions, composerRefs, messages, queueRef, rendered, submission, sys, dispatch, flush: () => rendered.flush() }) }
  finally { act(() => rendered.renderer.destroy()) }
}

afterEach(() => { clearAttachments(); turnController.fullReset(); resetUiState() })

describe('steer submission acknowledgement', () => {
  it('dismisses only the reflection sticky notice on the next submitted message', () =>
    withSubmission(vi.fn().mockResolvedValue({ ok: true }), { busy: false, sid: 'session-a' }, f => {
      turnController.showNotice({ key: 'reflection', kind: 'sticky', text: 'Review proposal' })
      expect(getUiState().notice?.kind).toBe('sticky')
      f.dispatch('Next message'); expect(getUiState().notice).toBeNull()
      patchUiState({ busy: false })
      turnController.showNotice({ key: 'credits', kind: 'sticky', text: 'Credits need attention' })
      f.dispatch('Another message'); expect(getUiState().notice?.key).toBe('credits')
    }))

  it('keeps rejected busy submissions paired with their images for retry', () => {
    const request = vi.fn().mockRejectedValueOnce(new Error('session busy')).mockResolvedValue({ ok: true })
    return withSubmission(request, { busy: false, sid: 'session-a' }, async f => {
      addAttachment(attachment); f.dispatch('see'); await f.flush()
      expect(getAttachments()).toEqual([]); expect(f.queueRef.current[0]?.images).toEqual([attachment])
      const id = f.queueRef.current[0]!.submissionId
      patchUiState({ busy: false }); act(() => f.submission.sendQueued(f.queueRef.current.shift()!)); await f.flush()
      expect(request).toHaveBeenLastCalledWith('prompt.submit', expect.objectContaining({ submission_id: id, text: 'see', images: imgPayload }))
    })
  })

  it.each([
    ['server.ts prose', new Error('a turn is already active for this session')],
    ['runtime.ts prose', new Error('A turn is already active for this session')],
    ['structured code', Object.assign(new Error('rejected'), { code: 'turn-active' })]
  ] as const)('re-queues a turn-active refusal rather than discarding it (%s)', (_label, rejection) =>
    withSubmission(vi.fn().mockRejectedValueOnce(rejection).mockResolvedValue({ ok: true }), { busy: false, sid: 'session-a' }, async f => {
      f.dispatch('keep this prompt'); await f.flush()
      expect(f.queueRef.current[0]?.submitText).toBe('keep this prompt')
      expect(getUiState().status).toBe('queued for next turn')
      expect(f.sys).not.toHaveBeenCalledWith(expect.stringContaining('error'))
    }))

  it('queues a busy image with its text and never lends it to another message', () => {
    const request = vi.fn(() => Promise.resolve({ ok: true }))
    return withSubmission(request, { busy: true, busyInputMode: 'steer', sid: 'session-a' }, async f => {
      addAttachment(attachment); f.dispatch('see')
      expect(request).not.toHaveBeenCalled(); expect(getAttachments()).toEqual([])
      expect(f.queueRef.current[0]).toMatchObject({ displayText: 'see', images: [attachment] })
      expect(f.sys).toHaveBeenCalledWith(expect.stringContaining('Image and message queued together'))
      const later = { ...attachment, name: 'later.png', path: '/tmp/later.png' }
      addAttachment(later); patchUiState({ busy: false })
      act(() => f.submission.sendQueued(f.queueRef.current.shift()!)); await f.flush()
      expect(request).toHaveBeenLastCalledWith('prompt.submit', expect.objectContaining({ text: 'see', images: imgPayload }))
      expect(getAttachments()).toEqual([later])
    })
  })

  it('accepts the native daemon ok response produced when Enter sends a steer', () => { expect(steerWasAccepted({ ok: true })).toBe(true) })
  it('accepts the legacy queued response and rejects explicit failures', () => {
    expect(steerWasAccepted({ status: 'queued' })).toBe(true); expect(steerWasAccepted({ ok: false, status: 'rejected' })).toBe(false); expect(steerWasAccepted(null)).toBe(false)
  })

  it('ignores a late steer failure after the user switches live sessions', () => {
    const response = deferred<never>()
    return withSubmission(vi.fn(() => response.promise), { busy: true, busyInputMode: 'steer', sid: 'session-a' }, async f => {
      f.dispatch('keep working'); patchUiState({ busy: true, sid: 'session-b' })
      response.reject(new Error('old session rejected steer')); await f.flush()
      expect(f.queueRef.current).toEqual([]); expect(f.sys).not.toHaveBeenCalled(); expect(getUiState()).toMatchObject({ busy: true, sid: 'session-b' })
    })
  })

  it('sends a rejected steer as the next turn when its original turn already settled', () => {
    const steer = deferred<{ ok: false; status: 'rejected' }>()
    const request = vi.fn((m: string) => m === 'session.steer' ? steer.promise : Promise.resolve({ ok: true }))
    return withSubmission(request, { busy: true, busyInputMode: 'steer', sid: 'session-a' }, async f => {
      f.dispatch('next step'); patchUiState({ busy: false }); steer.resolve({ ok: false, status: 'rejected' }); await f.flush()
      expect(request).toHaveBeenLastCalledWith('prompt.submit', expect.objectContaining({ session_id: 'session-a', text: 'next step' }))
      expect(f.queueRef.current).toEqual([]); expect(f.sys).toHaveBeenCalledWith('steer rejected after the turn settled — sending as next turn')
    })
  })

  it('rolls back a rejected optimistic prompt and restores its attachments', () => {
    const response = deferred<never>(); addAttachment(attachment)
    return withSubmission(vi.fn(() => response.promise), { busy: false, sid: 'session-a' }, async f => {
      f.dispatch('inspect this image')
      expect(f.messages).toEqual([{ images: [{ mediaType: attachment.mediaType, name: attachment.name, size: attachment.size }], role: 'user', text: 'inspect this image' }])
      expect(getAttachments()).toEqual([])
      response.reject(new Error('transport unavailable')); await f.flush()
      expect(f.messages).toEqual([]); expect(getAttachments()).toEqual([attachment])
      expect(f.sys).toHaveBeenCalledWith('error: transport unavailable'); expect(getUiState()).toMatchObject({ busy: false, status: 'ready' })
    })
  })

  it('does not submit an interpolated prompt into a session selected while expansion was pending', () => {
    const shell = deferred<{ code: number; stderr: string; stdout: string }>()
    const request = vi.fn((m: string) => m === 'shell.exec' ? shell.promise : Promise.resolve({ ok: true }))
    return withSubmission(request, { busy: false, sid: 'session-a' }, async f => {
      f.dispatch('working tree: {!pwd}'); patchUiState({ busy: true, sid: 'session-b', status: 'running…' })
      shell.resolve({ code: 0, stderr: '', stdout: '/work/a' }); await f.flush()
      expect(request).toHaveBeenCalledOnce(); expect(request).toHaveBeenCalledWith('shell.exec', { command: 'pwd' })
      expect(getUiState()).toMatchObject({ busy: true, sid: 'session-b', status: 'running…' })
    })
  })

  it('does not publish late shell output or clear busy state in a newly selected session', () => {
    const shell = deferred<{ code: number; stderr: string; stdout: string }>()
    return withSubmission(vi.fn(() => shell.promise), { busy: false, sid: 'session-a' }, async f => {
      f.dispatch('!sleep 1'); patchUiState({ busy: true, sid: 'session-b', status: 'running…' })
      shell.resolve({ code: 0, stderr: '', stdout: 'finished in A' }); await f.flush()
      expect(f.sys).not.toHaveBeenCalled(); expect(getUiState()).toMatchObject({ busy: true, sid: 'session-b', status: 'running…' })
    })
  })
})

it.each([0, 2])('shows shell output and starts one model follow-up for exit %s', code => {
  const request = vi.fn(async (m: string) => m === 'shell.exec' ? { code, stdout: 'src\nREADME.md', stderr: code ? 'partial failure' : '' } : { ok: true })
  return withSubmission(request, { busy: false, sid: 'session-a' }, async f => {
    await act(async () => { f.submission.dispatchSubmission('!ls'); await Bun.sleep(0) }); await f.flush()
    expect(f.sys).toHaveBeenCalledWith(code ? 'src\nREADME.md\npartial failure' : 'src\nREADME.md')
    expect(request).toHaveBeenCalledTimes(2)
    expect(request).toHaveBeenLastCalledWith('prompt.submit', expect.objectContaining({ session_id: 'session-a', text: expect.stringContaining('stdout:\nsrc\nREADME.md'), display_text: expect.stringContaining('README.md') }))
    expect(getUiState().busy).toBe(true)
  })
})

it('keeps visible output and releases busy state if shell follow-up is rejected', () => {
  const request = vi.fn(async (m: string) => { if (m === 'shell.exec') return { code: 0, stdout: 'files', stderr: '' }; throw new Error('provider unavailable') })
  return withSubmission(request, { busy: false, sid: 'session-a' }, async f => {
    await act(async () => { f.submission.dispatchSubmission('!ls'); await Bun.sleep(0) }); await f.flush()
    expect(f.sys).toHaveBeenCalledWith('files'); expect(f.sys).toHaveBeenCalledWith('error: provider unavailable'); expect(getUiState().busy).toBe(false)
  })
})

it('queues a bang command while the model is working instead of racing its follow-up', () => {
  const request = vi.fn()
  return withSubmission(request, { busy: true, sid: 'session-a' }, f => {
    f.dispatch('!ls'); expect(request).not.toHaveBeenCalled(); expect(f.queueRef.current[0]?.submitText).toBe('!ls'); expect(getUiState().busy).toBe(true)
  })
})

it('holds a prompt typed while /new or a tab switch is in flight instead of sending it to the session being left', () => {
  const request = vi.fn().mockResolvedValue({ ok: true })
  return withSubmission(request, { busy: false, sid: 'old-session', switching: true }, async f => {
    f.dispatch('first prompt for the new chat'); await f.flush()
    expect(request).not.toHaveBeenCalled(); expect(f.messages).toEqual([]); expect(getUiState().busy).toBe(false)
    expect(f.composerActions.holdForSwitch).toHaveBeenCalledWith(expect.objectContaining({ submitText: 'first prompt for the new chat' }))
    expect(f.queueRef.current.map(m => m.submitText)).toEqual(['first prompt for the new chat'])
  })
})

it('finishes a queue edit in place during a session switch instead of holding a second copy', () => {
  const request = vi.fn().mockResolvedValue({ ok: true })
  return withSubmission(request, { busy: false, sid: 'old-session', switching: true }, async f => {
    f.queueRef.current.push(queuedMessage('draft follow-up')); f.composerRefs.queueEditRef.current = 0
    f.dispatch('edited follow-up'); await f.flush()
    expect(request).not.toHaveBeenCalled(); expect(f.composerActions.holdForSwitch).not.toHaveBeenCalled()
    expect(f.composerActions.setQueueEdit).toHaveBeenCalledWith(null); expect(f.queueRef.current.map(m => m.submitText)).toEqual(['edited follow-up'])
  })
})
