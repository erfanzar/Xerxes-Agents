// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { $overlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { PromptZone, approvalKeyChoice } from '../opentui/appLayout.js'
import type { ApprovalReq } from '../types.js'
import { expectFrame, pressKey, waitForFrame, withGateway, withScreen } from './support/overlayRenderHarness.js'

const approval = (over: Partial<ApprovalReq> = {}): ApprovalReq => ({
  allowPermanent: true, command: 'git push origin main', description: 'Push to the shared remote', requestId: 'req-1', ...over,
})

describe('approvalKeyChoice', () => {
  it('binds y/a/n to once/session/deny', () => {
    expect(approvalKeyChoice('y')).toBe('once'); expect(approvalKeyChoice('a')).toBe('session'); expect(approvalKeyChoice('n')).toBe('deny')
  })
  it('accepts uppercase and rejects everything else', () => {
    expect(approvalKeyChoice('Y')).toBe('once'); expect(approvalKeyChoice('a')).not.toBe('always')
    expect(approvalKeyChoice('1')).toBeNull(); expect(approvalKeyChoice('escape')).toBeNull()
  })
})

describe('PromptZone approval keys', () => {
  afterEach(() => resetOverlayState())

  it('states each answer with its consequence and honours the direct letters', async () => {
    const answer = vi.fn()
    act(() => patchOverlayState({ approval: approval() }))
    await withScreen(<PromptZone actions={{ answerApproval: answer } as never} />, async ({ screen }) => {
      expectFrame(screen, ['Approve action', 'git push origin main', 'Push to the shared remote', '> 1. Allow once', 'asks again next time', '2. Allow for this session', '3. Always allow this command', '4. Deny'], ['⎿'])
      for (const [k, exp] of [['y', 'once'], ['a', 'session'], ['n', 'deny']] as const) { await pressKey(screen, k); expect(answer).toHaveBeenLastCalledWith(exp) }
    }, { height: 44, width: 90 })
  })

  it('keeps numeric quick-select working and honors hidden permanent option', async () => {
    const answer = vi.fn()
    act(() => patchOverlayState({ approval: approval({ allowPermanent: false }) }))
    await withScreen(<PromptZone actions={{ answerApproval: answer } as never} />, async ({ screen }) => {
      await pressKey(screen, '2'); expect(answer).toHaveBeenLastCalledWith('session')
      await pressKey(screen, '3'); expect(answer).toHaveBeenLastCalledWith('deny')
    }, { height: 44, width: 90 })
  })

  it('renders the saved plan artifact Markdown directly inside the ExitPlanModeTool approval drawer and opens full screen on o', async () => {
    const answer = vi.fn()
    const rpc = async (m: string, p?: Record<string, unknown>) => m === 'artifacts.list'
      ? { ok: true, artifacts: [
        { id: 'art-notes', title: 'Scratch notes', kind: 'markdown', size: 42, created_at: '2026-12-10T00:00:00Z', updated_at: '2026-12-10T00:01:00Z', pinned: false, version: 1 },
        { id: 'art-plan-1', title: 'Desktop UI Redesign Plan', kind: 'markdown', size: 220, created_at: '2026-12-10T00:02:00Z', updated_at: '2026-12-10T00:05:00Z', pinned: false, version: 1 },
      ] }
      : m === 'artifacts.read' && p?.id === 'art-plan-1'
        ? { ok: true, artifact: { id: 'art-plan-1', title: 'Desktop UI Redesign Plan', kind: 'markdown', content: '## Phase 1\n\n- Unclip Inbox markdown container\n- Rename Dots to Satraps' } }
        : { ok: false }
    act(() => patchOverlayState({ approval: approval({ command: 'ExitPlanModeTool()', description: 'Leave plan mode' }) }))
    await withGateway(<PromptZone actions={{ answerApproval: answer } as never} />, async ({ screen }) => {
      await waitForFrame(screen, f => f.includes('Plan ready — Desktop UI Redesign Plan') && f.includes('Unclip Inbox markdown container'))
      expectFrame(screen, ['Plan ready — Desktop UI Redesign Plan', 'Unclip Inbox markdown container', 'Rename Dots to Satraps', '1. Approve plan & start building', '2. Keep planning'])
      await pressKey(screen, 'o'); expect($overlayState.get().artifacts).toBe('art-plan-1')
      await pressKey(screen, 'y'); expect(answer).not.toHaveBeenCalled()
      act(() => patchOverlayState({ artifacts: false }))
      await pressKey(screen, 'y'); expect(answer).toHaveBeenLastCalledWith('once')
    }, { height: 44, width: 100, rpc })
  })
})
