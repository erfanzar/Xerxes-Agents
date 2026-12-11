// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Mockup 10: direct approval letters y/a/n beside the numeric quick-select.
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { ApprovalReq } from '../types.js'
import { GatewayProvider } from '../app/gatewayContext.js'
import { $overlayState, resetOverlayState, patchOverlayState } from '../app/overlayStore.js'
import { PromptZone, approvalKeyChoice } from '../opentui/appLayout.js'
import { DEFAULT_THEME } from '../theme.js'

const approval = (overrides: Partial<ApprovalReq> = {}): ApprovalReq => ({
  allowPermanent: true,
  command: 'git push origin main',
  description: 'Push to the shared remote',
  requestId: 'req-1',
  ...overrides
})

describe('approvalKeyChoice', () => {
  it('binds y/a/n to once/session/deny', () => {
    expect(approvalKeyChoice('y')).toBe('once')
    expect(approvalKeyChoice('a')).toBe('session')
    expect(approvalKeyChoice('n')).toBe('deny')
  })

  it('accepts uppercase and rejects everything else', () => {
    expect(approvalKeyChoice('Y')).toBe('once')
    // 'a' is the session-scoped option — never the permanent always.
    expect(approvalKeyChoice('a')).not.toBe('always')
    expect(approvalKeyChoice('1')).toBeNull()
    expect(approvalKeyChoice('escape')).toBeNull()
  })
})

describe('PromptZone approval keys', () => {
  const harness = async () => {
    const answer = vi.fn()
    // Tall enough that the whole card — hint row included — fits the frame.
    const session = await testRender(<PromptZone actions={{ answerApproval: answer } as never} />, {
      height: 44,
      width: 90
    })
    await session.flush()
    return { answer, session }
  }

  it('states each answer with its consequence and honours the direct letters', async () => {
    act(() => patchOverlayState({ approval: approval() }))
    const { answer, session } = await harness()
    try {
      const out = session.captureCharFrame()

      expect(out).toContain('Approve action')
      expect(out).toContain('git push origin main')
      expect(out).toContain('Push to the shared remote')
      expect(out).not.toContain('⎿')
      // Every answer carries clean numbering + what it costs you next time.
      expect(out).toContain('> 1. Allow once')
      expect(out).toContain('asks again next time')
      expect(out).toContain('2. Allow for this session')
      expect(out).toContain('3. Always allow this command')
      expect(out).toContain('4. Deny')

      act(() => session.mockInput.pressKey('y'))
      expect(answer).toHaveBeenLastCalledWith('once')
      act(() => session.mockInput.pressKey('a'))
      expect(answer).toHaveBeenLastCalledWith('session')
      act(() => session.mockInput.pressKey('n'))
      expect(answer).toHaveBeenLastCalledWith('deny')
    } finally {
      resetOverlayState()
      session.renderer.destroy()
    }
  })

  it('keeps numeric quick-select working and honors hidden permanent option', async () => {
    act(() => patchOverlayState({ approval: approval({ allowPermanent: false }) }))
    const { answer, session } = await harness()
    try {
      act(() => session.mockInput.pressKey('2'))
      // opts without 'always': once, session, deny → 2 is still session.
      expect(answer).toHaveBeenLastCalledWith('session')
      act(() => session.mockInput.pressKey('3'))
      expect(answer).toHaveBeenLastCalledWith('deny')
      // Esc denies too, but OpenTUI's mock keyboard cannot emit Escape
      // (pressKey('escape') types the literal word); that branch is
      // unchanged production code guarded by name === 'escape'.
    } finally {
      resetOverlayState()
      session.renderer.destroy()
    }
  })

  it('renders the saved plan artifact Markdown directly inside the ExitPlanModeTool approval drawer and opens full screen on o', async () => {
    const answer = vi.fn()
    const rpc = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'artifacts.list') {
        return {
          ok: true,
          artifacts: [
            { id: 'art-notes', title: 'Scratch notes', kind: 'markdown', size: 42, created_at: '2026-12-10T00:00:00Z', updated_at: '2026-12-10T00:01:00Z', pinned: false, version: 1 },
            { id: 'art-plan-1', title: 'Desktop UI Redesign Plan', kind: 'markdown', size: 220, created_at: '2026-12-10T00:02:00Z', updated_at: '2026-12-10T00:05:00Z', pinned: false, version: 1 }
          ]
        }
      }
      if (method === 'artifacts.read' && params?.id === 'art-plan-1') {
        return {
          ok: true,
          artifact: {
            id: 'art-plan-1',
            title: 'Desktop UI Redesign Plan',
            kind: 'markdown',
            content: '## Phase 1\n\n- Unclip Inbox markdown container\n- Rename Dots to Satraps'
          }
        }
      }
      return { ok: false }
    })

    act(() => patchOverlayState({ approval: approval({ command: 'ExitPlanModeTool()', description: 'Leave plan mode' }) }))
    const session = await testRender(
      <GatewayProvider value={{ gw: {} as never, rpc: rpc as never }}>
        <PromptZone actions={{ answerApproval: answer } as never} />
      </GatewayProvider>,
      { height: 44, width: 100 }
    )
    try {
      await vi.waitFor(async () => {
        await session.flush()
        const out = session.captureCharFrame()
        expect(out).toContain('Plan ready — Desktop UI Redesign Plan')
        expect(out).toContain('Unclip Inbox markdown container')
        expect(out).toContain('Rename Dots to Satraps')
        expect(out).toContain('1. Approve plan & start building')
        expect(out).toContain('2. Keep planning')
      })

      act(() => session.mockInput.pressKey('o'))
      expect($overlayState.get().artifacts).toBe('art-plan-1')

      // While full-screen ArtifactOverlay is open, PromptZone must not steal approval keys.
      act(() => session.mockInput.pressKey('y'))
      expect(answer).not.toHaveBeenCalled()

      // Closing artifacts returns control to PromptZone.
      act(() => patchOverlayState({ artifacts: false }))
      act(() => session.mockInput.pressKey('y'))
      expect(answer).toHaveBeenLastCalledWith('once')
    } finally {
      resetOverlayState()
      session.renderer.destroy()
    }
  })
})
