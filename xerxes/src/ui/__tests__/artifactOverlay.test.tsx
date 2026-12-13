// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { patchUiState } from '../app/uiStore.js'
import { ArtifactOverlay } from '../opentui/artifactOverlay.js'
import { DARK_THEME } from '../theme.js'
import { expectFrame, pressEscape, pressKey, typeText, waitForCond, waitForFrame, withGateway } from './support/overlayRenderHarness.js'

const sampleArtifacts = [
  { id: 'art-goal-log', title: 'Goal Verification Log', kind: 'markdown', size: 1420, created_at: '2026-12-06T12:00:00Z', updated_at: '2026-12-06T12:45:00Z', pinned: true, version: 3 },
  { id: 'art-patch-notes', title: 'Round 64 Diff Summary', kind: 'code', language: 'ts', size: 512, created_at: '2026-12-06T12:10:00Z', updated_at: '2026-12-06T12:40:00Z', pinned: false, version: 1 },
] as const

afterEach(() => { resetOverlayState(); patchUiState({ sid: null }) })

describe('ArtifactOverlay and /artifacts slash command', () => {
  it('registers /artifacts and /artifact alias and preserves the overlay across turn completion', () => {
    const cmd = findSlashCommand('artifacts'), alias = findSlashCommand('artifact')
    expect(cmd).toBeDefined()
    expect(alias).toBe(cmd)
    cmd!.run('', {} as SlashRunCtx, 'artifacts')
    expect(getOverlayState().artifacts).toBe(true)
    resetFlowOverlays()
    expect(getOverlayState().artifacts).toBe(true)
    alias!.run('goal-log', {} as SlashRunCtx, 'artifact')
    expect(getOverlayState().artifacts).toBe('goal-log')
  })

  it.each([[180, 45], [40, 18]])('lists, previews styled markdown, copies, pins, filters, and closes at %ix%i', async (width, height) => {
    patchUiState({ sid: 'sess-art-1' })
    patchOverlayState({ artifacts: true })
    const copyFn = vi.fn(async () => ({ ok: true as const, method: 'pbcopy', chars: 42 }))
    const rpc = async (method: string, params?: Record<string, unknown>) => {
      if (method === 'artifacts.list') return { ok: true, artifacts: [...sampleArtifacts] }
      if (method === 'artifacts.read') {
        return params?.id === 'art-goal-log'
          ? { ok: true, artifact: { ...sampleArtifacts[0], content: '# Goal Summary\n\n## Round 64\n\n- Passed `check:runtime` and `test:ui`.\n\n### Next\n\nContinue to round 65.' } }
          : { ok: true, artifact: { ...sampleArtifacts[1], content: 'export const ready = true\n' } }
      }
      if (method === 'artifacts.pin') return { ok: true, artifact: { ...sampleArtifacts[0], pinned: Boolean(params?.pinned) } }
      return { ok: true }
    }
    await withGateway(<ArtifactOverlay copyFn={copyFn} t={DARK_THEME} />, async ({ screen, rpc: rpcSpy }) => {
      const frame = await waitForFrame(screen, f => f.includes('Goal Verification Log') && f.includes('Goal Summary'), 4000)
      expect(rpcSpy).toHaveBeenCalledWith('artifacts.list', { session_id: 'sess-art-1' })
      expect(rpcSpy).toHaveBeenCalledWith('artifacts.read', { session_id: 'sess-art-1', id: 'art-goal-log' })
      expectFrame(frame, ['Goal Verification Log', 'Goal Summary', 'Type to filter artifacts...', 'Keyboard:', ...(width >= 100 ? ['• Passed check:runtime'] : [])], ['█ype', '## Round 64', '### Next'])

      await pressKey(screen, 'c')
      await waitForCond(() => expect(copyFn).toHaveBeenCalledWith(expect.stringContaining('# Goal Summary')))

      await pressKey(screen, 'p')
      await waitForCond(() => expect(rpcSpy).toHaveBeenCalledWith('artifacts.pin', { session_id: 'sess-art-1', id: 'art-goal-log', pinned: false }))

      await typeText(screen, 'Diff')
      await waitForCond(() => expect(rpcSpy).toHaveBeenCalledWith('artifacts.read', { session_id: 'sess-art-1', id: 'art-patch-notes' }))

      await pressEscape(screen)
      expect(getOverlayState().artifacts).toBe(true)
      await pressEscape(screen)
      await waitForCond(() => expect(getOverlayState().artifacts).toBe(false))
    }, { width, height, rpc })
  })

  it('opens directly to a matching artifact when initialQuery is passed', async () => {
    const rpc = async (m: string) => m === 'artifacts.list'
      ? { ok: true, artifacts: [...sampleArtifacts] }
      : m === 'artifacts.read' ? { ok: true, artifact: { ...sampleArtifacts[1], content: 'export const matchedDirect = true\n' } } : { ok: true }
    await withGateway(<ArtifactOverlay initialQuery="Round 64" t={DARK_THEME} />, async ({ screen, rpc: rpcSpy }) => {
      await waitForFrame(screen, 'matchedDirect', 4000)
      expect(rpcSpy).toHaveBeenCalledWith('artifacts.read', { id: 'art-patch-notes' })
    }, { width: 140, height: 36, rpc })
  })

  it('renders Markdown tables as real formatted tables without raw pipe separator lines', async () => {
    const content = ['## Audit Table', '', '| Foreign name | New hint | Confirmed target |', '|---|---|---|', '| LS | ListDir | fileTools.ts |', '| MultiEdit | ApplyPatchTool | applyPatchTool.ts |', '', '```ts', 'const ok = true', '```'].join('\n')
    const rpc = async (m: string) => m === 'artifacts.list' ? { ok: true, artifacts: [sampleArtifacts[0]] } : m === 'artifacts.read' ? { ok: true, artifact: { ...sampleArtifacts[0], content } } : { ok: true }
    await withGateway(<ArtifactOverlay t={DARK_THEME} />, async ({ screen }) => {
      const frame = await waitForFrame(screen, f => f.includes('Foreign name') && f.includes('ApplyPatchTool') && f.includes('const ok = true'), 4000)
      expectFrame(frame, ['Foreign name', 'ApplyPatchTool', 'const ok = true'], ['|---|---|---|', '```ts', '## Audit Table'])
    }, { width: 160, height: 36, rpc })
  })

  it('shows a clean empty state when no artifacts exist yet', async () => {
    await withGateway(<ArtifactOverlay t={DARK_THEME} />, async ({ screen }) => {
      await waitForFrame(screen, 'No artifacts in this session yet.')
    }, { width: 120, height: 32, rpc: async () => ({ ok: true, artifacts: [] }) })
  })
})
