// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import type { SlashRunCtx } from '../app/slash/types.js'
import { patchUiState } from '../app/uiStore.js'
import { ArtifactOverlay } from '../opentui/artifactOverlay.js'
import { DARK_THEME } from '../theme.js'

const sampleArtifacts = [
  {
    id: 'art-goal-log',
    title: 'Goal Verification Log',
    kind: 'markdown',
    size: 1420,
    created_at: '2026-12-06T12:00:00Z',
    updated_at: '2026-12-06T12:45:00Z',
    pinned: true,
    version: 3
  },
  {
    id: 'art-patch-notes',
    title: 'Round 64 Diff Summary',
    kind: 'code',
    language: 'ts',
    size: 512,
    created_at: '2026-12-06T12:10:00Z',
    updated_at: '2026-12-06T12:40:00Z',
    pinned: false,
    version: 1
  }
] as const

afterEach(() => {
  resetOverlayState()
  patchUiState({ sid: null })
})

describe('ArtifactOverlay and /artifacts slash command', () => {
  it('registers /artifacts and /artifact alias and preserves the overlay across turn completion', () => {
    const cmd = findSlashCommand('artifacts')
    const alias = findSlashCommand('artifact')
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
    const copyFn = vi.fn(async () => ({ ok: true as const, method: 'pbcopy', chars: 42 }))
    const rpc = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'artifacts.list') return { ok: true, artifacts: [...sampleArtifacts] }
      if (method === 'artifacts.read') {
        if (params?.id === 'art-goal-log') {
          return {
            ok: true,
            artifact: {
              ...sampleArtifacts[0],
              content: '# Goal Summary\n\n## Round 64\n\n- Passed `check:runtime` and `test:ui`.\n\n### Next\n\nContinue to round 65.'
            }
          }
        }
        return {
          ok: true,
          artifact: {
            ...sampleArtifacts[1],
            content: 'export const ready = true\n'
          }
        }
      }
      if (method === 'artifacts.pin') {
        return { ok: true, artifact: { ...sampleArtifacts[0], pinned: Boolean(params?.pinned) } }
      }
      return { ok: true }
    })

    patchOverlayState({ artifacts: true })
    const screen = await testRender(
      <GatewayProvider value={{ rpc } as unknown as GatewayServices}>
        <ArtifactOverlay copyFn={copyFn} t={DARK_THEME} />
      </GatewayProvider>,
      { width, height }
    )
    try {
      await vi.waitFor(async () => {
        await screen.flush()
        const frame = screen.captureCharFrame()
        expect(frame).toContain('Goal Verification Log')
        expect(frame).toContain('Goal Summary')
      })

      const frame = screen.captureCharFrame()
      expect(rpc).toHaveBeenCalledWith('artifacts.list', { session_id: 'sess-art-1' })
      expect(rpc).toHaveBeenCalledWith('artifacts.read', { session_id: 'sess-art-1', id: 'art-goal-log' })
      expect(frame).toContain('Type to filter artifacts...')
      expect(frame).not.toContain('█ype')
      expect(frame).toContain('Keyboard:')
      expect(frame).not.toContain('## Round 64')
      expect(frame).not.toContain('### Next')
      if (width >= 100) {
        expect(frame).toContain('• Passed check:runtime')
      }

      // Copy active artifact content with `c`
      act(() => screen.mockInput.pressKey('c'))
      await vi.waitFor(async () => {
        await screen.flush()
        expect(copyFn).toHaveBeenCalledWith(expect.stringContaining('# Goal Summary'))
      })

      // Toggle pin with `p`
      act(() => screen.mockInput.pressKey('p'))
      await vi.waitFor(() => {
        expect(rpc).toHaveBeenCalledWith('artifacts.pin', {
          session_id: 'sess-art-1',
          id: 'art-goal-log',
          pinned: false
        })
      })

      // Filter by typing, first Esc clears filter, second Esc closes overlay
      await act(async () => screen.mockInput.typeText('Diff'))
      await vi.waitFor(async () => {
        await screen.flush()
        expect(rpc).toHaveBeenCalledWith('artifacts.read', { session_id: 'sess-art-1', id: 'art-patch-notes' })
      })
      await act(async () => {
        screen.mockInput.pressEscape()
        await Bun.sleep(30)
      })
      await screen.flush()
      expect(getOverlayState().artifacts).toBe(true)

      await act(async () => {
        screen.mockInput.pressEscape()
        await Bun.sleep(30)
      })
      await vi.waitFor(() => expect(getOverlayState().artifacts).toBe(false))
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('opens directly to a matching artifact when initialQuery is passed', async () => {
    const rpc = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'artifacts.list') return { ok: true, artifacts: [...sampleArtifacts] }
      if (method === 'artifacts.read') {
        return {
          ok: true,
          artifact: {
            ...sampleArtifacts[1],
            content: 'export const matchedDirect = true\n'
          }
        }
      }
      return { ok: true }
    })

    const screen = await testRender(
      <GatewayProvider value={{ rpc } as unknown as GatewayServices}>
        <ArtifactOverlay initialQuery="Round 64" t={DARK_THEME} />
      </GatewayProvider>,
      { width: 140, height: 36 }
    )
    try {
      await vi.waitFor(async () => {
        await screen.flush()
        expect(screen.captureCharFrame()).toContain('matchedDirect')
      })
      expect(rpc).toHaveBeenCalledWith('artifacts.read', { id: 'art-patch-notes' })
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('renders Markdown tables as real formatted tables without raw pipe separator lines', async () => {
    const rpc = vi.fn(async (method: string) => {
      if (method === 'artifacts.list') return { ok: true, artifacts: [sampleArtifacts[0]] }
      if (method === 'artifacts.read') {
        return {
          ok: true,
          artifact: {
            ...sampleArtifacts[0],
            content: [
              '## Audit Table',
              '',
              '| Foreign name | New hint | Confirmed target |',
              '|---|---|---|',
              '| LS | ListDir | fileTools.ts |',
              '| MultiEdit | ApplyPatchTool | applyPatchTool.ts |',
              '',
              '```ts',
              'const ok = true',
              '```'
            ].join('\n')
          }
        }
      }
      return { ok: true }
    })

    const screen = await testRender(
      <GatewayProvider value={{ rpc } as unknown as GatewayServices}>
        <ArtifactOverlay t={DARK_THEME} />
      </GatewayProvider>,
      { width: 160, height: 36 }
    )
    try {
      await vi.waitFor(async () => {
        await screen.flush()
        const frame = screen.captureCharFrame()
        expect(frame).toContain('Foreign name')
        expect(frame).toContain('ApplyPatchTool')
        expect(frame).toContain('const ok = true')
      })
      const frame = screen.captureCharFrame()
      expect(frame).not.toContain('|---|---|---|')
      expect(frame).not.toContain('```ts')
      expect(frame).not.toContain('## Audit Table')
    } finally {
      act(() => screen.renderer.destroy())
    }
  })

  it('shows a clean empty state when no artifacts exist yet', async () => {
    const rpc = vi.fn(async () => ({ ok: true, artifacts: [] }))
    const screen = await testRender(
      <GatewayProvider value={{ rpc } as unknown as GatewayServices}>
        <ArtifactOverlay t={DARK_THEME} />
      </GatewayProvider>,
      { width: 120, height: 32 }
    )
    try {
      await vi.waitFor(async () => {
        await screen.flush()
        expect(screen.captureCharFrame()).toContain('No artifacts in this session yet.')
      })
    } finally {
      act(() => screen.renderer.destroy())
    }
  })
})
