// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { getActiveSideQuestionSlice, resetSideQuestionStore, setSideQuestionModel } from '../app/sideQuestionStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { WorkspaceFooter } from '../opentui/appChrome.js'
import { AppLayout, PromptZone } from '../opentui/appLayout.js'
import { SessionPicker } from '../opentui/sessionPicker.js'
import { SideQuestionOverlay } from '../opentui/sideQuestionOverlay.js'
import { DARK_THEME, LIGHT_THEME } from '../theme.js'
import { expectFrame, frameText, makeLayoutFixtures, pressEscape, pressKey, pressKeys, typeText, waitForFrame, withGateway, withScreen } from './support/overlayRenderHarness.js'

afterEach(() => { resetOverlayState(); resetUiState(); resetSideQuestionStore() })

describe('OpenTUI terminal UI/UX rendering & interaction fixes', () => {
  it('consumes confirm prompt keys and closes confirm cleanly', async () => {
    const confirmed = vi.fn()
    patchOverlayState({ confirm: { title: 'Delete branch?', onConfirm: confirmed } })
    await withScreen(<PromptZone actions={{} as never} />, async ({ screen }) => {
      expectFrame(screen, ['Delete branch?'])
      await pressKey(screen, 'y')
      expect(confirmed).toHaveBeenCalledTimes(1)
      expect(getOverlayState().confirm).toBeNull()
    }, { width: 80, height: 18 })
  })

  it('renders WorkspaceFooter in 1 row with smart path shortening and legible model at 80 cols', async () => {
    const pulse = { branch: 'feature/sidebar-polish', dirty: 3, ahead: 0, behind: 0, additions: 10, deletions: 2, changedFiles: 3 } as never
    await withScreen(
      <WorkspaceFooter cwdLabel="~/Documents/Projects/Xerxes-Agents" providerModel="anthropic/claude-opus-4-6" pulse={pulse} rightLabel="F6 · F7 · F8 · F9 · F10" t={DARK_THEME} />,
      async ({ screen }) => {
        const lines = frameText(screen).split('\n')
        expectFrame(lines[0] ?? '', ['XERXES', 'Xerxes-Agents', 'claude-opus-4-6'])
        expect(lines[1]?.trim()).toBe('')
      },
      { width: 80, height: 4 },
    )
  })

  it('collapses top chrome cleanly on 80x24 terminals', async () => {
    patchUiState({ busy: false, sid: 'sess-1234', sessionTitle: 'Compact terminal check', info: { cwd: '/repo', model: 'claude-sonnet-4.6', mode: 'code', permission_mode: 'default' } as never })
    const { props } = makeLayoutFixtures(80)
    const layoutProps = {
      ...props,
      composer: { ...props.composer, empty: false, input: 'hello' },
      status: { ...props.status, cwdLabel: '~/Documents/Projects/Xerxes-Agents', statusColor: DARK_THEME.color.muted },
    }
    await withScreen(<AppLayout {...layoutProps} />, async ({ screen }) => {
      const frame = frameText(screen)
      expectFrame(frame.split('\n')[0] ?? '', ['✦ Xerxes'], ['claude-sonnet-4.6'])
      expectFrame(frame, ['claude-sonnet-4.6', 'code'], ['session 1234'])
    }, { width: 80, height: 24 })
  })

  it('renders borderless SessionPicker drawer with light-theme Conversations chrome', async () => {
    await withGateway(
      <SessionPicker actions={{ activateLiveSession: vi.fn(), resumeById: vi.fn() }} currentSessionId="live-1" t={LIGHT_THEME} />,
      async ({ screen }) => {
        await waitForFrame(screen, 'Border check')
        expectFrame(screen, ['Conversations', 'Border check', 'Keyboard:'], ['╭', '╰'])
      },
      { width: 140, height: 32, request: async m => m === 'session.active_list' ? { sessions: [{ id: 'live-1', title: 'Border check', status: 'working', current: true, message_count: 2 }] } : { sessions: [] } },
    )
  })

  it('renders Markdown answers and supports searchable inline model picker in SideQuestionOverlay', async () => {
    patchUiState({ sid: 'sq-md', info: { model: 'claude-opus-4-6' } as never })
    const rpc = async (method: string) => {
      if (method === 'model.options') {
        return { model: 'claude-opus-4-6', providers: [{ slug: 'anthropic', name: 'Anthropic', models: ['claude-opus-4-6', 'claude-haiku-4-5'] }, { slug: 'google', name: 'Google', models: ['gemini-2.5-flash'] }] }
      }
      if (method === 'session.side_question') {
        return { ok: true, request_id: 'r-md', session_id: 'sq-md', question: 'Show markdown', answer: 'Use **bold** and `parseColor()`:\n\n```ts\nconst ok = true\n```', model: 'claude-opus-4-6' }
      }
      return { ok: true }
    }
    await withGateway(<SideQuestionOverlay sessionId="sq-md" t={DARK_THEME} />, async ({ screen }) => {
      await pressKeys(screen, [{ type: 'Show markdown' }, 'RETURN'])
      const frame = await waitForFrame(screen, f => f.includes('bold') && f.includes('const ok = true') && !f.includes('**bold**') && !f.includes('```ts'), 4000)
      expectFrame(frame, ['bold', 'parseColor()', 'const ok = true'], ['**bold**', '```ts'])

      await pressKey(screen, 'm')
      await waitForFrame(screen, 'gemini-2.5-flash')
      expectFrame(screen, ['Type to filter models…', 'gemini-2.5-flash'])

      await typeText(screen, 'flash')
      expectFrame(screen, ['gemini-2.5-flash'], ['claude-haiku-4-5'])

      await pressKey(screen, 'RETURN')
      expect(getActiveSideQuestionSlice().selectedModel).toBe('gemini-2.5-flash')
      expectFrame(screen, ['gemini-2.5-flash'])

      setSideQuestionModel('gemini-2.5-flash', 'sq-md')
      await pressKey(screen, 'm')
      expectFrame(screen, ['Type to filter models…'])
      await pressEscape(screen)
      expectFrame(screen, ['Side Question'], ['Type to filter models…'])
    }, { width: 100, height: 28, rpc })
  })

  it('keeps SideQuestionOverlay compact without empty vertical void on tall terminals', async () => {
    patchUiState({ sid: 'sq-compact', info: { model: 'claude-code/opus' } as never })
    const rpc = async (m: string) => m === 'session.side_question'
      ? { ok: false, request_id: 'r-err', session_id: 'sq-compact', question: 'what are the changes?', error: 'Client custom: Responses API stream request failed (404): 404 page not found' }
      : { ok: true }
    await withGateway(<SideQuestionOverlay sessionId="sq-compact" t={DARK_THEME} />, async ({ screen }) => {
      await pressKeys(screen, [{ type: 'what are the changes?' }, 'RETURN'])
      const frame = await waitForFrame(screen, 'Responses API', 4000)
      const lines = frame.split('\n')
      const headerRow = lines.findIndex(line => line.includes('Side Question'))
      const footerRow = lines.findIndex(line => line.includes('Keyboard:'))
      expect(headerRow).toBeGreaterThanOrEqual(0)
      expect(footerRow).toBeGreaterThan(headerRow)
      expect(footerRow - headerRow).toBeLessThanOrEqual(12)
      expectFrame(frame, ['Keyboard:'], ['Client custom:'])
    }, { width: 180, height: 45, rpc })
  })
})
