// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { SessionTab } from '../app/interfaces.js'
import { SessionTabStrip } from '../opentui/appChrome.js'
import { SessionTabsHotkey } from '../opentui/appLayout.js'
import { DEFAULT_THEME } from '../theme.js'
import { expectFrame, settle, withScreen } from './support/overlayRenderHarness.js'

const tabs: SessionTab[] = [
  { id: 'a', status: 'working', title: 'Fix auth' },
  { id: 'b', status: 'idle', title: 'Docs pass' },
  { id: 'c', status: 'waiting', title: 'Review PR' },
]

const withStrip = (
  { activeId = 'a', onSelect, width = 120, value = tabs }: { activeId?: null | string; onSelect?: (id: string) => void; width?: number; value?: SessionTab[] },
  fn: Parameters<typeof withScreen>[1],
) => withScreen(<SessionTabStrip activeId={activeId} onSelect={onSelect} tabs={value} t={DEFAULT_THEME} width={width} />, fn, { height: 10, width: Math.max(width, 40) })

describe('SessionTabStrip', () => {
  it('renders nothing for a single session', () => withStrip({ value: [tabs[0]!] }, async ({ screen }) => { expectFrame(screen, [], ['Fix auth']) }))
  it('renders a tab per session with its status glyph', () => withStrip({}, async ({ screen }) => { expectFrame(screen, ['● Fix auth', '○ Docs pass', '? Review PR']) }))
  it('underlines the active tab on the band row', () => withStrip({}, async ({ screen }) => { expectFrame(screen, ['─']) }))
  it('shows the + affordance and key hints when the width allows', () => withStrip({ width: 120 }, async ({ screen }) => { expectFrame(screen, ['+', '← switch · ←← agent view']) }))
  it('drops the hints first on a medium strip while keeping every tab', () => withStrip({ width: 70 }, async ({ screen }) => { expectFrame(screen, ['Fix auth'], ['switch']) }))
  it('collapses to a position indicator when the strip cannot fit', () => withStrip({ width: 20 }, async ({ screen }) => { expectFrame(screen, ['‹ 1/3 ›'], ['Fix auth']) }))
  it('shows the active position in the collapsed indicator', () => withStrip({ activeId: 'c', width: 20 }, async ({ screen }) => { expectFrame(screen, ['‹ 3/3 ›']) }))
})

describe('SessionTabStrip mouse', () => {
  it('activates a tab when its cell is clicked', () => {
    const onSelect = vi.fn()
    return withStrip({ onSelect }, async ({ screen }) => {
      await act(async () => screen.mockMouse.click(16, 0)); await settle(screen)
      expect(onSelect).toHaveBeenCalledWith('b')
    })
  })
  it("activates the active tab too (a no-op switch is the session's call)", () => {
    const onSelect = vi.fn()
    return withStrip({ onSelect }, async ({ screen }) => {
      await act(async () => screen.mockMouse.click(4, 0)); await settle(screen)
      expect(onSelect).toHaveBeenCalledWith('a')
    })
  })
})

describe('SessionTabsHotkey', () => {
  const withHotkey = async (
    { activeId = 'a', busy = false, composerEmpty = true, disabled = false, value = tabs }: { activeId?: null | string; busy?: boolean; composerEmpty?: boolean; disabled?: boolean; value?: SessionTab[] },
    fn: (ctx: { actions: { activateLiveSession: ReturnType<typeof vi.fn>; newLiveSession: ReturnType<typeof vi.fn> }; openAgentView: ReturnType<typeof vi.fn>; press: (dir: 'left' | 'right') => void }) => void,
  ) => {
    const actions = { activateLiveSession: vi.fn(), newLiveSession: vi.fn() }, openAgentView = vi.fn()
    await withScreen(
      <SessionTabsHotkey actions={actions} activeId={activeId} busy={busy} composerEmpty={composerEmpty} disabled={disabled} onOpenAgentView={openAgentView} tabs={value} />,
      async ({ screen }) => { fn({ actions, openAgentView, press: dir => act(() => screen.mockInput.pressArrow(dir)) }) },
      { height: 10, width: 80 },
    )
  }

  it('leaves right to the agent view instead of switching or creating sessions', () => withHotkey({ activeId: 'a' }, ({ actions, openAgentView, press }) => {
    press('right')
    expect(openAgentView).not.toHaveBeenCalled(); expect(actions.activateLiveSession).not.toHaveBeenCalled(); expect(actions.newLiveSession).not.toHaveBeenCalled()
  }))
  it('switches one tab left when a tab exists to the left', () => withHotkey({ activeId: 'b' }, ({ actions, openAgentView, press }) => {
    press('left')
    expect(actions.activateLiveSession).toHaveBeenCalledWith('a'); expect(openAgentView).not.toHaveBeenCalled(); expect(actions.newLiveSession).not.toHaveBeenCalled()
  }))
  it('opens the agent view on left from the leftmost tab without switching or creating sessions', () => withHotkey({ activeId: 'a' }, ({ actions, openAgentView, press }) => {
    press('left')
    expect(openAgentView).toHaveBeenCalledOnce(); expect(actions.activateLiveSession).not.toHaveBeenCalled(); expect(actions.newLiveSession).not.toHaveBeenCalled()
  }))
  it('keeps a busy current session running when left opens the agent view', () => withHotkey({ busy: true, value: [tabs[0]!] }, ({ actions, openAgentView, press }) => {
    press('left')
    expect(openAgentView).toHaveBeenCalledOnce(); expect(actions.newLiveSession).not.toHaveBeenCalled(); expect(actions.activateLiveSession).not.toHaveBeenCalled()
  }))
  it('does not steal arrows while the composer holds text', () => withHotkey({ activeId: 'b', composerEmpty: false }, ({ actions, openAgentView, press }) => {
    press('left'); press('right')
    expect(actions.activateLiveSession).not.toHaveBeenCalled(); expect(openAgentView).not.toHaveBeenCalled()
  }))
  it('does not steal arrows while an overlay is open', () => withHotkey({ disabled: true }, ({ actions, press }) => {
    press('right'); expect(actions.activateLiveSession).not.toHaveBeenCalled()
  }))
  it('opens the agent view on left when only one idle tab exists', () => withHotkey({ value: [tabs[0]!] }, ({ actions, openAgentView, press }) => {
    press('left')
    expect(openAgentView).toHaveBeenCalledOnce(); expect(actions.newLiveSession).not.toHaveBeenCalled(); expect(actions.activateLiveSession).not.toHaveBeenCalled()
  }))
  it('does nothing on right with fewer than two tabs', () => withHotkey({ value: [tabs[0]!] }, ({ actions, press }) => {
    press('right')
    expect(actions.activateLiveSession).not.toHaveBeenCalled(); expect(actions.newLiveSession).not.toHaveBeenCalled()
  }))
})
