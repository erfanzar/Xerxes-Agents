// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { act, useCallback, useRef, useState } from 'react'
import { describe, expect, it } from 'vitest'
import { resolveDeferredVirtualRange, useVirtualHistory } from '../hooks/useVirtualHistory.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import { expectFrame, settle, withScreen } from './support/overlayRenderHarness.js'

const ITEMS = Array.from({ length: 100 }, (_, i) => ({ key: `row:${i}` }))

describe('virtual history lifecycle', () => {
  it('subscribes when the transcript scrollbox mounts after the welcome screen', async () => {
    let revealTranscript = () => {}, moveToTop = () => {}
    function Harness() {
      const [visible, setVisible] = useState(false)
      const scrollRef = useRef<ScrollBoxHandle | null>(null)
      const virtual = useVirtualHistory(scrollRef, visible ? ITEMS : [], 40, { coldStartCount: 25, estimate: 1, maxMounted: 20, overscan: 2 })
      const attach = useCallback((sb: ScrollBoxRenderable | null) => {
        if (!sb) { virtual.setScrollHandle(null); return }
        const listeners = new Set<() => void>()
        let lastManualScrollAt = Date.now(), top = 70
        const scrollTo = (next: number) => { top = Math.max(0, next); lastManualScrollAt = Date.now(); listeners.forEach(l => l()) }
        const handle: ScrollBoxHandle = {
          getFreshScrollHeight: () => ITEMS.length, getLastManualScrollAt: () => lastManualScrollAt, getPendingDelta: () => 0,
          getScrollHeight: () => ITEMS.length, getScrollTop: () => top, getViewportHeight: () => 10, getViewportTop: () => top,
          isSticky: () => false, scrollBy: d => scrollTo(top + d), scrollTo, scrollToBottom: () => scrollTo(ITEMS.length - 10),
          scrollToElement: () => {}, setClampBounds: () => {}, subscribe: l => { listeners.add(l); return () => listeners.delete(l) },
        }
        moveToTop = () => handle.scrollTo(0); virtual.setScrollHandle(handle)
      }, [virtual.setScrollHandle])
      revealTranscript = () => setVisible(true)
      return <box flexDirection="column">{visible ? <scrollbox ref={attach} style={{ height: 4 }}><text>transcript</text></scrollbox> : <text>welcome</text>}<text>{`range:${virtual.start}-${virtual.end}`}</text></box>
    }
    await withScreen(<Harness />, async ({ screen }) => {
      expectFrame(screen, ['welcome'])
      act(revealTranscript); await settle(screen); expectFrame(screen, ['range:68-83'])
      act(moveToTop); await settle(screen); expectFrame(screen, ['range:0-14'])
    }, { height: 8, width: 40 })
  })

  it('falls back to the current non-empty range when deferred bounds only touch', () => {
    expect(resolveDeferredVirtualRange({ deferredEnd: 40, deferredStart: 40, end: 52, itemCount: 100, start: 28, sticky: false })).toEqual([28, 52])
    expect(resolveDeferredVirtualRange({ deferredEnd: 0, deferredStart: 0, end: 0, itemCount: 0, start: 0, sticky: false })).toEqual([0, 0])
  })
})
