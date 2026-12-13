// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from 'react'

const MAX_INVISIBLE_PAGES = 10
const VISIBLE_GROWTH_PX = 24
export const REPIN_BOTTOM_THRESHOLD_PX = 24
export const JUMP_LATEST_SHOW_THRESHOLD_PX = 96
const BOTTOM_EDGE_TOLERANCE_PX = 2
const UPWARD_SCROLL_MIN_PX = 1

export interface JumpToLatestVisibilityInput {
  readonly following: boolean
  readonly scrollTop: number
  readonly clientHeight: number
  readonly scrollHeight: number
}

export function shouldShowJumpToLatest(input: JumpToLatestVisibilityInput): boolean {
  if (input.following || input.clientHeight <= 0) return false
  const maxScrollTop = Math.max(0, input.scrollHeight - input.clientHeight)
  if (maxScrollTop <= JUMP_LATEST_SHOW_THRESHOLD_PX) return false
  return maxScrollTop - Math.min(Math.max(0, input.scrollTop), maxScrollTop) > JUMP_LATEST_SHOW_THRESHOLD_PX
}

export interface TranscriptScrollDecisionInput {
  readonly wasFollowing: boolean
  readonly prevScrollTop: number
  readonly scrollTop: number
  readonly clientHeight: number
  readonly scrollHeight: number
  readonly lastFollowTop: number | null
}

export function nextTranscriptFollowState(input: TranscriptScrollDecisionInput): {
  readonly following: boolean
  readonly nextLastFollowTop: number | null
} {
  const { wasFollowing, prevScrollTop, scrollTop, clientHeight, scrollHeight, lastFollowTop } = input
  if (clientHeight <= 0) return { following: wasFollowing, nextLastFollowTop: lastFollowTop }
  const maxScrollTop = Math.max(0, scrollHeight - clientHeight)
  if (maxScrollTop <= BOTTOM_EDGE_TOLERANCE_PX) return { following: true, nextLastFollowTop: 0 }
  const clampedTop = Math.min(Math.max(0, scrollTop), maxScrollTop)
  const clampedPrev = Math.min(Math.max(0, prevScrollTop), maxScrollTop)
  const distanceFromBottom = maxScrollTop - clampedTop
  if (clampedPrev - clampedTop >= UPWARD_SCROLL_MIN_PX) return { following: false, nextLastFollowTop: null }
  if (distanceFromBottom <= BOTTOM_EDGE_TOLERANCE_PX) return { following: true, nextLastFollowTop: clampedTop }
  if (wasFollowing) {
    if (lastFollowTop !== null && clampedTop >= Math.min(lastFollowTop, maxScrollTop) - 1) return { following: true, nextLastFollowTop: clampedTop }
    const stillAtTail = distanceFromBottom <= REPIN_BOTTOM_THRESHOLD_PX
    return { following: stillAtTail, nextLastFollowTop: stillAtTail ? clampedTop : null }
  }
  if (clampedTop > clampedPrev && distanceFromBottom <= REPIN_BOTTOM_THRESHOLD_PX) return { following: true, nextLastFollowTop: clampedTop }
  return { following: false, nextLastFollowTop: null }
}

function clampScrollPosition(el: HTMLElement): number {
  const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
  return Math.min(Math.max(0, el.scrollTop), maxTop)
}

export interface HistoryScrollAnchor {
  readonly anchorId: string | undefined
  readonly anchorOffset: number
  readonly offset: number
  readonly scrollHeight: number
  readonly scrollTop: number
}

export interface HistoryAnchorContainer {
  readonly scrollTop: number
  readonly scrollHeight: number
  getBoundingClientRect(): { readonly top: number; readonly bottom: number }
  querySelectorAll<E extends Element = HTMLElement>(selector: string): ArrayLike<E>
}

export function captureHistoryScrollAnchor(element: HistoryAnchorContainer): HistoryScrollAnchor {
  const top = element.getBoundingClientRect().top
  const anchor = Array.from(element.querySelectorAll<HTMLElement>('[data-history-anchor]')).find(n => n.getBoundingClientRect().bottom > top)
  const anchorOffset = anchor ? anchor.getBoundingClientRect().top - top : 0
  return { anchorId: anchor?.dataset.historyAnchor, anchorOffset, offset: anchorOffset, scrollHeight: element.scrollHeight, scrollTop: element.scrollTop }
}

export function restoreHistoryScrollAnchor(element: HistoryAnchorContainer, anchor: HistoryScrollAnchor): number {
  const retained = anchor.anchorId
    ? Array.from(element.querySelectorAll<HTMLElement>('[data-history-anchor]')).find(n => n.dataset.historyAnchor === anchor.anchorId)
    : undefined
  if (retained) {
    return Math.max(0, element.scrollTop + retained.getBoundingClientRect().top - element.getBoundingClientRect().top - anchor.anchorOffset)
  }
  return Math.max(0, anchor.scrollTop + element.scrollHeight - anchor.scrollHeight)
}

export function useTranscriptScroll(
  sessionId: string | null,
  options: { more?: boolean; loading?: boolean; automatic?: boolean; load: () => Promise<void> },
): {
  ref: RefObject<HTMLDivElement | null>
  loadOlder: () => Promise<void>
  following: boolean
  showJumpLatest: boolean
  scrollToLatest: () => void
  unpin: () => void
} {
  const ref = useRef<HTMLDivElement>(null)
  const [pinned, setPinned] = useState(true)
  const [showJumpLatest, setShowJumpLatest] = useState(false)
  const session = useRef(sessionId)
  const following = useRef(true)
  const lastFollowTop = useRef<number | null>(null)
  const lastScrollTop = useRef(0)
  const currentOptions = useRef(options)
  currentOptions.current = options
  const pending = useRef(false)
  const pendingPromise = useRef<Promise<void> | null>(null)
  const filledFor = useRef<string | null>(null)

  const syncJumpVisibility = useCallback((el: HTMLElement | null, isFollowing: boolean): void => {
    const next = el ? shouldShowJumpToLatest({ following: isFollowing, scrollTop: el.scrollTop, clientHeight: el.clientHeight, scrollHeight: el.scrollHeight }) : false
    setShowJumpLatest(cur => (cur === next ? cur : next))
  }, [])

  const syncPinned = useCallback((next: boolean): void => {
    following.current = next
    setPinned(cur => (cur === next ? cur : next))
    syncJumpVisibility(ref.current, next)
  }, [syncJumpVisibility])

  const unpin = useCallback((): void => { lastFollowTop.current = null; syncPinned(false) }, [syncPinned])

  const pinBottom = (el: HTMLElement): void => {
    const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
    el.scrollTop = maxTop
    lastFollowTop.current = maxTop
    lastScrollTop.current = clampScrollPosition(el)
  }

  const scrollToLatest = useCallback((): void => {
    const el = ref.current
    if (!el) return
    syncPinned(true)
    pinBottom(el)
  }, [syncPinned])

  const loadOlder = useCallback(async (preservePinned = false): Promise<void> => {
    if (pendingPromise.current) return pendingPromise.current
    const el = ref.current
    if (!el || pending.current || currentOptions.current.loading || !currentOptions.current.more) return
    const run = (async (): Promise<void> => {
      pending.current = true
      const wasPinned = following.current
      if (!preservePinned) { syncPinned(false); lastFollowTop.current = null }
      const identity = session.current, anchor = captureHistoryScrollAnchor(el)
      try {
        for (let page = 0; page < MAX_INVISIBLE_PAGES; page++) {
          await currentOptions.current.load()
          await new Promise<void>(r => setTimeout(r, 32))
          await new Promise<void>(r => requestAnimationFrame(() => r()))
          if (identity !== session.current) return
          if (el.scrollHeight - anchor.scrollHeight >= VISIBLE_GROWTH_PX || !currentOptions.current.more || currentOptions.current.automatic === false) break
        }
        if (preservePinned && wasPinned && following.current) pinBottom(el)
        else { el.scrollTop = restoreHistoryScrollAnchor(el, anchor); lastScrollTop.current = clampScrollPosition(el) }
      } finally {
        pending.current = false
        pendingPromise.current = null
      }
    })()
    pendingPromise.current = run
    return run
  }, [syncPinned])

  const topUp = useCallback((maxTop: number) => {
    const { more, loading, automatic } = currentOptions.current
    if (filledFor.current === sessionId || maxTop > 1 || !more || loading || automatic === false) return
    filledFor.current = sessionId
    void loadOlder(true)
  }, [sessionId, loadOlder])

  const followElement = useCallback((el: HTMLElement): void => {
    if (el.clientHeight <= 0) return
    const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
    topUp(maxTop)
    if (following.current) {
      if (el.scrollTop < maxTop - 1) el.scrollTop = maxTop
      lastFollowTop.current = maxTop
      lastScrollTop.current = clampScrollPosition(el)
    } else if (!pending.current && maxTop <= BOTTOM_EDGE_TOLERANCE_PX) {
      syncPinned(true); lastFollowTop.current = 0; lastScrollTop.current = 0
    } else syncJumpVisibility(el, false)
  }, [topUp, syncPinned, syncJumpVisibility])

  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    if (session.current !== sessionId) { session.current = sessionId; syncPinned(true); lastFollowTop.current = null }
    const follow = (): void => followElement(el)
    const onWheel = (e: WheelEvent): void => {
      if (el.clientHeight <= 0 || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return
      const maxTop = Math.max(0, el.scrollHeight - el.clientHeight)
      if (e.deltaY < 0 && maxTop > BOTTOM_EDGE_TOLERANCE_PX) {
        if (el.scrollTop > maxTop + BOTTOM_EDGE_TOLERANCE_PX) return
        lastFollowTop.current = null; syncPinned(false)
      } else if (e.deltaY > 0 && !following.current) {
        const clampedTop = clampScrollPosition(el)
        if (maxTop - clampedTop <= REPIN_BOTTOM_THRESHOLD_PX) { lastFollowTop.current = clampedTop; lastScrollTop.current = clampedTop; syncPinned(true) }
      }
    }
    const onScroll = (): void => {
      if (el.clientHeight <= 0) return
      const prevTop = lastScrollTop.current
      const decision = nextTranscriptFollowState({
        wasFollowing: following.current, prevScrollTop: prevTop, scrollTop: el.scrollTop,
        clientHeight: el.clientHeight, scrollHeight: el.scrollHeight, lastFollowTop: lastFollowTop.current,
      })
      const clampedTop = clampScrollPosition(el)
      lastScrollTop.current = clampedTop; lastFollowTop.current = decision.nextLastFollowTop; syncPinned(decision.following)
      if (!decision.following && clampedTop < prevTop && clampedTop < 160 && currentOptions.current.automatic !== false) void loadOlder()
    }
    follow()
    el.addEventListener('wheel', onWheel, { passive: true })
    el.addEventListener('scroll', onScroll, { passive: true })

    const observed = new Set<Element>()
    const resizeObserver = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(follow) : null
    const observeChild = (c: Element): void => {
      if (!resizeObserver || observed.has(c) || c.classList.contains('jump-latest') || c.classList.contains('jump-latest-dock') || c.hasAttribute('data-scroll-ignore')) return
      observed.add(c); resizeObserver.observe(c)
    }
    if (resizeObserver) { resizeObserver.observe(el); for (const c of el.children) observeChild(c) }
    const mutationObserver = typeof MutationObserver !== 'undefined' && resizeObserver
      ? new MutationObserver(() => {
          for (const c of observed) if (c.parentElement !== el) { resizeObserver.unobserve(c); observed.delete(c) }
          for (const c of el.children) observeChild(c)
        })
      : null
    mutationObserver?.observe(el, { childList: true })
    return () => { el.removeEventListener('wheel', onWheel); el.removeEventListener('scroll', onScroll); mutationObserver?.disconnect(); resizeObserver?.disconnect() }
  }, [sessionId, loadOlder, syncPinned, followElement])

  useLayoutEffect(() => { if (typeof ResizeObserver === 'undefined' && ref.current) followElement(ref.current) })
  useLayoutEffect(() => {
    if (!options.more || options.loading || options.automatic === false || filledFor.current === sessionId) return
    const el = ref.current
    if (el && el.clientHeight > 0) topUp(Math.max(0, el.scrollHeight - el.clientHeight))
  }, [sessionId, topUp, options.more, options.loading, options.automatic])

  return { ref, loadOlder, following: pinned, showJumpLatest, scrollToLatest, unpin }
}
