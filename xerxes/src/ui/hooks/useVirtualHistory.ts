// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { type RefObject, useCallback, useDeferredValue, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react'

import type { ScrollBoxHandle } from '../lib/terminalTypes.js'

const ESTIMATE = 4
const OVERSCAN = 20
const MAX_MOUNTED = 120
const COLD_START = 30
const QUANTUM = OVERSCAN >> 1
const FREEZE_RENDERS = 2
const SLIDE_STEP = 12
const NOOP = () => {}

interface MeasuredNode { yogaNode?: { getComputedHeight?: () => number } | null }
interface VirtualHistoryOptions {
  coldStartCount?: number; estimate?: number; estimateHeight?: (index: number, key: string) => number
  initialHeights?: ReadonlyMap<string, number>; liveTailActive?: boolean; maxMounted?: number
  onHeightsChange?: (heights: ReadonlyMap<string, number>) => void; overscan?: number
}
interface VirtualHistoryResult {
  bottomSpacer: number; end: number; measureRef: (key: string) => (el: unknown) => void; offsets: Float64Array
  setScrollHandle: (handle: ScrollBoxHandle | null) => void; start: number; topSpacer: number; totalHeight: number
}
interface VirtualState {
  arr: Float64Array; freezeRenders: number; heights: Map<string, number>; initialHeights: ReadonlyMap<string, number> | undefined
  items: readonly { key: string }[] | null; lastScrollTop: number; metrics: { sticky: boolean; top: number; vp: number }
  n: number; nodes: Map<string, unknown>; offsetVersion: number; onHeightsChange: ((h: ReadonlyMap<string, number>) => void) | undefined
  out: VirtualHistoryResult | null; prevColumns: number; prevRange: null | readonly [number, number]
  refs: Map<string, (el: unknown) => void>; skipMeasurement: boolean; version: number
}

const nodeHeight = (nodes: Map<string, unknown>, key: string): number =>
  Math.ceil((nodes.get(key) as MeasuredNode | undefined)?.yogaNode?.getComputedHeight?.() ?? 0)

export const virtualHistorySnapshotKey = (s?: ScrollBoxHandle | null): string => {
  if (!s) return 'none'
  const bin = Math.floor((s.getScrollTop() + s.getPendingDelta()) / QUANTUM)
  return `${s.isSticky() ? ~bin : bin}:${Math.max(0, s.getViewportHeight())}`
}

const upperBound = (arr: ArrayLike<number>, target: number, length = arr.length): number => {
  let lo = 0, hi = length
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (arr[mid]! <= target) lo = mid + 1
    else hi = mid
  }
  return lo
}

export const shouldSetVirtualClamp = ({
  itemCount, liveTailActive = false, sticky, viewportHeight
}: { itemCount: number; liveTailActive?: boolean; sticky: boolean; viewportHeight: number }): boolean =>
  itemCount > 0 && viewportHeight > 0 && !sticky && !liveTailActive

export const resolveDeferredVirtualRange = ({
  deferredEnd, deferredStart, end, itemCount, start, sticky
}: { deferredEnd: number; deferredStart: number; end: number; itemCount: number; start: number; sticky: boolean }): readonly [number, number] => {
  const s = start < deferredStart ? deferredStart : start
  const e = end > deferredEnd ? deferredEnd : end
  return s > e || (itemCount > 0 && s === e) || sticky ? [start, end] : [s, e]
}

export const ensureVirtualItemHeight = (
  heights: Map<string, number>, key: string, index: number, estimate: number, estimateHeight?: (index: number, key: string) => number
): number => {
  const cached = heights.get(key)
  if (cached !== undefined) return Math.max(1, Math.floor(cached))
  const seeded = Math.max(1, Math.floor(estimateHeight?.(index, key) ?? estimate))
  heights.set(key, seeded)
  return seeded
}

export function useVirtualHistory(
  scrollRef: RefObject<ScrollBoxHandle | null>,
  items: readonly { key: string }[],
  columns: number,
  {
    estimate = ESTIMATE, estimateHeight, initialHeights, liveTailActive = false,
    onHeightsChange, overscan = OVERSCAN, maxMounted = MAX_MOUNTED, coldStartCount = COLD_START
  }: VirtualHistoryOptions = {}
): VirtualHistoryResult {
  const stateRef = useRef<VirtualState | null>(null)
  const st = (stateRef.current ??= {
    arr: new Float64Array(0), freezeRenders: 0, heights: new Map(initialHeights), initialHeights,
    items: null, lastScrollTop: 0, metrics: { sticky: true, top: 0, vp: 0 }, n: -1,
    nodes: new Map(), offsetVersion: 0, onHeightsChange, out: null, prevColumns: columns,
    prevRange: null, refs: new Map(), skipMeasurement: false, version: -1
  })
  const [scrollHandleVersion, bumpScrollHandleVersion] = useState(0)
  const [measuredHeightVersion, bumpMeasuredHeightVersion] = useState(0)

  st.onHeightsChange = onHeightsChange

  if (st.initialHeights !== initialHeights) {
    st.initialHeights = initialHeights
    st.heights = new Map(initialHeights)
    st.offsetVersion++
  }

  // Scale cached heights on width change; freeze mount range for 2 renders until Yoga re-measures.
  if (st.prevColumns !== columns && st.prevColumns > 0 && columns > 0) {
    const ratio = st.prevColumns / columns
    st.prevColumns = columns
    for (const [k, h] of st.heights) st.heights.set(k, Math.max(1, Math.round(h * ratio)))
    st.offsetVersion++
    st.skipMeasurement = true
    st.freezeRenders = FREEZE_RENDERS
  }

  const setScrollHandle = useCallback((handle: ScrollBoxHandle | null) => {
    if (scrollRef.current === handle) return
    scrollRef.current = handle
    bumpScrollHandleVersion(v => v + 1)
  }, [scrollRef])

  const subscribe = useCallback(
    (cb: () => void) => scrollRef.current?.subscribe(cb) ?? NOOP,
    // scrollHandleVersion forces resubscribe when the conditional native scrollbox mounts/replaces.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [scrollHandleVersion, scrollRef]
  )
  useSyncExternalStore(subscribe, () => virtualHistorySnapshotKey(scrollRef.current), () => 'none')

  useEffect(() => {
    if (!st.heights.size && !st.nodes.size && !st.refs.size) return
    const keep = new Set<string>()
    for (let i = 0; i < items.length; i++) keep.add(items[i]!.key)
    let dirty = false
    for (const k of st.heights.keys()) {
      if (!keep.has(k)) { st.heights.delete(k); st.nodes.delete(k); st.refs.delete(k); dirty = true }
    }
    for (const k of st.refs.keys()) if (!keep.has(k)) { st.refs.delete(k); st.nodes.delete(k) }
    if (dirty) st.offsetVersion++
  }, [items, st])

  // Reuse Float64Array prefix sums; O(1) hit on unchanged items/version, zero-write hit on identical keys.
  const n = items.length
  if (st.version !== st.offsetVersion || st.n !== n || st.items !== items) {
    const sameKeys = st.version === st.offsetVersion && st.n === n && st.items !== null && items.every((it, i) => it.key === st.items![i]!.key)
    if (!sameKeys) {
      const arr = st.arr.length >= n + 1 ? st.arr : new Float64Array(Math.max(n + 1, st.arr.length * 2))
      arr[0] = 0
      for (let i = 0; i < n; i++) arr[i + 1] = arr[i]! + ensureVirtualItemHeight(st.heights, items[i]!.key, i, estimate, estimateHeight)
      st.arr = arr
    }
    st.items = items; st.n = n; st.version = st.offsetVersion
  }

  const offsets = st.arr
  const total = offsets[n] ?? 0
  const sb = scrollRef.current
  const top = Math.max(0, sb?.getScrollTop() ?? 0)
  const pendingDelta = sb?.getPendingDelta() ?? 0
  const target = Math.max(0, top + pendingDelta)
  const vp = Math.max(0, sb?.getViewportHeight() ?? 0)
  const sticky = sb?.isSticky() ?? true
  const recentManual = Date.now() - (sb?.getLastManualScrollAt() ?? 0) < 1200

  let frozenRange: null | readonly [number, number] = null
  if (st.freezeRenders > 0 && st.prevRange && st.prevRange[0] < n) {
    const fStart = st.prevRange[0], fEnd = Math.min(st.prevRange[1], n)
    if (vp <= 0) frozenRange = [fStart, fEnd]
    else {
      const visTop = sticky && !recentManual ? Math.max(0, total - vp) : target
      if ((offsets[fStart] ?? 0) <= visTop && (offsets[fEnd] ?? total) >= visTop + vp) frozenRange = [fStart, fEnd]
    }
  }

  let start = 0, end = n
  if (frozenRange) {
    ;[start, end] = frozenRange
  } else if (n > 0) {
    if (vp <= 0) {
      start = Math.max(0, n - coldStartCount)
    } else if (sticky && !recentManual) {
      const budget = vp + overscan
      start = n
      while (start > 0 && total - offsets[start - 1]! < budget) start--
    } else {
      const maxSpan = vp * 3, rawLo = Math.min(top, target), rawHi = Math.max(top, target), span = rawHi - rawLo
      const clampedLo = span > maxSpan ? (pendingDelta < 0 ? rawHi - maxSpan : rawLo) : rawLo
      const lo = Math.max(0, clampedLo - overscan), hi = clampedLo + Math.min(span, maxSpan) + vp + overscan
      start = Math.max(0, Math.min(n - 1, upperBound(offsets, lo, n + 1) - 1))
      end = Math.max(start + 1, Math.min(n, upperBound(offsets, hi, n + 1)))
    }
  }

  if (end - start > maxMounted) {
    if (sticky) start = Math.max(0, end - maxMounted)
    else end = Math.min(n, start + maxMounted)
  }

  if (n > 0 && vp > 0 && !frozenRange) {
    const needed = vp + 2 * overscan
    if (sticky) {
      const minStart = Math.max(0, end - maxMounted)
      while (start > minStart && offsets[end]! - offsets[start]! < needed) start--
    } else {
      const maxEnd = Math.min(n, start + maxMounted)
      while (end < maxEnd && offsets[end]! - offsets[start]! < needed) end++
    }
  }

  if (!frozenRange && st.prevRange && vp > 0 && Math.abs(top - st.lastScrollTop) + Math.abs(pendingDelta) > vp * 2) {
    start = Math.max(start, st.prevRange[0] - SLIDE_STEP)
    end = Math.min(end, st.prevRange[1] + SLIDE_STEP)
    if (start > end) end = Math.min(start + SLIDE_STEP, n)
  }

  st.lastScrollTop = top
  if (st.freezeRenders > 0) st.freezeRenders--
  else if (!st.prevRange || st.prevRange[0] !== start || st.prevRange[1] !== end) st.prevRange = [start, end]

  const dStart = useDeferredValue(start), dEnd = useDeferredValue(end)
  let [effStart, effEnd] = resolveDeferredVirtualRange({ deferredEnd: dEnd, deferredStart: dStart, end, itemCount: n, start, sticky })
  if (pendingDelta > 0) effEnd = end
  if (effEnd - effStart > maxMounted && vp > 0) {
    if (top < (offsets[effStart]! + offsets[effEnd]!) / 2) effEnd = effStart + maxMounted
    else effStart = effEnd - maxMounted
  }

  const measureRef = useCallback((key: string) => {
    let fn = st.refs.get(key)
    if (!fn) {
      fn = (el: unknown) => {
        if (el) { st.nodes.set(key, el); return }
        const h = nodeHeight(st.nodes, key)
        if (h > 0 && st.heights.get(key) !== h) {
          st.heights.set(key, h); st.offsetVersion++; st.onHeightsChange?.(st.heights)
        }
        st.nodes.delete(key)
      }
      st.refs.set(key, fn)
    }
    return fn
  }, [st])

  useLayoutEffect(() => {
    const s = scrollRef.current
    let dirty = false, heightDirty = false

    if (s && shouldSetVirtualClamp({ itemCount: n, liveTailActive, sticky, viewportHeight: vp })) {
      const effTop = offsets[effStart] ?? 0
      s.setClampBounds(effStart === 0 ? 0 : effTop, effEnd === n ? Infinity : Math.max(effTop, (offsets[effEnd] ?? total) - vp))
    } else s?.setClampBounds(undefined, undefined)

    if (st.skipMeasurement) {
      st.skipMeasurement = false
      bumpMeasuredHeightVersion(v => v + 1)
    } else {
      for (let i = effStart; i < effEnd; i++) {
        const k = items[i]?.key
        if (!k) continue
        const h = nodeHeight(st.nodes, k)
        if (h > 0 && st.heights.get(k) !== h) { st.heights.set(k, h); dirty = true; heightDirty = true }
      }
    }

    if (s) {
      const nSticky = s.isSticky(), nTop = Math.max(0, s.getScrollTop() + s.getPendingDelta()), nVp = Math.max(0, s.getViewportHeight())
      if (nSticky !== st.metrics.sticky || nTop !== st.metrics.top || nVp !== st.metrics.vp) {
        st.metrics.sticky = nSticky; st.metrics.top = nTop; st.metrics.vp = nVp; dirty = true
      }
    }

    if (dirty) { st.offsetVersion++; st.onHeightsChange?.(st.heights) }
    if (heightDirty) bumpMeasuredHeightVersion(v => v + 1)
  }, [effEnd, effStart, items, liveTailActive, measuredHeightVersion, n, offsets, scrollRef, st, sticky, total, vp])

  const topSpacer = offsets[effStart] ?? 0
  const bottomSpacer = Math.max(0, total - (offsets[effEnd] ?? total))
  const o = st.out
  if (o && o.start === effStart && o.end === effEnd && o.topSpacer === topSpacer && o.bottomSpacer === bottomSpacer && o.totalHeight === total && o.offsets === offsets && o.measureRef === measureRef && o.setScrollHandle === setScrollHandle) {
    return o
  }
  return (st.out = { bottomSpacer, end: effEnd, measureRef, offsets, setScrollHandle, start: effStart, topSpacer, totalHeight: total })
}
