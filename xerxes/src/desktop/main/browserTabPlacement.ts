// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { finiteNumber, isRecord } from '../../core/parse.js'

/** Pure placement/visibility state transitions for BrowserTab's WebContentsView. */

export interface BrowserViewRect { readonly x: number; readonly y: number; readonly width: number; readonly height: number }
export interface BrowserViewSize { readonly width: number; readonly height: number }
export interface BrowserPlacementInput {
  readonly shown: boolean; readonly hostHidden: boolean; readonly hasError: boolean
  readonly bounds: BrowserViewRect | null; readonly wasVisible: boolean; readonly lastPaintedSize: BrowserViewSize | null
}
export type BrowserPlacementPlan =
  | { readonly action: 'hide' }
  | { readonly action: 'show'; readonly bounds: BrowserViewRect; readonly nudgeBounds?: BrowserViewRect; readonly invalidate: boolean }

export function browserViewBounds(value: unknown, zoomFactor: number): BrowserViewRect | null {
  if (!isRecord(value) || !Number.isFinite(zoomFactor) || zoomFactor <= 0) return null
  const x = finiteNumber(value.x), y = finiteNumber(value.y), width = finiteNumber(value.width), height = finiteNumber(value.height)
  if (x === undefined || y === undefined || width === undefined || height === undefined) return null
  // The workspace measures in CSS pixels; the native child view uses device-independent
  // pixels. Scale the edges before rounding so the far edges stay flush at fractional zoom.
  const left = Math.round(x * zoomFactor), top = Math.round(y * zoomFactor)
  const right = Math.round((x + width) * zoomFactor), bottom = Math.round((y + height) * zoomFactor)
  if (![left, top, right, bottom].every(Number.isSafeInteger) || right <= left || bottom <= top) return null
  return { x: left, y: top, width: right - left, height: bottom - top }
}

export function planBrowserViewPlacement(input: BrowserPlacementInput): BrowserPlacementPlan {
  const { shown, hostHidden, hasError, bounds, wasVisible, lastPaintedSize } = input
  if (!shown || hostHidden || hasError || !bounds || bounds.width <= 0 || bounds.height <= 0) return { action: 'hide' }
  const sameSize = lastPaintedSize !== null && lastPaintedSize.width === bounds.width && lastPaintedSize.height === bounds.height
  if (!wasVisible && sameSize && bounds.height > 1) {
    return { action: 'show', bounds, nudgeBounds: { x: bounds.x, y: bounds.y, width: bounds.width, height: bounds.height - 1 }, invalidate: true }
  }
  return { action: 'show', bounds, invalidate: !wasVisible }
}
