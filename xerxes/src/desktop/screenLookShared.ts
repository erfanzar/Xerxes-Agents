// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type LookScope = 'window' | 'display' | 'region'
export interface LookModel {
  readonly scope: LookScope
  readonly destination: string
  readonly sources: readonly { readonly token: string; readonly label: string }[]
}
interface Point { readonly x: number; readonly y: number }
interface Size { readonly width: number; readonly height: number }
export type LookRegion = Point & Size
export interface LookPreview extends Size {
  readonly png: string
  /** A full display in region mode is for editing only. */
  readonly ticket: string | null
}
export interface LookBridge {
  model(): Promise<LookModel>
  preview(token: string, region?: LookRegion): Promise<LookPreview>
  confirm(ticket: string): void
  cancel(): void
}

/** Work in the encoded PNG's pixel grid and round inward, never out into neighbouring pixels. */
export function regionFromDrag(a: Point, b: Point, size: Size): LookRegion {
  const x = Math.max(0, Math.ceil(Math.min(a.x, b.x))), y = Math.max(0, Math.ceil(Math.min(a.y, b.y)))
  const right = Math.min(size.width, Math.floor(Math.max(a.x, b.x)))
  const bottom = Math.min(size.height, Math.floor(Math.max(a.y, b.y)))
  return { x, y, width: Math.max(0, right - x), height: Math.max(0, bottom - y) }
}

export function validRegion(rect: unknown, size: Size): rect is LookRegion {
  if (!rect || typeof rect !== 'object' || Array.isArray(rect) || !('x' in rect) || !('y' in rect) ||
    !('width' in rect) || !('height' in rect)) return false
  const { x, y, width, height } = rect
  return typeof x === 'number' && typeof y === 'number' && typeof width === 'number' && typeof height === 'number' &&
    [x, y, width, height].every(Number.isSafeInteger) && x >= 0 && y >= 0 && width > 0 && height > 0 &&
    x + width <= size.width && y + height <= size.height && (width < size.width || height < size.height)
}
