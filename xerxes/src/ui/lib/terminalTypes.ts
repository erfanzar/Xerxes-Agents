// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export type MouseTrackingMode = 'all' | 'buttons' | 'off' | 'wheel'
export type RunExternalProcess = () => Promise<void>

export interface ScrollBoxHandle {
  getFreshScrollHeight: () => number; getLastManualScrollAt: () => number; getPendingDelta: () => number
  getScrollHeight: () => number; getScrollTop: () => number; getViewportHeight: () => number; getViewportTop: () => number
  isSticky: () => boolean; scrollBy: (dy: number) => void; scrollTo: (y: number) => void; scrollToBottom: () => void
  scrollToElement: (element: unknown, offset?: number) => void
  setClampBounds: (min: number | undefined, max: number | undefined) => void
  subscribe: (listener: () => void) => () => void
}
