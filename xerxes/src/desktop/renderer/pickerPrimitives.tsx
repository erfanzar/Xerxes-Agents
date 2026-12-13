// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactElement, type ReactNode, type RefObject } from 'react'
import { createPortal } from 'react-dom'

export interface AnchorRect { readonly left: number; readonly top: number; readonly bottom: number; readonly width: number }
export interface ViewportSize { readonly width: number; readonly height: number }
export type PopupPlacement =
  | { readonly placement: 'below'; readonly left: number; readonly width: number; readonly top: number; readonly maxHeight: number }
  | { readonly placement: 'above'; readonly left: number; readonly width: number; readonly bottom: number; readonly maxHeight: number }

export function computeDropdownPlacement(anchor: AnchorRect, viewport: ViewportSize, preferredMaxHeight = 264): PopupPlacement {
  const m = 12, g = 6, below = Math.max(0, viewport.height - anchor.bottom - m - g), above = Math.max(0, anchor.top - m - g)
  const down = below >= Math.min(180, preferredMaxHeight) || below >= above
  const maxHeight = Math.max(96, Math.min(preferredMaxHeight, Math.floor(down ? below : above)))
  const width = Math.max(160, Math.min(Math.round(anchor.width), Math.max(160, viewport.width - m * 2)))
  const left = Math.max(m, Math.min(Math.round(anchor.left), Math.max(m, viewport.width - width - m)))
  return down
    ? { placement: 'below', left, width, top: Math.round(anchor.bottom + g), maxHeight }
    : { placement: 'above', left, width, bottom: Math.round(viewport.height - anchor.top + g), maxHeight }
}

export function placementToStyle(p: PopupPlacement | null, fallbackMaxHeight: number): CSSProperties {
  if (!p) return { maxHeight: `${fallbackMaxHeight}px` }
  const base = { left: `${p.left}px`, width: `${p.width}px`, maxHeight: `${p.maxHeight}px` }
  return p.placement === 'below' ? { ...base, top: `${p.top}px`, bottom: 'auto' } : { ...base, top: 'auto', bottom: `${p.bottom}px` }
}

function attachViewportSync(run: () => void, targets: readonly (HTMLElement | null)[], ignoreScrollRef?: RefObject<HTMLElement | null>): () => void {
  const obs = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(run) : null
  for (const el of targets) if (el) obs?.observe(el)
  const onScroll = (e: Event): void => {
    if (ignoreScrollRef && e.target instanceof Node && ignoreScrollRef.current?.contains(e.target)) return
    run()
  }
  window.addEventListener('resize', run)
  window.addEventListener('scroll', onScroll, true)
  return () => { obs?.disconnect(); window.removeEventListener('resize', run); window.removeEventListener('scroll', onScroll, true) }
}

export function useFixedPlacement(
  open: boolean, anchorRef: RefObject<HTMLElement | null>, popupRef: RefObject<HTMLElement | null>,
  place: (anchor: HTMLElement, popup: HTMLElement) => void,
  opts?: { readonly observeAnchor?: boolean; readonly ignorePopupScroll?: boolean; readonly onPlace?: (popup: HTMLElement) => void },
  deps: readonly unknown[] = [],
): void {
  const placeRef = useRef(place), onPlaceRef = useRef(opts?.onPlace)
  placeRef.current = place; onPlaceRef.current = opts?.onPlace
  useLayoutEffect(() => {
    if (!open || typeof window === 'undefined') return
    const anchor = anchorRef.current, popup = popupRef.current
    if (!anchor || !popup) return
    const run = (): void => placeRef.current(anchor, popup)
    run(); onPlaceRef.current?.(popup)
    return attachViewportSync(run, opts?.observeAnchor ? [popup, anchor] : [popup], opts?.ignorePopupScroll ? popupRef : undefined)
  }, [open, anchorRef, popupRef, ...deps])
}

export function useDropdownPlacement(
  open: boolean, anchorRef: RefObject<HTMLElement | null>, popupRef: RefObject<HTMLElement | null>, maxHeight: number, dep: number,
): { readonly placement: PopupPlacement | null; readonly style: CSSProperties } {
  const [placement, setPlacement] = useState<PopupPlacement | null>(null)
  useLayoutEffect(() => {
    if (!open || typeof window === 'undefined') return
    const run = (): void => {
      const r = anchorRef.current?.getBoundingClientRect()
      if (r) setPlacement(computeDropdownPlacement(r, { width: window.innerWidth, height: window.innerHeight }, maxHeight))
    }
    run()
    return attachViewportSync(run, [anchorRef.current], popupRef)
  }, [open, maxHeight, dep])
  return { placement, style: placementToStyle(placement, maxHeight) }
}

export function useDismissHandlers(
  open: boolean, insideRefs: readonly RefObject<HTMLElement | null>[], onClose: () => void,
  opts?: { readonly captureMouse?: boolean; readonly onEscape?: () => void; readonly onBlur?: () => void; readonly target?: 'window' | 'document' },
): void {
  const refs = useRef({ onClose, onEscape: opts?.onEscape, onBlur: opts?.onBlur })
  refs.current = { onClose, onEscape: opts?.onEscape, onBlur: opts?.onBlur }
  useEffect(() => {
    if (!open || typeof document === 'undefined') return
    const cap = opts?.captureMouse ?? false
    const onDown = (e: MouseEvent): void => {
      if (e.target instanceof Node && !insideRefs.some(r => r.current?.contains(e.target as Node))) refs.current.onClose()
    }
    const onKey = (e: globalThis.KeyboardEvent): void => {
      if (e.key !== 'Escape') return
      e.preventDefault(); e.stopPropagation(); (refs.current.onEscape ?? refs.current.onClose)()
    }
    const keyTarget = opts?.target === 'document' ? document : typeof window !== 'undefined' ? window : document
    const onBlur = refs.current.onBlur ? (): void => refs.current.onBlur?.() : null
    document.addEventListener('mousedown', onDown, cap)
    keyTarget.addEventListener('keydown', onKey as EventListener, true)
    if (onBlur && typeof window !== 'undefined') window.addEventListener('blur', onBlur)
    return () => {
      document.removeEventListener('mousedown', onDown, cap)
      keyTarget.removeEventListener('keydown', onKey as EventListener, true)
      if (onBlur && typeof window !== 'undefined') window.removeEventListener('blur', onBlur)
    }
  }, [open])
}

export function useScrollActiveOption(
  open: boolean, activeIndex: number, listRef: RefObject<HTMLElement | null>, shouldScrollRef: RefObject<boolean>, dep: number,
): void {
  useEffect(() => {
    if (!open || !shouldScrollRef.current) return
    shouldScrollRef.current = false
    listRef.current?.querySelector<HTMLElement>(`[data-option-index="${activeIndex}"]`)?.scrollIntoView?.({ block: 'nearest' })
  }, [open, activeIndex, dep])
}

export function PickerPortal({ children }: { readonly children: ReactNode }): ReactElement | null {
  if (!children) return null
  return typeof document === 'undefined' || !document.body ? <>{children}</> : createPortal(<div className="atelier picker-layer">{children}</div>, document.body)
}

export interface ComboboxAriaProps {
  readonly id?: string; readonly ariaLabel?: string; readonly ariaLabelledBy?: string
  readonly ariaInvalid?: boolean; readonly ariaDescribedBy?: string
}

export function comboboxAriaAttrs(props: ComboboxAriaProps, open: boolean, listId: string, activeOptionId?: string): Record<string, unknown> {
  return {
    ...(props.id !== undefined ? { id: props.id } : {}),
    ...(open ? { 'aria-controls': listId } : {}),
    ...(activeOptionId !== undefined ? { 'aria-activedescendant': activeOptionId } : {}),
    ...(props.ariaLabel !== undefined ? { 'aria-label': props.ariaLabel } : {}),
    ...(props.ariaLabelledBy !== undefined ? { 'aria-labelledby': props.ariaLabelledBy } : {}),
    ...(props.ariaInvalid ? { 'aria-invalid': true } : {}),
    ...(props.ariaDescribedBy !== undefined ? { 'aria-describedby': props.ariaDescribedBy } : {}),
  }
}

export function loadStoredStrings(key: string, max?: number, maxItemLen?: number): string[] {
  try {
    const raw = typeof localStorage !== 'undefined' ? localStorage.getItem(key) : null
    const parsed: unknown = raw ? JSON.parse(raw) : null
    if (!Array.isArray(parsed)) return []
    const out = parsed.filter((s): s is string => typeof s === 'string' && (maxItemLen === undefined || s.length <= maxItemLen))
    return max === undefined ? out : out.slice(0, max)
  } catch { return [] }
}

export function saveStoredStrings(key: string, values: readonly string[], max: number, fromEnd = false): void {
  try { if (typeof localStorage !== 'undefined') localStorage.setItem(key, JSON.stringify(fromEnd ? values.slice(-max) : values.slice(0, max))) } catch { /* ignore */ }
}
