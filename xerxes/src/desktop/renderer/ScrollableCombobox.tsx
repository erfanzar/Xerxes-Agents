// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type ReactElement } from 'react'
import { Icon } from './Icon.js'
import {
  PickerPortal, comboboxAriaAttrs, computeDropdownPlacement, useDismissHandlers, useDropdownPlacement, useScrollActiveOption,
  type AnchorRect, type ComboboxAriaProps, type PopupPlacement, type ViewportSize,
} from './pickerPrimitives.js'

export type ComboboxAnchorRect = AnchorRect
export type ComboboxViewport = ViewportSize
export type ComboboxPlacement = PopupPlacement
export const computeComboboxPlacement = computeDropdownPlacement

export function filterComboboxOptions(options: readonly string[], query: string, filtering: boolean): string[] {
  const unique = [...new Set(options.filter(Boolean))], needle = query.trim().toLowerCase()
  if (!filtering || !needle) return unique
  const prefix: string[] = [], contains: string[] = []
  for (const opt of unique) {
    const lower = opt.toLowerCase()
    if (lower.startsWith(needle)) prefix.push(opt)
    else if (lower.includes(needle)) contains.push(opt)
  }
  return [...prefix, ...contains]
}

export interface ScrollableComboboxProps extends ComboboxAriaProps {
  readonly value: string; readonly options: readonly string[]
  readonly onChange: (value: string) => void; readonly onSelect?: (value: string) => void
  readonly placeholder?: string; readonly listLabel: string; readonly toggleLabel?: string
  readonly spellCheck?: boolean; readonly disabled?: boolean; readonly variant?: 'workspace' | 'field'
  readonly className?: string; readonly maxHeight?: number
}

export function ScrollableCombobox(props: ScrollableComboboxProps): ReactElement {
  const { id, value, options, onChange, onSelect, placeholder, listLabel, toggleLabel, spellCheck = false, disabled = false, variant = 'field', className, maxHeight = 264 } = props
  const listId = `${id ?? useId()}-listbox`
  const wrapperRef = useRef<HTMLDivElement>(null), inputRef = useRef<HTMLInputElement>(null)
  const popupRef = useRef<HTMLDivElement>(null), listRef = useRef<HTMLDivElement>(null)
  const scrollActiveRef = useRef(false), suppressFocusOpenRef = useRef(false), keyNavRef = useRef(false)
  const [open, setOpen] = useState(false), [filtering, setFiltering] = useState(false), [activeIndex, setActiveIndex] = useState(0)

  const allOptions = useMemo(() => filterComboboxOptions(options, '', false), [options])
  const visibleOptions = useMemo(() => filterComboboxOptions(options, value, filtering), [options, value, filtering])
  const hasOptions = allOptions.length > 0, showPopup = !disabled && open && visibleOptions.length > 0

  useEffect(() => { if (showPopup) setActiveIndex(p => (p >= 0 && p < visibleOptions.length ? p : 0)) }, [showPopup, visibleOptions.length])
  const { placement, style: popupStyle } = useDropdownPlacement(showPopup, wrapperRef, popupRef, maxHeight, visibleOptions.length)
  const closeMenu = (restoreFocus = false): void => {
    setOpen(false); setFiltering(false); keyNavRef.current = false
    if (restoreFocus) { suppressFocusOpenRef.current = true; inputRef.current?.focus() }
  }
  useDismissHandlers(showPopup, [wrapperRef, popupRef], () => closeMenu(false), { captureMouse: true, onEscape: () => closeMenu(true), onBlur: () => closeMenu(false) })
  useScrollActiveOption(showPopup, activeIndex, listRef, scrollActiveRef, visibleOptions.length)

  const openFullList = (): void => {
    if (disabled || !hasOptions) return
    const idx = allOptions.findIndex(opt => opt.toLowerCase() === value.trim().toLowerCase())
    scrollActiveRef.current = true; keyNavRef.current = false
    setFiltering(false); setActiveIndex(idx >= 0 ? idx : 0); setOpen(true)
  }
  const selectOption = (opt: string): void => { (onSelect ?? onChange)(opt); closeMenu(true) }
  const move = (next: number | ((p: number) => number)): void => { scrollActiveRef.current = true; keyNavRef.current = true; setActiveIndex(next) }

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>): void => {
    if (disabled || !hasOptions) return
    const len = visibleOptions.length
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      if (!showPopup) { openFullList(); keyNavRef.current = true; return }
      move(p => (p + 1) % len)
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      if (!showPopup) { scrollActiveRef.current = true; keyNavRef.current = true; setFiltering(false); setActiveIndex(allOptions.length - 1); setOpen(true); return }
      move(p => (p - 1 + len) % len)
    } else if (showPopup && e.key === 'PageDown') { e.preventDefault(); move(p => Math.min(len - 1, p + 6)) }
    else if (showPopup && e.key === 'PageUp') { e.preventDefault(); move(p => Math.max(0, p - 6)) }
    else if (showPopup && e.key === 'Home') { e.preventDefault(); move(0) }
    else if (showPopup && e.key === 'End') { e.preventDefault(); move(len - 1) }
    else if (showPopup && e.key === 'Enter') {
      const chosen = visibleOptions[activeIndex], exact = visibleOptions.find(opt => opt.toLowerCase() === value.trim().toLowerCase())
      if (keyNavRef.current && chosen !== undefined) { e.preventDefault(); selectOption(chosen) }
      else if (exact !== undefined) { e.preventDefault(); selectOption(exact) }
      else { setOpen(false); setFiltering(false) }
    } else if (showPopup && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeMenu(false) }
  }

  const norm = value.trim().toLowerCase()
  const activeOptionId = showPopup && activeIndex >= 0 && activeIndex < visibleOptions.length ? `${listId}-opt-${activeIndex}` : undefined

  return (
    <div ref={wrapperRef} className={`combo-field combo-field--${variant}${hasOptions ? ' has-options' : ''}${showPopup ? ' is-open' : ''}${className ? ` ${className}` : ''}`}>
      <input
        ref={inputRef} type="text" role="combobox" aria-autocomplete="list" aria-expanded={showPopup}
        {...comboboxAriaAttrs(props, showPopup, listId, activeOptionId)}
        value={value} {...(placeholder !== undefined ? { placeholder } : {})} spellCheck={spellCheck} disabled={disabled}
        autoComplete="off" className="combo-field__input"
        onFocus={() => { if (suppressFocusOpenRef.current) { suppressFocusOpenRef.current = false; return } if (hasOptions) openFullList() }}
        onClick={() => { if (hasOptions && !open) openFullList() }}
        onChange={e => { onChange(e.target.value); if (hasOptions) { keyNavRef.current = false; setFiltering(true); setActiveIndex(0); setOpen(true) } }}
        onBlur={e => { if (e.relatedTarget instanceof Node && !wrapperRef.current?.contains(e.relatedTarget) && !popupRef.current?.contains(e.relatedTarget)) { setOpen(false); setFiltering(false) } }}
        onKeyDown={handleKeyDown}
      />
      {hasOptions && (
        <button type="button" className="combo-field__toggle" tabIndex={-1} disabled={disabled}
          aria-label={toggleLabel ?? `Toggle ${listLabel}`} aria-expanded={showPopup}
          onMouseDown={e => e.preventDefault()}
          onClick={() => { if (showPopup) { setOpen(false); setFiltering(false) } else { openFullList(); suppressFocusOpenRef.current = true; inputRef.current?.focus() } }}>
          <Icon name="caretDown" size={11} />
        </button>
      )}
      <PickerPortal>{showPopup ? (
        <div ref={popupRef} className={`combo-pop${variant === 'workspace' ? ' combo-pop--workspace' : ''}`} data-placement={placement?.placement ?? 'below'} style={popupStyle}>
          <div ref={listRef} id={listId} className="combo-pop__list" role="listbox" aria-label={listLabel}>
            {visibleOptions.map((opt, idx) => {
              const sel = opt.toLowerCase() === norm
              return (
                <button key={opt} id={`${listId}-opt-${idx}`} type="button" role="option" data-option-index={idx}
                  aria-selected={sel} className={`combo-pop__option${idx === activeIndex ? ' is-active' : ''}${sel ? ' is-selected' : ''}`}
                  onMouseDown={e => e.preventDefault()} onMouseEnter={() => setActiveIndex(idx)} onClick={() => selectOption(opt)}>
                  <span className="combo-pop__label">{opt}</span>
                  {sel && <span className="combo-pop__check" aria-hidden="true"><Icon name="check" size={12} /></span>}
                </button>
              )
            })}
          </div>
        </div>
      ) : null}</PickerPortal>
    </div>
  )
}
