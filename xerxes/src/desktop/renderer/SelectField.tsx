// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactElement } from 'react'
import { Icon } from './Icon.js'
import { PickerPortal, comboboxAriaAttrs, useDismissHandlers, useDropdownPlacement, useScrollActiveOption, type ComboboxAriaProps } from './pickerPrimitives.js'

export interface SelectFieldOption { readonly value: string; readonly label: string; readonly detail?: string; readonly disabled?: boolean }
export interface SelectFieldProps extends ComboboxAriaProps {
  readonly value: string; readonly options: readonly SelectFieldOption[]; readonly onChange: (value: string) => void
  readonly placeholder?: string; readonly listLabel: string; readonly disabled?: boolean; readonly className?: string; readonly maxHeight?: number
}

export function SelectField(props: SelectFieldProps): ReactElement {
  const { id, value, options, onChange, placeholder = 'Select…', listLabel, disabled = false, className, maxHeight = 280 } = props
  const listId = `${id ?? useId()}-listbox`
  const triggerRef = useRef<HTMLButtonElement>(null), popupRef = useRef<HTMLDivElement>(null), listRef = useRef<HTMLDivElement>(null), scrollActiveRef = useRef(false)
  const [open, setOpen] = useState(false), [activeIndex, setActiveIndex] = useState(0)

  const selected = options.find(opt => opt.value === value), showPopup = !disabled && open && options.length > 0
  const firstEnabled = (from = 0, step = 1): number => {
    for (let i = 0; i < options.length; i++) {
      const idx = ((from + i * step) % options.length + options.length) % options.length
      if (!options[idx]?.disabled) return idx
    }
    return -1
  }

  const { placement, style: popupStyle } = useDropdownPlacement(showPopup, triggerRef, popupRef, maxHeight, options.length)
  useDismissHandlers(showPopup, [triggerRef, popupRef], () => setOpen(false), { captureMouse: true, onEscape: () => { setOpen(false); triggerRef.current?.focus() } })
  useEffect(() => { if (showPopup) setActiveIndex(p => (p >= 0 && p < options.length ? p : 0)) }, [showPopup, options.length])
  useScrollActiveOption(showPopup, activeIndex, listRef, scrollActiveRef, options.length)

  const openMenu = (): void => {
    if (disabled || !options.length) return
    const idx = options.findIndex(o => o.value === value && !o.disabled), init = idx >= 0 ? idx : firstEnabled(0, 1)
    scrollActiveRef.current = true; setActiveIndex(init >= 0 ? init : 0); setOpen(true)
  }
  const pick = (opt: SelectFieldOption): void => { if (!opt.disabled) { onChange(opt.value); setOpen(false); triggerRef.current?.focus() } }
  const jump = (next: number): void => { if (next >= 0) { scrollActiveRef.current = true; setActiveIndex(next) } }

  const handleKeyDown = (e: KeyboardEvent<HTMLButtonElement>): void => {
    if (disabled || !options.length) return
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault()
      if (!showPopup) { openMenu(); return }
      const step = e.key === 'ArrowDown' ? 1 : -1
      jump(firstEnabled(activeIndex + step, step))
    } else if (showPopup && e.key === 'Home') { e.preventDefault(); jump(firstEnabled(0, 1)) }
    else if (showPopup && e.key === 'End') { e.preventDefault(); jump(firstEnabled(options.length - 1, -1)) }
    else if (showPopup && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); const c = options[activeIndex]; if (c && !c.disabled) pick(c) }
    else if (showPopup && e.key === 'Tab') setOpen(false)
    else if (showPopup && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setOpen(false) }
    else if (showPopup && e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      const ch = e.key.toLowerCase()
      for (let i = 1; i <= options.length; i++) {
        const idx = (activeIndex + i) % options.length, opt = options[idx]
        if (opt && !opt.disabled && opt.label.toLowerCase().startsWith(ch)) { jump(idx); break }
      }
    }
  }

  const activeOptionId = showPopup && activeIndex >= 0 && activeIndex < options.length ? `${listId}-opt-${activeIndex}` : undefined

  return (
    <div className={`select-field${showPopup ? ' is-open' : ''}${disabled ? ' is-disabled' : ''}${className ? ` ${className}` : ''}`}>
      <button
        ref={triggerRef} type="button" role="combobox" aria-haspopup="listbox" aria-expanded={showPopup}
        {...comboboxAriaAttrs(props, showPopup, listId, activeOptionId)}
        disabled={disabled} className="select-field__trigger"
        onClick={() => { if (showPopup) setOpen(false); else openMenu() }} onKeyDown={handleKeyDown}>
        <span className={`select-field__value${!selected ? ' is-placeholder' : ''}`}>{selected ? selected.label : placeholder}</span>
        <span className="select-field__caret" aria-hidden="true"><Icon name="caretDown" size={11} /></span>
      </button>
      <PickerPortal>{showPopup ? (
        <div ref={popupRef} className="combo-pop select-pop" data-placement={placement?.placement ?? 'below'} style={popupStyle}>
          <div ref={listRef} id={listId} className="combo-pop__list" role="listbox" aria-label={listLabel}>
            {options.map((opt, idx) => {
              const sel = opt.value === value
              return (
                <button key={`${opt.value}:${idx}`} id={`${listId}-opt-${idx}`} type="button" role="option"
                  data-option-index={idx} aria-selected={sel} aria-disabled={opt.disabled || undefined} disabled={opt.disabled}
                  className={`combo-pop__option select-pop__option${idx === activeIndex ? ' is-active' : ''}${sel ? ' is-selected' : ''}`}
                  onMouseDown={e => e.preventDefault()} onMouseEnter={() => { if (!opt.disabled) setActiveIndex(idx) }} onClick={() => pick(opt)}>
                  <span className="select-pop__text">
                    <span className="combo-pop__label">{opt.label}</span>
                    {opt.detail && <span className="select-pop__detail">{opt.detail}</span>}
                  </span>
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
