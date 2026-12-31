// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { PickerPortal, useDismissHandlers, useFixedPlacement } from './pickerPrimitives.js'
import { T3Icon } from './T3Icons.js'

const modes = [
  { factory: false, label: 'Harness', description: 'Work directly in this thread' },
  { factory: true, label: 'Darius Immortals', description: 'Review a brief, then build and test in isolation' },
] as const

interface FactoryModePickerProps {
  readonly selected: boolean
  readonly disabled?: boolean
  readonly defaultOpen?: boolean
  readonly onChange: (factory: boolean) => void
}

export function FactoryModePicker({ selected, disabled = false, defaultOpen = false, onChange }: FactoryModePickerProps): ReactElement {
  const id = useId(), trigger = useRef<HTMLButtonElement>(null), menu = useRef<HTMLDivElement>(null)
  const [expanded, setExpanded] = useState(defaultOpen)
  const open = expanded && !disabled, label = modes[selected ? 1 : 0].label
  const close = (): void => { setExpanded(false); trigger.current?.focus({ preventScroll: true }) }
  useEffect(() => { if (disabled) setExpanded(false) }, [disabled])
  useDismissHandlers(open, [trigger, menu], close, { captureMouse: true, onBlur: () => setExpanded(false) })
  useFixedPlacement(open, trigger, menu, (anchor, popup) => {
    const rect = anchor.getBoundingClientRect(), { width, height } = popup.getBoundingClientRect()
    const margin = 12, gap = 6, above = rect.top - height - gap
    const top = above >= margin ? above : rect.bottom + gap
    popup.style.left = `${Math.max(margin, Math.min(rect.left, window.innerWidth - width - margin))}px`
    popup.style.top = `${Math.max(margin, Math.min(top, window.innerHeight - height - margin))}px`
  }, {
    observeAnchor: true, ignorePopupScroll: true,
    onPlace: popup => popup.querySelector<HTMLButtonElement>('[aria-checked="true"]')?.focus({ preventScroll: true }),
  })

  return <>
    <button ref={trigger} type="button" className="factory-mode-trigger" disabled={disabled} title={label}
      aria-label={`Composer mode: ${label}`} aria-haspopup="menu" aria-expanded={open} aria-controls={open ? id : undefined}
      onClick={() => setExpanded(!open)} onKeyDown={event => {
        if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
        event.preventDefault(); setExpanded(true)
      }}>
      <span className="factory-mode-trigger__label">{label}</span>
      {selected && <span className="factory-mode-trigger__short">Darius</span>}
      <T3Icon name="chevronDown" size={12} />
    </button>
    {open && <PickerPortal>
      <div ref={menu} id={id} className="factory-mode-menu" role="menu" aria-label="Composer mode" onKeyDown={event => {
        // Tab should continue from the toolbar, not from the end of the portal.
        if (event.key === 'Tab') close()
        else moveMenuFocus(event, event.currentTarget)
      }}>
        {modes.map(({ factory, label, description }, index) => <button key={label} type="button" role="menuitemradio" tabIndex={-1}
          aria-checked={selected === factory} aria-label={label} aria-describedby={`${id}-${index}`}
          onClick={() => { close(); onChange(factory) }}>
          <span>{label}<small id={`${id}-${index}`}>{description}</small></span>
          {selected === factory && <T3Icon name="check" size={14} />}
        </button>)}
      </div>
    </PickerPortal>}
  </>
}
