// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { Icon } from './Icon.js'

export async function copyToClipboard(text: string, write?: (text: string) => Promise<unknown>): Promise<boolean> {
  if (write) { try { await write(text); return true } catch { /* fallback */ } }
  if (typeof navigator === 'object' && typeof navigator.clipboard?.writeText === 'function') {
    try { await navigator.clipboard.writeText(text); return true } catch { /* fallback */ }
  }
  if (typeof document === 'undefined') return false
  const area = document.createElement('textarea')
  area.value = text; area.setAttribute('readonly', ''); area.style.position = 'fixed'; area.style.opacity = '0'
  document.body.appendChild(area); area.select()
  let copied = false
  try { copied = document.execCommand('copy') } catch { copied = false }
  area.remove()
  return copied
}

export function CopyButton({ text, label = 'Copy', icon = false, className = icon ? 'copybtn copybtn--icon' : 'copybtn', write }: { text: string; label?: string; icon?: boolean; className?: string; write?: (text: string) => Promise<unknown> }): ReactElement {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  return (
    <button type="button" className={className}
      onClick={e => {
        e.stopPropagation(); e.preventDefault()
        void copyToClipboard(text, write).then(copied => { setState(copied ? 'copied' : 'failed'); clearTimeout(timer.current); timer.current = setTimeout(() => setState('idle'), 1400) })
      }}
      aria-label={state === 'copied' ? 'Copied' : label} title={state === 'failed' ? 'Copy failed. Select and press ⌘C.' : label}>
      {icon ? <Icon name={state === 'copied' ? 'check' : state === 'failed' ? 'warning' : 'copy'} size={15} /> : state === 'copied' ? 'Copied' : state === 'failed' ? 'Press ⌘C' : label}
    </button>
  )
}
