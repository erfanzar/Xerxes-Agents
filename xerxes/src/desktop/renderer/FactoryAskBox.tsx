// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { KeyboardEvent, ReactElement, ReactNode } from 'react'

interface AskBoxProps {
  label: string
  placeholder: string
  text: string
  setText: (text: string) => void
  busy: boolean
  onSend: () => void
  /** The row under the text: what sending does, and the button for it. */
  children: ReactNode
}

/** One box for telling Darius what to change, with its actions inside. Enter sends, Shift+Enter adds a line. */
export function AskBox({ label, placeholder, text, setText, busy, onSend, children }: AskBoxProps): ReactElement {
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    if (!busy && text.trim()) onSend()
  }
  return <div className="factory-askbox">
    <textarea rows={1} maxLength={4000} aria-label={label} placeholder={placeholder} disabled={busy} value={text}
      onChange={event => setText(event.currentTarget.value)} onKeyDown={onKeyDown} />
    <div className="factory-line">{children}</div>
  </div>
}
