// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard } from '@opentui/react'
import type { TextareaRenderable } from '@opentui/core'
import { useRef, useState } from 'react'
import type { Theme } from '../theme.js'
import { DialogFooter } from './dialogChrome.js'
import { Box, Text } from './primitives.js'

export interface RecordField { key: string; label: string; help?: string }

/** A keyboard form with one roomy editor; values stay with the owning workflow. */
export function RecordForm({ t, fields, values, onChange, onSubmit, onBack, busy, submitLabel }: {
  t: Theme; fields: RecordField[]; values: Record<string, string>; onChange: (key: string, value: string) => void; onSubmit: () => void; onBack: () => void; busy: boolean; submitLabel: string
}) {
  const [index, setIndex] = useState(0), input = useRef<TextareaRenderable | null>(null), field = fields[Math.min(index, fields.length - 1)]
  useKeyboard(key => {
    if (key.eventType === 'release' || !(key.name === 'tab' || key.name === 'escape' || (key.ctrl && key.name === 's'))) return
    key.preventDefault(); key.stopPropagation()
    if (busy) return
    if (key.name === 'escape') onBack()
    else if (key.name === 'tab') { if (fields.length > 0) setIndex(v => (v + (key.shift ? fields.length - 1 : 1)) % fields.length) }
    else onSubmit()
  })
  if (!field) return <Box flexDirection="column" flexGrow={1}><Text color={t.ds.secondary}>No input values required.</Text><DialogFooter t={t}><Text color={t.ds.secondary}>Ctrl+S {submitLabel} · Esc back</Text></DialogFooter></Box>
  return (
    <Box flexDirection="column" flexGrow={1} minHeight={0}>
      <Text color={t.color.accent} wrap="wrap">{field.label} · {index + 1}/{fields.length}</Text>
      {field.help ? <box flexShrink={0} maxHeight={2} overflow="hidden"><Text color={t.ds.secondary} wrap="wrap">{field.help}</Text></box> : null}
      <Box borderColor={t.color.accent} borderStyle="round" flexDirection="column" flexGrow={1} minHeight={3} paddingX={1}>
        <textarea flexGrow={1} focused={!busy} focusedBackgroundColor={t.ds.sunken} focusedTextColor={t.color.text} initialValue={values[field.key] ?? ''} key={field.key} minHeight={1} onContentChange={() => { if (input.current) onChange(field.key, input.current.plainText) }} placeholder={`Enter ${field.label.toLowerCase()}…`} placeholderColor={t.color.muted} ref={input} />
      </Box>
      <DialogFooter t={t}><Text color={t.ds.secondary} wrap="wrap">Tab / Shift+Tab fields · Ctrl+S {submitLabel} · Esc back</Text></DialogFooter>
    </Box>
  )
}
