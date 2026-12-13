// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useTerminalDimensions } from '@opentui/react'
import type { KeyEvent, ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Theme } from '../theme.js'
import { KeyboardFooter, type KeyboardHint } from './pickerChrome.js'
import { Box, Text } from './primitives.js'

export interface SettingsFormField { id: number; label: string; value: string; group: string }
export const isPlainLetter = (key: KeyEvent, letter: string): boolean =>
  key.name.toLowerCase() === letter && !key.ctrl && !key.meta && !key.option && !key.super && !key.hyper

/** Guard the exact transition that would discard edits (back, close or reload). */
export function useDiscardGuard() {
  const [transition, setTransition] = useState<(() => void) | null>(null)
  return {
    prompt: transition ? 'Discard changes? Y discard · N/Esc back' : '',
    request(dirty: boolean, leave: () => void) { if (dirty) setTransition(() => leave); else leave() },
    handles(key: KeyEvent) {
      if (!transition) return false
      key.preventDefault(); key.stopPropagation()
      if (isPlainLetter(key, 'y')) { setTransition(null); transition() }
      else if (isPlainLetter(key, 'n') || key.name === 'escape') setTransition(null)
      return true
    },
  }
}

/** Common presentation for operational forms; values and actions stay with their owners. */
export function SettingsFormLayout({ t, title, subtitle, fields, selected, onSelect, editor, help, compactHelp, compactPreview, summary, error, busy, submitHint, prompt }: {
  t: Theme; title: string; subtitle: string; fields: SettingsFormField[]; selected: number; onSelect: (id: number) => void
  editor?: ReactNode; help: ReactNode; compactHelp?: ReactNode; summary?: ReactNode; error: string; busy: string; compactPreview?: string; submitHint: string; prompt: string
}) {
  const terminal = useTerminalDimensions(), compact = terminal.height < 26, wide = terminal.width >= 100 && !compact
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const index = fields.findIndex(row => row.id === selected), active = fields[index]
  useEffect(() => { const timer = setTimeout(() => scroll.current?.scrollChildIntoView(`setting-field-${selected}`), 0); return () => clearTimeout(timer) }, [selected])
  const visible = compact ? fields.slice(Math.max(0, index - 1), index + 2) : fields
  const hints: KeyboardHint[] = [{ key: 'Tab', label: 'field' }, ...(editor ? [] : [{ key: '←/→', label: 'choose' }]), { key: submitHint, label: '' }, { key: 'Esc', label: 'back' }]
  return (
    <Box flexDirection="column" flexGrow={1} minHeight={0} paddingX={terminal.width >= 70 ? 1 : 0}>
      <Box flexDirection="column" flexShrink={0} paddingBottom={compact ? 0 : 1}>
        <Text bold color={t.ds.strong}>{title}</Text>
        {!compact ? <Text color={t.ds.meta} wrap="wrap">{subtitle}</Text> : null}
      </Box>
      <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} gap={wide ? 2 : 0} minHeight={0} paddingTop={compact ? 0 : 1}>
        <scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexBasis: 0, flexGrow: 1, minHeight: compact ? 3 : 4, minWidth: 0 }}>
          {visible.map((row, pos) => (
            <Box flexDirection="column" flexShrink={0} id={`setting-field-${row.id}`} key={row.id}>
              {pos === 0 || visible[pos - 1]?.group !== row.group ? <Box marginTop={pos && !compact ? 1 : 0}><Text bold color={t.color.accent}>{row.group}</Text></Box> : null}
              <Box onClick={() => { if (!busy && !prompt) onSelect(row.id) }}><Text bold={selected === row.id} color={selected === row.id ? t.ds.strong : t.ds.secondary} wrap="wrap">{selected === row.id ? '> ' : '  '}{row.label}: {row.value}</Text></Box>
            </Box>
          ))}
        </scrollbox>
        <Box {...(wide ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 1 } : { borderColor: t.ds.divider, borderSides: ['top' as const], paddingTop: 1 })} flexDirection="column" flexShrink={0} minHeight={0} width={wide ? '40%' : '100%'}>
          <Box flexDirection="column" flexShrink={0} paddingX={wide ? 0 : 1} paddingY={compact ? 0 : 1}>
            <Text color={t.color.accent}>{`EDIT · ${index + 1}/${fields.length}`}</Text>
            <Text bold color={t.ds.strong} wrap="wrap">{active?.label}</Text>
            {editor || <Text color={t.color.text} wrap="wrap">{active?.value}</Text>}
            {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
            {!compact ? <Text color={t.ds.meta} wrap="wrap">{editor ? 'Type to edit · Tab to continue' : '← → or Space to choose'}</Text> : null}
          </Box>
          {!compact ? <Box flexDirection="column" flexShrink={0} paddingTop={1}>{help}</Box> : compactHelp ? <Box flexDirection="column" flexShrink={0}>{compactHelp}</Box> : null}
          {!compact && summary ? <Box flexDirection="column" marginTop={1} paddingTop={1}><Text color={t.color.accent}>RUN PREVIEW</Text>{summary}</Box> : null}
        </Box>
      </Box>
      {compact && compactPreview ? <Text wrap="truncate-end">{compactPreview}</Text> : null}
      <Box {...(!compact ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})} flexDirection="column" flexShrink={0} marginTop={compact ? 0 : 1} width="100%">
        {busy || prompt ? <Text color={prompt ? t.color.warn : t.ds.secondary} wrap="wrap">{busy || prompt}</Text> : <KeyboardFooter hints={hints} padX={0} t={t} width={Math.max(12, terminal.width - (terminal.width >= 60 ? 6 : 2))} />}
      </Box>
    </Box>
  )
}
