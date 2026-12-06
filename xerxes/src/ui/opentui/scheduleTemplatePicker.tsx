// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useRef, useState } from 'react'
import { isAcceptKey } from '../lib/keyHints.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { overlayPanelSize, windowItems } from './overlayLayout.js'
import type { Theme } from '../theme.js'
import { SCHEDULE_TEMPLATES, scheduleDescription, type ScheduleTemplate } from '../lib/scheduleTemplates.js'
import { Box, Text } from './primitives.js'
import { DialogFooter, DialogHeader, KeyboardFooter } from './dialogChrome.js'
export function ScheduleTemplatePicker({t, onSelect, onClose}: {t: Theme; onSelect: (template: ScheduleTemplate) => void; onClose: () => void}) {
  const [selected, setSelected] = useState(0)
  const terminal = useTerminalDimensions()
  const size = overlayPanelSize(terminal, { maxWidth: 124, maxHeight: 40, minWidth: 32 })
  const bodyHeight = Math.max(2, size.height - (terminal.height < 26 ? 4 : 11))
  const window = windowItems(SCHEDULE_TEMPLATES, selected, Math.max(1, Math.floor(bodyHeight / 2)))
  const preview = useRef<ScrollBoxRenderable | null>(null)
  const template = SCHEDULE_TEMPLATES[selected]!
  useKeyboard(key => {
    if (key.eventType === 'release' || !(isAcceptKey(key) || isPageUpKey(key) || isPageDownKey(key) || ['escape','up','down'].includes(key.name))) return
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') onClose()
    else if (isPageUpKey(key) || isPageDownKey(key)) preview.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, bodyHeight - window.items.length))
    else if (isAcceptKey(key)) onSelect(template)
    else setSelected(value => (value + (key.name === 'up' ? SCHEDULE_TEMPLATES.length - 1 : 1)) % SCHEDULE_TEMPLATES.length)
  })
  return <Box flexDirection="column" flexGrow={1} minHeight={0}>
    <DialogHeader t={t} title="Schedule templates" subtitle="Choose a starting point. Review the prompt and timing before saving." />
    {window.items.map((row, i) => {
      const index = window.offset + i
      return <Box key={row.name} height={1} flexShrink={0} onMouseDown={() => setSelected(index)}><Text bold={selected === index} wrap="truncate-end" color={selected === index ? t.ds.strong : t.color.text}>{selected === index ? '> ' : '  '}{row.name}</Text></Box>
    })}
    <scrollbox key={selected} ref={preview} flexGrow={1} minHeight={1} contentOptions={{ flexDirection: 'column' }}><Text color={t.color.accent} wrap="wrap">{scheduleDescription(template.schedule, 'UTC')}</Text><Text wrap="wrap">{template.prompt}</Text><Text color={t.ds.meta}>Creates an editable draft, initially paused.</Text></scrollbox>
    <DialogFooter t={t}>
      <KeyboardFooter
        hints={[
          { key: '↑/↓', label: 'choose' },
          { key: 'Enter', label: 'use template' },
          { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' },
          { key: 'Esc', label: 'back' }
        ]}
        padX={0}
        t={t}
        width={Math.max(12, terminal.width - 4)}
      />
    </DialogFooter>
  </Box>
}
