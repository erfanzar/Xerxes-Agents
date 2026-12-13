// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useRef, useState } from 'react'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { SCHEDULE_TEMPLATES, scheduleDescription, type ScheduleTemplate } from '../lib/scheduleTemplates.js'
import type { Theme } from '../theme.js'
import type { KeyboardHint } from './dialogChrome.js'
import { ListOverlay, SelectableRow, consumeKey, useListKeys } from './overlayKit.js'
import { Text } from './primitives.js'
const HINTS: readonly KeyboardHint[] = [{ key: '↑/↓', label: 'choose' }, { key: 'Enter', label: 'use template' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'back' }]
export function ScheduleTemplatePicker({ t, onSelect, onClose }: { t: Theme; onSelect: (template: ScheduleTemplate) => void; onClose: () => void }) {
  const [selected, setSelected] = useState(0), preview = useRef<ScrollBoxRenderable | null>(null), template = SCHEDULE_TEMPLATES[selected]!
  useListKeys({
    count: SCHEDULE_TEMPLATES.length, selected, onSelectIndex: setSelected, onClose, wrap: true, onAccept: i => onSelect(SCHEDULE_TEMPLATES[i]!),
    onKey: k => { if (!isPageUpKey(k) && !isPageDownKey(k)) return false; consumeKey(k); preview.current?.scrollBy((isPageUpKey(k) ? -1 : 1) * 6); return true },
  })
  return (
    <ListOverlay
      afterList={<scrollbox contentOptions={{ flexDirection: 'column' }} flexGrow={1} key={selected} minHeight={1} ref={preview}><Text color={t.color.accent} wrap="wrap">{scheduleDescription(template.schedule, 'UTC')}</Text><Text wrap="wrap">{template.prompt}</Text><Text color={t.ds.meta}>Creates an editable draft, initially paused.</Text></scrollbox>}
      getKey={r => r.name} items={SCHEDULE_TEMPLATES} keyboardHints={HINTS} selected={selected} shell="fullscreen" subtitle="Choose a starting point. Review the prompt and timing before saving." t={t} title="Schedule templates"
      renderRow={(r, i, sel) => <SelectableRow label={r.name} onClick={() => setSelected(i)} padX={0} selected={sel} t={t} />}
    />
  )
}
