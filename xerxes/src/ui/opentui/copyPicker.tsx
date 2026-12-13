// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'
import { $overlayState, patchOverlayState } from '../app/overlayStore.js'
import { $uiTheme } from '../app/uiStore.js'
import { copyPreview, copyRoleLabel, copyTextToClipboard, formatCopyOutcome, type CopyOutcome } from '../lib/copyText.js'
import { PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { ListOverlay, SelectableRow, useListKeys } from './overlayKit.js'
import { Span } from './primitives.js'

export interface CopyPickerProps {
  copyFn?: (text: string) => Promise<CopyOutcome>
  onCancel?: () => void
  onCopied?: (message: string) => void
  t?: Theme
}

const HINTS = [
  { key: '↑/↓', label: 'Navigate' },
  { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
  { key: 'Enter', label: 'copy' },
  { key: 'Esc', label: 'close' }
] as const

/** Bare /copy picker: lists recent copyable transcript messages (newest last) and copies the selection. */
export function CopyPicker({ copyFn, onCancel, onCopied, t: suppliedTheme }: CopyPickerProps) {
  const state = useStore($overlayState).copyPicker
  const t = suppliedTheme ?? useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const items = state?.items ?? []
  const [selected, setSelected] = useState(() => Math.max(0, items.length - 1))

  useEffect(() => { setSelected(Math.max(0, items.length - 1)) }, [state])

  const close = useCallback(() => { patchOverlayState({ copyPicker: null }); onCancel?.() }, [onCancel])
  const report = useCallback((msg: string) => { patchOverlayState({ copyPicker: null }); onCopied?.(msg) }, [onCopied])

  useListKeys({
    enabled: Boolean(state), count: items.length, selected, onSelectIndex: setSelected, onClose: close,
    closeOnCtrlC: true, allowVim: true, allowGJump: true, allowHomeEnd: false,
    pageSize: Math.max(1, Math.min(12, height - 8) - 1),
    onAccept: idx => {
      const target = items[idx]
      if (!target) { close(); return }
      void (copyFn ?? copyTextToClipboard)(target.text)
        .then(o => report(formatCopyOutcome(o)))
        .catch((err: unknown) => report(`copy failed: ${String(err)}`))
    }
  })

  if (!state) return null
  const previewWidth = Math.max(10, Math.max(1, width - 2) - 22)
  return (
    <ListOverlay getKey={item => `${item.role}:${item.ordinal}`} items={items} keyboardHints={HINTS} maxPanelHeight={16} maxVisible={12}
      renderRow={(item, idx, isSelected) => (
        <SelectableRow label={`${String(idx + 1).padStart(2)}. ${copyRoleLabel(item)}: `} labelColor={item.role === 'user' ? t.color.text : t.ds.secondary}
          onClick={() => setSelected(idx)} selected={isSelected}
          suffix={<Span color={isSelected ? t.color.text : t.ds.meta}>{copyPreview(item.text, previewWidth)}</Span>} t={t} />
      )} selected={selected} t={t} title="Copy message" />
  )
}
