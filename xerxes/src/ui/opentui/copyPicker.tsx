// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
import type { KeyEvent } from '@opentui/core'
import { createTextAttributes } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

import { $overlayState, patchOverlayState } from '../app/overlayStore.js'
import { $uiTheme } from '../app/uiStore.js'
import type { CopyOutcome } from '../lib/copyText.js'
import { copyPreview, copyRoleLabel, copyTextToClipboard, formatCopyOutcome } from '../lib/copyText.js'
import type { Theme } from '../theme.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'

import { windowItems } from './overlayLayout.js'
import { ModalShell } from './pickerChrome.js'

const BOLD = createTextAttributes({ bold: true })
const MAX_VISIBLE = 12
const MIN_PANEL_WIDTH = 44
const MAX_PANEL_WIDTH = 96

export interface CopyPickerProps {
  copyFn?: (text: string) => Promise<CopyOutcome>
  onCancel?: () => void
  onCopied?: (message: string) => void
  t?: Theme
}

const consume = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

/**
 * Bare /copy picker: lists recent copyable transcript messages (both roles,
 * newest last) and copies the highlighted one through the same
 * native → OSC52 clipboard chain as /copy and Ctrl+O. Closing the overlay
 * (Enter, Esc, Ctrl+C, or a failed copy) restores the prior screen because
 * the panel is absolutely positioned above the transcript — no transcript
 * state is touched.
 */
export function CopyPicker({ copyFn, onCancel, onCopied, t: suppliedTheme }: CopyPickerProps) {
  const overlay = useStore($overlayState)
  const storeTheme = useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const t = suppliedTheme ?? storeTheme
  const state = overlay.copyPicker
  const items = state?.items ?? []

  const [selected, setSelected] = useState(() => Math.max(0, items.length - 1))

  // Re-open with a fresh snapshot → start on the newest message again.
  useEffect(() => {
    setSelected(Math.max(0, items.length - 1))
  }, [state])

  const close = useCallback(() => {
    patchOverlayState({ copyPicker: null })
    onCancel?.()
  }, [onCancel])

  const report = useCallback(
    (message: string) => {
      patchOverlayState({ copyPicker: null })
      onCopied?.(message)
    },
    [onCopied]
  )

  useKeyboard(event => {
    if (!state) {
      return
    }

    const name = event.name.toLowerCase()
    const isEscape = name === 'escape'
    const isReturn = isAcceptKey(event)

    if (isEscape || (event.ctrl && name === 'c')) {
      consume(event)
      close()

      return
    }

    if (name === 'up' || name === 'k' || (event.ctrl && name === 'p')) {
      consume(event)
      setSelected(index => Math.max(0, index - 1))

      return
    }

    if (name === 'down' || name === 'j' || (event.ctrl && name === 'n')) {
      consume(event)
      setSelected(index => Math.min(Math.max(0, items.length - 1), index + 1))

      return
    }

    if (isPageUpKey(event)) {
      consume(event)
      setSelected(index => Math.max(0, index - Math.max(1, Math.min(MAX_VISIBLE, height - 8) - 1)))

      return
    }

    if (isPageDownKey(event)) {
      consume(event)
      setSelected(index => Math.min(Math.max(0, items.length - 1), index + Math.max(1, Math.min(MAX_VISIBLE, height - 8) - 1)))

      return
    }

    if (name === 'g') {
      consume(event)
      setSelected(event.shift ? Math.max(0, items.length - 1) : 0)

      return
    }

    if (isReturn) {
      consume(event)
      const target = items[selected]

      if (!target) {
        close()

        return
      }

      void (copyFn ?? copyTextToClipboard)(target.text)
        .then(outcome => report(formatCopyOutcome(outcome)))
        .catch((error: unknown) => report(`copy failed: ${String(error)}`))
    }
  })

  if (!state) {
    return null
  }

  const panelWidth = Math.max(1, width - 2)
  const maxPanelHeight = Math.max(4, Math.min(height, 16))
  const chromeRows = height >= 20 ? 5 : 3
  const visible = Math.max(1, Math.min(MAX_VISIBLE, items.length || 1, Math.max(1, maxPanelHeight - chromeRows)))
  const { items: rows, offset } = windowItems(items, selected, visible)
  const previewWidth = Math.max(10, panelWidth - 22)
  const panelHeight = Math.min(maxPanelHeight, Math.max(1, rows.length) + chromeRows)

  return (
    <ModalShell
      height={height}
      keyboardHints={[
        { key: '↑/↓', label: 'Navigate' },
        { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
        { key: 'Enter', label: 'copy' },
        { key: 'Esc', label: 'close' }
      ]}
      panelHeight={panelHeight}
      panelWidth={panelWidth}
      t={t}
      title="Copy message"
      width={width}
    >
      {rows.map((item, rowIndex) => {
        const index = offset + rowIndex
        const isSelected = index === selected
        const label = copyRoleLabel(item)
        const preview = copyPreview(item.text, previewWidth)

        return (
          <box
            flexShrink={0}
            height={1}
            key={`${item.role}:${item.ordinal}`}
            onMouseDown={() => setSelected(index)}
            paddingLeft={1}
            paddingRight={1}
            width="100%"
          >
            <text
              fg={isSelected ? t.ds.strong : item.role === 'user' ? t.color.text : t.ds.secondary}
              flexShrink={0}
              truncate
              width="100%"
              wrapMode="none"
            >
              <span attributes={isSelected ? BOLD : undefined} fg={t.color.accent}>{isSelected ? '> ' : '  '}</span>
              <span
                attributes={isSelected ? BOLD : undefined}
                fg={isSelected ? t.ds.strong : item.role === 'user' ? t.color.text : t.ds.secondary}
              >
                {`${String(index + 1).padStart(2)}. ${label}: `}
              </span>
              <span fg={isSelected ? t.color.text : t.ds.meta}>{preview}</span>
            </text>
          </box>
        )
      })}
    </ModalShell>
  )
}
