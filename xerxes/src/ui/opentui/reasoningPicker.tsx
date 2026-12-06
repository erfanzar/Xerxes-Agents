// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
import type { KeyEvent, ScrollBoxRenderable } from '@opentui/core'
import { createTextAttributes } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiTheme } from '../app/uiStore.js'
import type { ReasoningLevelsResponse } from '../gatewayTypes.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import type { Theme } from '../theme.js'
import { wrappedLines } from '../lib/virtualHeights.js'
import { fitHints, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'

import { windowItems } from './overlayLayout.js'
import { InfoRow, ModalShell } from './pickerChrome.js'

const BOLD = createTextAttributes({ bold: true })
const MAX_VISIBLE = 10
const MIN_PANEL_WIDTH = 44
const MAX_PANEL_WIDTH = 90

interface LevelRow {
  readonly description: string
  readonly effort: string
}

export interface ReasoningPickerProps {
  onCancel?: () => void
  onSelect: (effort: string) => void
  t?: Theme
}

const consume = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

/**
 * Effort selector for the active model.
 *
 * The rows are whatever the provider reports for the model in use. Nothing
 * here is a fixed menu: the set varies per model, and providers that only
 * switch thinking on and off — or decide it themselves — render as such
 * rather than as a graded scale that cannot be honored.
 */
export function ReasoningPicker({ onCancel, onSelect, t }: ReasoningPickerProps) {
  const gateway = useGateway()
  const theme = useStore($uiTheme)
  const activeTheme = t ?? theme
  const { height, width } = useTerminalDimensions()

  const [levels, setLevels] = useState<readonly LevelRow[]>([])
  const [current, setCurrent] = useState('')
  const [defaultEffort, setDefaultEffort] = useState('')
  const [note, setNote] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [request, setRequest] = useState(0)
  const [index, setIndex] = useState(0)
  const details = useRef<ScrollBoxRenderable | null>(null)

  const close = useCallback(() => {
    patchOverlayState({ reasoningPicker: false })
    onCancel?.()
  }, [onCancel])

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError('')
    void gateway
      .rpc<ReasoningLevelsResponse>('reasoning.levels', {})
      .then(raw => {
        if (cancelled) return
        const result = asRpcResult<ReasoningLevelsResponse>(raw)
        if (!result || !Array.isArray(result.levels)) {
          setError('invalid response: reasoning.levels')
          setLoading(false)
          return
        }
        const rows = (result.levels ?? []).map(level => ({
          description: level.description ?? '',
          effort: level.effort
        }))
        setLevels(rows)
        setCurrent(result.current ?? '')
        setDefaultEffort(result.default ?? '')
        setNote(result.note ?? '')
        // Open on the active effort so Enter is a no-op rather than a
        // surprise change to whatever happens to sit at the top.
        const activeIndex = rows.findIndex(row => row.effort === result.current)
        setIndex(activeIndex >= 0 ? activeIndex : 0)
        setLoading(false)
      })
      .catch((cause: unknown) => {
        if (cancelled) return
        setError(rpcErrorMessage(cause))
        setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [gateway, request])

  const handleKey = useCallback(
    (key: KeyEvent) => {
      const name = key.name ?? ''
      if (name === 'escape') {
        consume(key)
        close()
        return
      }
      if (error && name === 'r') {
        consume(key)
        setRequest(value => value + 1)
        return
      }
      if (isPageUpKey(key) || isPageDownKey(key)) {
        consume(key)
        details.current?.scrollBy(isPageUpKey(key) ? -4 : 4)
        return
      }
      if (loading || levels.length === 0) {
        return
      }
      if (name === 'up' || (key.ctrl && name === 'p')) {
        consume(key)
        setIndex(previous => (previous - 1 + levels.length) % levels.length)
        return
      }
      if (name === 'down' || (key.ctrl && name === 'n')) {
        consume(key)
        setIndex(previous => (previous + 1) % levels.length)
        return
      }
      if (isAcceptKey(key)) {
        consume(key)
        const chosen = levels[index]
        if (chosen) {
          patchOverlayState({ reasoningPicker: false })
          onSelect(chosen.effort)
        }
      }
    },
    [close, error, index, levels, loading, onSelect]
  )

  useKeyboard(handleKey)

  const panelWidth = Math.max(1, width - 2)
  const maxPanelHeight = Math.max(4, Math.min(height, 16))
  const detailRows = note || error ? Math.min(5, Math.max(1, maxPanelHeight - 7), wrappedLines([note, error].filter(Boolean).join('\n'), Math.max(1, panelWidth - 4))) : 0
  const chromeRows = (height >= 20 ? 5 : 3) + (detailRows ? 1 : 0)
  const visible = Math.max(1, Math.min(MAX_VISIBLE, levels.length || 1, Math.max(1, maxPanelHeight - chromeRows - detailRows)))
  const panelHeight = Math.min(maxPanelHeight, visible + detailRows + chromeRows)
  const { items: visibleLevels, offset } = windowItems(levels, index, visible)

  // Composed by the daemon: it depends on the provider's reasoning shape,
  // not just on whether the list came back live.
  const subtitle = note

  if (loading) {
    return (
      <ModalShell
        height={height}
        keyboardHints={[{ key: 'Esc', label: 'close' }]}
        panelHeight={5}
        panelWidth={panelWidth}
        t={activeTheme}
        title="Reasoning effort"
        width={width}
      >
        <InfoRow color={activeTheme.color.muted}>loading reasoning controls…</InfoRow>
      </ModalShell>
    )
  }

  return (
    <ModalShell
      height={height}
      keyboardHints={[
        ...(error
          ? [{ key: 'R', label: 'retry' }]
          : levels.length
            ? [
                { key: '↑/↓', label: 'select' },
                { key: 'Enter', label: 'apply' },
                { key: 'Ctrl+P/N', label: 'move' }
              ]
            : []),
        { key: 'Esc', label: 'close' }
      ]}
      panelHeight={panelHeight}
      panelWidth={panelWidth}
      t={activeTheme}
      title="Reasoning effort"
      width={width}
    >
      {detailRows ? <scrollbox ref={details} height={detailRows} flexShrink={0}>
        <box paddingLeft={1} paddingRight={1} flexDirection="column">
          {subtitle ? <text fg={activeTheme.ds.secondary} wrapMode="word">{subtitle}</text> : null}
          {error ? <text fg={activeTheme.color.error} wrapMode="word">{`error: ${error}`}</text> : null}
        </box>
      </scrollbox> : null}
      {detailRows ? <InfoRow color={activeTheme.color.muted}>{fitHints(['PgUp/PgDn scroll details'], ['⌃b/⌃f'], panelWidth - 4)}</InfoRow> : null}

      {error ? null : levels.length === 0 ? (
        <InfoRow color={activeTheme.color.muted}>nothing to select for this provider</InfoRow>
      ) : (
        visibleLevels.map((level, rowIndex) => {
          const absoluteIndex = offset + rowIndex
          const selected = absoluteIndex === index
          const isCurrent = level.effort === current
          const marks = [
            isCurrent ? 'active' : '',
            level.effort === defaultEffort ? 'default' : ''
          ].filter(Boolean)
          const suffix = marks.length ? ` (${marks.join(', ')})` : ''

          return (
            <box
              flexShrink={0}
              height={1}
              key={level.effort}
              onMouseDown={() => setIndex(absoluteIndex)}
              paddingLeft={1}
              paddingRight={1}
              width="100%"
            >
              <text
                fg={selected ? activeTheme.ds.strong : activeTheme.color.text}
                flexShrink={0}
                truncate
                width="100%"
                wrapMode="none"
              >
                <span attributes={selected ? BOLD : undefined} fg={activeTheme.color.accent}>{selected ? '> ' : '  '}</span>
                <span attributes={selected ? BOLD : undefined} fg={selected ? activeTheme.ds.strong : activeTheme.color.text}>
                  {`${absoluteIndex + 1}. ${level.effort}`}
                </span>
                {isCurrent ? <span fg={activeTheme.color.ok}>{' ✔'}</span> : null}
                {suffix ? <span fg={activeTheme.ds.secondary}>{suffix}</span> : null}
                {level.description ? <span fg={activeTheme.color.muted}>{` · ${level.description}`}</span> : null}
              </text>
            </box>
          )
        })
      )}
    </ModalShell>
  )
}
