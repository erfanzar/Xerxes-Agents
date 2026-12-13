// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiTheme } from '../app/uiStore.js'
import type { ReasoningLevelsResponse } from '../gatewayTypes.js'
import { fitHints } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { wrappedLines } from '../lib/virtualHeights.js'
import type { Theme } from '../theme.js'
import { consumeKey, ListOverlay, SelectableRow, useListKeys } from './overlayKit.js'
import { InfoRow } from './pickerChrome.js'
import { Span } from './primitives.js'

interface LevelRow { readonly description: string; readonly effort: string }
export interface ReasoningPickerProps { onCancel?: () => void; onSelect: (effort: string) => void; t?: Theme }

/** Effort selector for the active model using provider-reported reasoning levels. */
export function ReasoningPicker({ onCancel, onSelect, t }: ReasoningPickerProps) {
  const gateway = useGateway()
  const activeTheme = t ?? useStore($uiTheme)
  const { height, width } = useTerminalDimensions()
  const [state, setState] = useState<{ levels: readonly LevelRow[]; current: string; def: string; note: string; error: string; loading: boolean }>({
    levels: [], current: '', def: '', note: '', error: '', loading: true
  })
  const [request, setRequest] = useState(0)
  const [index, setIndex] = useState(0)
  const details = useRef<ScrollBoxRenderable | null>(null)
  const { levels, current, def, note, error, loading } = state
  const close = useCallback(() => { patchOverlayState({ reasoningPicker: false }); onCancel?.() }, [onCancel])

  useEffect(() => {
    let cancelled = false
    setState(s => ({ ...s, error: '', loading: true }))
    void gateway.rpc<ReasoningLevelsResponse>('reasoning.levels', {}).then(raw => {
      if (cancelled) return
      const res = asRpcResult<ReasoningLevelsResponse>(raw)
      if (!res || !Array.isArray(res.levels)) { setState(s => ({ ...s, error: 'invalid response: reasoning.levels', loading: false })); return }
      const rows = res.levels.map(l => ({ description: l.description ?? '', effort: l.effort }))
      setState({ levels: rows, current: res.current ?? '', def: res.default ?? '', note: res.note ?? '', error: '', loading: false })
      setIndex(Math.max(0, rows.findIndex(r => r.effort === res.current)))
    }).catch((cause: unknown) => { if (!cancelled) setState(s => ({ ...s, error: rpcErrorMessage(cause), loading: false })) })
    return () => { cancelled = true }
  }, [gateway, request])

  useListKeys({
    count: loading ? 0 : levels.length, selected: index, wrap: true, allowHomeEnd: false, onSelectIndex: setIndex, onClose: close,
    onAccept: idx => { const c = levels[idx]; if (c) { patchOverlayState({ reasoningPicker: false }); onSelect(c.effort) } },
    onKey: key => {
      if (error && key.name === 'r') { consumeKey(key); setRequest(v => v + 1); return true }
      if (isPageUpKey(key) || isPageDownKey(key)) { consumeKey(key); details.current?.scrollBy(isPageUpKey(key) ? -4 : 4); return true }
      return (loading || levels.length === 0) && key.name !== 'escape'
    }
  })

  const panelWidth = Math.max(1, width - 2), maxPanelHeight = loading ? 5 : Math.max(4, Math.min(height, 16))
  const detailRows = !loading && (note || error)
    ? Math.min(5, Math.max(1, maxPanelHeight - 7), wrappedLines([note, error].filter(Boolean).join('\n'), Math.max(1, panelWidth - 4)))
    : 0
  const hints = loading ? [{ key: 'Esc', label: 'close' }]
    : [...(error ? [{ key: 'R', label: 'retry' }] : levels.length ? [{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: 'apply' }, { key: 'Ctrl+P/N', label: 'move' }] : []), { key: 'Esc', label: 'close' }]

  return (
    <ListOverlay
      {...(detailRows ? {
        beforeList: (
          <>
            <scrollbox flexShrink={0} height={detailRows} ref={details}>
              <box flexDirection="column" paddingLeft={1} paddingRight={1}>
                {note ? <text fg={activeTheme.ds.secondary} wrapMode="word">{note}</text> : null}
                {error ? <text fg={activeTheme.color.error} wrapMode="word">{`error: ${error}`}</text> : null}
              </box>
            </scrollbox>
            <InfoRow color={activeTheme.color.muted}>{fitHints(['PgUp/PgDn scroll details'], ['⌃b/⌃f'], panelWidth - 4)}</InfoRow>
          </>
        )
      } : {})}
      detailRows={detailRows} {...(error ? { empty: <></> } : { emptyText: 'nothing to select for this provider' })} extraChromeRows={detailRows ? 1 : 0}
      getKey={item => item.effort} items={loading || error ? [] : levels} keyboardHints={hints} loading={loading} loadingText="loading reasoning controls…"
      maxPanelHeight={maxPanelHeight} maxVisible={10} selected={index} t={activeTheme} title="Reasoning effort"
      renderRow={(level, i, selected) => {
        const isCurrent = level.effort === current
        const marks = [isCurrent ? 'active' : '', level.effort === def ? 'default' : ''].filter(Boolean).join(', ')
        return (
          <SelectableRow label={`${i + 1}. ${level.effort}`} onClick={() => setIndex(i)} selected={selected} t={activeTheme}
            suffix={<>{isCurrent ? <Span color={activeTheme.color.ok}>{' ✔'}</Span> : null}{marks ? <Span color={activeTheme.ds.secondary}>{` (${marks})`}</Span> : null}{level.description ? <Span color={activeTheme.color.muted}>{` · ${level.description}`}</Span> : null}</>} />
        )
      }} />
  )
}
