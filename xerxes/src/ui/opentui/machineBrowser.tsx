// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useEffect, useRef, useState } from 'react'
import { useGateway } from '../app/gatewayContext.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import type { Theme } from '../theme.js'
import { ListOverlay, SelectableRow, consumeKey, useListKeys } from './overlayKit.js'
import { InfoRow, type KeyboardHint } from './pickerChrome.js'
const FOLDER_HINTS: readonly KeyboardHint[] = [{ key: 'Enter', label: 'open' }, { key: 'Space', label: 'choose' }, { key: '←', label: 'parent' }, { key: 'R', label: 'reload' }, { key: 'Esc', label: 'back' }]
const HOST_HINTS: readonly KeyboardHint[] = [{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: 'choose' }, { key: 'R', label: 'reload' }, { key: 'Esc', label: 'back' }]
export function MachineBrowser({ t, target, initialPath = '', onSelect, onCancel }: { t: Theme; target?: string; initialPath?: string; onSelect: (value: string) => void; onCancel: () => void }) {
  const gateway = useGateway(), [path, setPath] = useState(initialPath), [items, setItems] = useState<string[]>([]), [index, setIndex] = useState(0)
  const [loading, setLoading] = useState(true), [error, setError] = useState(''), [truncated, setTruncated] = useState(false), generation = useRef(0), attempted = useRef(initialPath)
  const load = async (folder: string) => {
    attempted.current = folder; const req = ++generation.current; setLoading(true); setError('')
    try {
      const command = target ? `machine browse ${target}${folder ? ` ${Buffer.from(folder).toString('base64url')}` : ''}` : 'machine hosts'
      const r = asRpcResult(await gateway.rpc('slash.exec', { command })); if (req !== generation.current) return
      if (!r?.ok) throw new Error(r?.error ?? 'Could not load choices')
      const entries = target ? r.directories : r.hosts
      if (!Array.isArray(entries) || !entries.every(e => typeof e === 'string')) throw new Error('Invalid machine browser response')
      if (target && (typeof r.path !== 'string' || !r.path.startsWith('/'))) throw new Error('Invalid remote folder')
      if (target) setPath(r.path as string)
      setItems(entries as string[]); setIndex(0); setTruncated(r.truncated === true)
    } catch (e) { if (req === generation.current) setError(rpcErrorMessage(e)) }
    finally { if (req === generation.current) setLoading(false) }
  }
  useEffect(() => { void load(initialPath); return () => { generation.current++ } }, [gateway, target])
  const open = () => { const cur = items[index]; if (!cur) return; if (target) void load(`${path === '/' ? '' : path}/${cur}`); else onSelect(cur) }
  useListKeys({
    count: items.length, selected: index, onSelectIndex: setIndex, onClose: onCancel, onAccept: () => { if (!loading && !error) open() },
    onKey: k => {
      if (k.name === 'escape') return false
      if (loading) { consumeKey(k); return true }
      if (k.name === 'r') { consumeKey(k); void load(error ? attempted.current : path); return true }
      if (k.name === 'right') { consumeKey(k); if (!error) open(); return true }
      if (target && (k.name === 'backspace' || k.name === 'left')) { consumeKey(k); void load(path.replace(/\/+$/, '').replace(/\/[^/]*$/, '') || '/'); return true }
      if (target && k.name === 'space') { consumeKey(k); if (!error) onSelect(path); return true }
      return false
    },
  })
  return (
    <ListOverlay {...(truncated ? { afterList: <InfoRow color={t.color.muted}>First 1,000 folders shown; use a more specific path.</InfoRow> } : {})} beforeList={<InfoRow color={t.color.accent}>{target ? `${target} · ${path || 'Home directory'}` : '~/.ssh/config · included files'}</InfoRow>} {...(error ? { empty: <InfoRow color={t.color.error}>{error}</InfoRow> } : {})} emptyText={target ? 'No subfolders. Space selects this folder.' : 'No SSH aliases found. Esc returns to manual entry.'} extraChromeRows={truncated ? 2 : 1} getKey={v => v} items={loading || error ? [] : items} keyboardHints={target ? FOLDER_HINTS : HOST_HINTS} loading={loading} maxPanelHeight={16} maxVisible={8} renderRow={(item, i, sel) => <SelectableRow label={`${item}${target ? '/' : ''}`} onClick={() => setIndex(i)} selected={sel} t={t} />} selected={index} t={t} title={target ? 'Choose project folder' : 'Choose SSH host'} />
  )
}
