// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { TextareaRenderable, ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import type { Theme } from '../theme.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { useDiscardGuard } from './settingsFormLayout.js'
import { Box, Text } from './primitives.js'
import { DialogEmpty, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { overlayPanelSize } from './overlayLayout.js'

type Preset = { id: string; name: string; description: string; manageable: boolean; broken?: string }
type Draft = { original: string; content: string }
// Drafts survive closing the editor and session switches, but never cross session identities.
const drafts = new Map<string, Draft>()
export function PresetEditor({ t, sessionId, onClose }: { t: Theme; sessionId: string; onClose: () => void }) {
  const gateway = useOptionalGateway()
  const size = overlayPanelSize(useTerminalDimensions(), { maxWidth: 120, minWidth: 32, maxHeight: 38 })
  const [rows, setRows] = useState<Preset[]>([])
  const [selected, setSelected] = useState(0)
  const [content, setContent] = useState('')
  const [guarded, setGuarded] = useState(false)
  const [editing, setEditing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [refresh, setRefresh] = useState(0)
  const input = useRef<TextareaRenderable | null>(null)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const alive = useRef(true)
  const action = useRef(false)
  const active = rows[selected]
  const canEdit = !busy && !!active?.manageable && guarded && !!content
  const canLocate = !busy && !!gateway && !!active?.manageable && !action.current
  const discard = useDiscardGuard()
  const draftKey = `${sessionId}:${active?.id ?? ''}`
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    let current = true
    if (!gateway) { setError('Connect to a daemon to inspect presets.'); return }
    setBusy(true)
    void gateway.rpc('agentPreset.list', {}).then(result => {
      if (!current) return
      if (!result?.ok || !Array.isArray(result.presets)) throw new Error(String(result?.error || 'Could not load presets'))
      const parsed = result.presets.map((value: unknown): Preset => {
        if (!value || typeof value !== 'object') throw new Error('Invalid preset')
        const row = value as Record<string, unknown>
        if (typeof row.id !== 'string' || typeof row.name !== 'string' || typeof row.description !== 'string' || typeof row.manageable !== 'boolean') throw new Error('Invalid preset')
        return { id: row.id, name: row.name, description: row.description, manageable: row.manageable, ...(typeof row.broken === 'string' ? { broken: row.broken } : {}) }
      })
      setRows(parsed); setSelected(previous => Math.min(previous, Math.max(0, parsed.length - 1)))
    }).catch(failure => { if (current) setError(String(failure)) }).finally(() => { if (current) setBusy(false) })
    return () => { current = false }
  }, [gateway, refresh])
  useEffect(() => {
    let current = true
    setContent(''); setGuarded(false); setError(''); setNotice(''); scroll.current?.scrollTo(0)
    if (!gateway || !active) return
    setBusy(true)
    void gateway.rpc('agentPreset.read', { agent_preset: active.id }).then(result => {
      if (!current) return
      if (!result?.ok || typeof result.content !== 'string') throw new Error(String(result?.error || 'Could not read composition'))
      setContent(result.content); setGuarded(result.guarded_write === true)
    }).catch(failure => { if (current) setError(String(failure)) }).finally(() => { if (current) setBusy(false) })
    return () => { current = false }
  }, [gateway, active?.id, refresh])
  const edit = () => {
    if (!canEdit) return
    if (!drafts.has(draftKey)) drafts.set(draftKey, { original: content, content })
    setEditing(true); setError(''); setNotice('')
  }
  const save = async () => {
    const draft = drafts.get(draftKey)
    if (!gateway || !active || !draft || action.current) return
    action.current = true; setBusy(true); setError('')
    draft.content = input.current?.plainText ?? draft.content
    try {
      const result = await gateway.rpc('agentPreset.write', { agent_preset: active.id, content: draft.content, expected_content: draft.original })
      if (!result?.ok) throw new Error(String(result?.error || 'Could not save composition'))
      drafts.delete(draftKey)
      if (alive.current) { setContent(draft.content); setEditing(false); setNotice('Composition saved. Existing conversations keep their selected preset.'); setRefresh(value => value + 1) }
    } catch (failure) { if (alive.current) setError(String(failure)) }
    finally { action.current = false; if (alive.current) setBusy(false) }
  }
  const locate = async () => {
    if (!canLocate) return
    action.current = true; setBusy(true); setError('')
    try {
      const result = await gateway.rpc('agentPreset.openDocument', { agent_preset: active.id })
      if (!result?.ok || typeof result.path !== 'string') throw new Error(String(result?.error || 'Document location unavailable'))
      if (alive.current) setNotice(`Document folder: ${result.path}`)
    } catch (failure) { if (alive.current) setError(String(failure)) }
    finally { action.current = false; if (alive.current) setBusy(false) }
  }
  useKeyboard(key => {
    if (key.eventType === 'release' || discard.handles(key)) return
    if (editing) {
      if (key.name === 'escape' || (key.ctrl && key.name === 'd')) { key.preventDefault(); key.stopPropagation(); if (!busy) { const draft = drafts.get(draftKey); discard.request(!!draft && (input.current?.plainText ?? draft.content) !== draft.original, () => { drafts.delete(draftKey); setContent(''); setEditing(false); setRefresh(value => value + 1) }) } }
      else if (key.ctrl && key.name === 's') { key.preventDefault(); key.stopPropagation(); void save() }
      return
    }
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') { onClose(); return }
    if (busy) return
    if (key.name === 'up' || key.name === 'down') setSelected(value => Math.max(0, Math.min(rows.length - 1, value + (key.name === 'up' ? -1 : 1))))
    else if (key.name === 'e' || isAcceptKey(key)) edit()
    else if (key.name === 'o') void locate()
    else if (key.name === 'r') setRefresh(value => value + 1)
    else if (isPageUpKey(key) || isPageDownKey(key)) scroll.current?.scrollBy(isPageUpKey(key) ? -8 : 8)
    else if (key.name === 'home') scroll.current?.scrollTo(0)
    else if (key.name === 'end') scroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
  })
  const wide = size.width >= 90
  const count = Math.max(1, wide ? size.height - 12 : 3)
  const start = Math.max(0, selected - count + 1)
  const keyboardHints: KeyboardHint[] = editing
    ? [{ key: 'Ctrl+S', label: 'save' }, { key: 'Esc', label: 'back' }]
    : [
        { key: '↑/↓', label: 'select' },
        ...(canEdit ? [{ key: 'E', label: 'edit' }] : []),
        ...(canLocate ? [{ key: 'O', label: 'folder' }] : []),
        { key: 'R', label: 'reload' },
        { key: PAGE_KEY_HINT.replace(' page', ''), label: 'composition' },
        { key: 'Esc', label: 'close' }
      ]
  return (
    <FullScreenCanvasShell
      footer={discard.prompt || busy ? <Text color={discard.prompt ? t.color.warn : t.ds.secondary} wrap="wrap">{discard.prompt || 'Loading / saving…'}</Text> : undefined}
      keyboardHints={discard.prompt || busy ? undefined : keyboardHints}
      subtitle="Complete preset instructions, tools and configuration."
      t={t}
      title={editing ? `Edit composition · ${active?.id}` : 'Agent compositions'}
      titleMeta={rows.length ? `${selected + 1}/${rows.length}` : undefined}
    >
      {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
      {notice ? <Text color={t.color.accent} wrap="wrap">{notice}</Text> : null}
      {editing ? <textarea key={draftKey} ref={input} initialValue={drafts.get(draftKey)?.content ?? content} onContentChange={() => { const draft = drafts.get(draftKey); if (draft && input.current) draft.content = input.current.plainText }} focused={!busy} flexGrow={1} minHeight={1} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} /> : !rows.length ? <DialogEmpty t={t} title={busy ? 'Loading compositions…' : 'No compositions available.'} description="Press R to reload." symbol="≡" /> : <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} minHeight={0}>
        <Box width={wide ? 30 : '100%'} flexDirection="column" flexShrink={0} paddingRight={wide ? 2 : 0}>
          {rows.slice(start, start + count).map((row, i) => <Box key={row.id} onMouseDown={() => { if (!busy) setSelected(start + i) }}><Text bold={selected === start + i} color={selected === start + i ? t.ds.strong : t.color.text} wrap="truncate-end">{selected === start + i ? '> ' : '  '}{row.name}{row.broken ? ' !' : ''}</Text></Box>)}
        </Box>
        <Box
          {...(wide ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 2 } : { borderColor: t.ds.divider, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 })}
          flexDirection="column"
          flexGrow={1}
          minHeight={0}
          minWidth={0}
        >
          <scrollbox ref={scroll} style={{ flexGrow: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
            <Text color={t.color.accent} bold wrap="wrap">{active?.id}</Text>
            <Text color={t.ds.secondary} wrap="wrap">{active?.description}</Text>
            {active?.broken ? <Text color={t.color.warn} wrap="wrap">{active.broken}</Text> : null}
            <Text color={t.ds.secondary} wrap="wrap">{active?.manageable ? guarded ? 'User composition' : 'Read only: this daemon lacks guarded writes.' : `Shipped preset · copy with /preset copy ${active?.id} my-agent to edit.`}</Text>
            <Text color={t.color.text} wrap="wrap">{content || (busy ? 'Loading composition…' : '')}</Text>
          </scrollbox>
        </Box>
      </Box>}
    </FullScreenCanvasShell>
  )
}
