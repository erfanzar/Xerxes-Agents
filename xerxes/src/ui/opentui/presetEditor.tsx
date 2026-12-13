// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { SelectableRow, SplitPane, StatusMessage, consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Text } from './primitives.js'
import { useDiscardGuard } from './settingsFormLayout.js'
type Preset = { id: string; name: string; description: string; manageable: boolean; broken?: string }
const drafts = new Map<string, { original: string; content: string }>()
export function PresetEditor({ t, sessionId, onClose }: { t: Theme; sessionId: string; onClose: () => void }) {
  const gateway = useOptionalGateway(), size = overlayPanelSize(useTerminalDimensions(), { maxWidth: 120, minWidth: 32, maxHeight: 38 })
  const [rows, setRows] = useState<Preset[]>([]), [selected, setSelected] = useState(0), [content, setContent] = useState(''), [guarded, setGuarded] = useState(false)
  const [editing, setEditing] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState(''), [refresh, setRefresh] = useState(0)
  const input = useRef<TextareaRenderable | null>(null), scroll = useRef<ScrollBoxRenderable | null>(null), alive = useAliveRef(), action = useRef(false), discard = useDiscardGuard()
  const active = rows[selected], canEdit = !busy && !!active?.manageable && guarded && !!content, canLocate = !busy && !!gateway && !!active?.manageable && !action.current, draftKey = `${sessionId}:${active?.id ?? ''}`
  useEffect(() => {
    let cur = true; if (!gateway) { setError('Connect to a daemon to inspect presets.'); return }; setBusy(true)
    void gateway.rpc('agentPreset.list', {}).then(r => {
      if (!cur) return; if (!r?.ok || !Array.isArray(r.presets)) throw new Error(String(r?.error || 'Could not load presets'))
      const parsed = r.presets.map((v: unknown): Preset => { const o = v && typeof v === 'object' ? v as Record<string, unknown> : null; if (!o || typeof o.id !== 'string' || typeof o.name !== 'string' || typeof o.description !== 'string' || typeof o.manageable !== 'boolean') throw new Error('Invalid preset'); return { id: o.id, name: o.name, description: o.description, manageable: o.manageable, ...(typeof o.broken === 'string' ? { broken: o.broken } : {}) } })
      setRows(parsed); setSelected(p => Math.min(p, Math.max(0, parsed.length - 1)))
    }).catch(e => { if (cur) setError(String(e)) }).finally(() => { if (cur) setBusy(false) })
    return () => { cur = false }
  }, [gateway, refresh])
  useEffect(() => {
    let cur = true; setContent(''); setGuarded(false); setError(''); setNotice(''); scroll.current?.scrollTo(0); if (!gateway || !active) return; setBusy(true)
    void gateway.rpc('agentPreset.read', { agent_preset: active.id }).then(r => { if (!cur) return; if (!r?.ok || typeof r.content !== 'string') throw new Error(String(r?.error || 'Could not read composition')); setContent(r.content); setGuarded(r.guarded_write === true) }).catch(e => { if (cur) setError(String(e)) }).finally(() => { if (cur) setBusy(false) })
    return () => { cur = false }
  }, [gateway, active?.id, refresh])
  const runOp = async (fn: () => Promise<void>) => {
    if (action.current) return; action.current = true; setBusy(true); setError('')
    try { await fn() } catch (e) { if (alive.current) setError(String(e)) } finally { action.current = false; if (alive.current) setBusy(false) }
  }
  const edit = () => { if (!canEdit) return; if (!drafts.has(draftKey)) drafts.set(draftKey, { original: content, content }); setEditing(true); setError(''); setNotice('') }
  const save = () => runOp(async () => {
    const d = drafts.get(draftKey); if (!gateway || !active || !d) return; d.content = input.current?.plainText ?? d.content
    const r = await gateway.rpc('agentPreset.write', { agent_preset: active.id, content: d.content, expected_content: d.original })
    if (!r?.ok) throw new Error(String(r?.error || 'Could not save composition'))
    drafts.delete(draftKey); if (alive.current) { setContent(d.content); setEditing(false); setNotice('Composition saved. Existing conversations keep their selected preset.'); setRefresh(v => v + 1) }
  })
  const locate = () => canLocate ? runOp(async () => {
    const r = await gateway!.rpc('agentPreset.openDocument', { agent_preset: active!.id })
    if (!r?.ok || typeof r.path !== 'string') throw new Error(String(r?.error || 'Document location unavailable'))
    if (alive.current) setNotice(`Document folder: ${r.path}`)
  }) : undefined
  useKeyboard(k => {
    if (k.eventType === 'release' || discard.handles(k)) return
    if (editing) {
      if (k.name === 'escape' || (k.ctrl && k.name === 'd')) { consumeKey(k); if (!busy) { const d = drafts.get(draftKey); discard.request(!!d && (input.current?.plainText ?? d.content) !== d.original, () => { drafts.delete(draftKey); setContent(''); setEditing(false); setRefresh(v => v + 1) }) } }
      else if (k.ctrl && k.name === 's') { consumeKey(k); void save() }
      return
    }
    consumeKey(k); if (k.name === 'escape') { onClose(); return }; if (busy) return
    if (k.name === 'up' || k.name === 'down') setSelected(v => stepIndex(v, k.name === 'up' ? -1 : 1, rows.length))
    else if (k.name === 'e' || isAcceptKey(k)) edit(); else if (k.name === 'o') void locate(); else if (k.name === 'r') setRefresh(v => v + 1)
    else if (isPageUpKey(k) || isPageDownKey(k)) scroll.current?.scrollBy(isPageUpKey(k) ? -8 : 8)
    else if (k.name === 'home' || k.name === 'end') scroll.current?.scrollTo(k.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
  })
  const wide = size.width >= 90, count = Math.max(1, wide ? size.height - 12 : 3), start = Math.max(0, selected - count + 1)
  const hints: KeyboardHint[] = editing ? [{ key: 'Ctrl+S', label: 'save' }, { key: 'Esc', label: 'back' }] : [{ key: '↑/↓', label: 'select' }, ...(canEdit ? [{ key: 'E', label: 'edit' }] : []), ...(canLocate ? [{ key: 'O', label: 'folder' }] : []), { key: 'R', label: 'reload' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'composition' }, { key: 'Esc', label: 'close' }]
  return (
    <FullScreenCanvasShell {...(discard.prompt || busy ? { footer: <Text color={discard.prompt ? t.color.warn : t.ds.secondary} wrap="wrap">{discard.prompt || 'Loading / saving…'}</Text> } : { keyboardHints: hints })} subtitle="Complete preset instructions, tools and configuration." t={t} title={editing ? `Edit composition · ${active?.id}` : 'Agent compositions'} {...(rows.length ? { titleMeta: `${selected + 1}/${rows.length}` } : {})}>
      <StatusMessage t={t} text={error} tone="warn" />{notice ? <Text color={t.color.accent} wrap="wrap">{notice}</Text> : null}
      {editing ? <textarea flexGrow={1} focused={!busy} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} initialValue={drafts.get(draftKey)?.content ?? content} key={draftKey} minHeight={1} onContentChange={() => { const d = drafts.get(draftKey); if (d && input.current) d.content = input.current.plainText }} ref={input} />
        : !rows.length ? <DialogEmpty description="Press R to reload." symbol="≡" t={t} title={busy ? 'Loading compositions…' : 'No compositions available.'} />
        : <SplitPane left={<>{rows.slice(start, start + count).map((r, i) => <SelectableRow key={r.id} label={`${r.name}${r.broken ? ' !' : ''}`} onClick={() => { if (!busy) setSelected(start + i) }} padX={0} selected={selected === start + i} t={t} />)}</>} leftHeight={Math.min(count, rows.length)} leftWidth={30} right={<scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, minHeight: 0 }}><Text bold color={t.color.accent} wrap="wrap">{active?.id}</Text><Text color={t.ds.secondary} wrap="wrap">{active?.description}</Text>{active?.broken ? <Text color={t.color.warn} wrap="wrap">{active.broken}</Text> : null}<Text color={t.ds.secondary} wrap="wrap">{active?.manageable ? (guarded ? 'User composition' : 'Read only: this daemon lacks guarded writes.') : `Shipped preset · copy with /preset copy ${active?.id} my-agent to edit.`}</Text><Text color={t.color.text} wrap="wrap">{content || (busy ? 'Loading composition…' : '')}</Text></scrollbox>} t={t} wide={wide} />}
    </FullScreenCanvasShell>
  )
}
