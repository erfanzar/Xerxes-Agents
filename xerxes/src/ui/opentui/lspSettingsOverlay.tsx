// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import type { Theme } from '../theme.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPlainLetter, useDiscardGuard } from './settingsFormLayout.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { DialogEmpty, FullScreenCanvasShell, SettingRow, type KeyboardHint } from './dialogChrome.js'

interface Server { name: string; enabled: boolean; languageId: string; extensions: string[]; timeoutMs: number; configuredFields: string[] }
interface Settings { ok: boolean; revision: string; servers: Server[]; source?: string; error?: string }
const fields = ['enabled', 'languageId', 'extensions', 'command', 'args', 'timeoutMs', 'env'] as const
const labels = ['Enabled', 'Language ID', 'File suffixes (JSON array)', 'Command', 'Arguments (JSON array)', 'Timeout (milliseconds)', 'Environment (JSON object)']
export function LspSettingsOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  const size = overlayPanelSize(useTerminalDimensions(), { maxWidth: 108, minWidth: 32, maxHeight: 36 })
  const compact = size.width < 60 || size.height < 24
  const [settings, setSettings] = useState<Settings | null>(null)
  const [selected, setSelected] = useState(0)
  const [field, setField] = useState(0)
  const [draft, setDraft] = useState<Record<string, unknown>>({})
  const [editing, setEditing] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [creating, setCreating] = useState(false)
  const [naming, setNaming] = useState(false)
  const [newName, setNewName] = useState('')
  const [message, setMessage] = useState('Loading…')
  const [messageTone, setMessageTone] = useState<'info' | 'ok' | 'warn' | 'error'>('info')
  const [busy, setBusy] = useState(false)
  const fieldScroll = useRef<ScrollBoxRenderable | null>(null)
  useEffect(() => {
    const timer = setTimeout(() => fieldScroll.current?.scrollChildIntoView(editing ? 'server-edit' : 'server-field-' + field), 0)
    return () => clearTimeout(timer)
  }, [field, editing, selected])
  const input = useRef<TextareaRenderable | null>(null)
  const alive = useRef(true), pending = useRef(false)
  const server: Server | undefined = creating ? { name: newName, enabled: true, languageId: '', extensions: [], timeoutMs: 30000, configuredFields: [] } : settings?.servers[selected]
  const key = fields[field]!
  const discard = useDiscardGuard()
  const [stagedByChord, setStagedByChord] = useState(false)
  const multiline = !naming && ['args', 'extensions', 'env'].includes(key)
  const load = async () => {
    if (!gateway || pending.current) return
    pending.current = true; setBusy(true)
    try {
      const result = await gateway.rpc<Settings>('lsp.settings.get', {})
      if (!result?.ok) throw new Error(result?.error || 'Could not load LSP settings')
      if (alive.current) { setSettings(result); setSelected(0); setDraft({}); setCreating(false); setRemoving(false); setNaming(false); setEditing(false); setMessage(''); setMessageTone('info') }
    } catch (error) { if (alive.current) { setMessage(String(error)); setMessageTone('error') } }
    finally { pending.current = false; if (alive.current) setBusy(false) }
  }
  useEffect(() => { alive.current = true; if (gateway) void load(); else { setMessage('LSP gateway unavailable'); setMessageTone('error') }; return () => { alive.current = false } }, [gateway])
  const acceptInput = () => {
    const value = input.current?.plainText ?? ''
    if (naming) {
      if (!value.trim() || settings?.servers.some(server => server.name === value.trim())) { setMessage('Enter a unique server name'); setMessageTone('error'); return }
      setNewName(value.trim()); setCreating(true); setNaming(false); setEditing(false); setDraft({}); setField(1); setMessage('Enter language ID, file suffixes and command. Ctrl+S saves and applies.'); setMessageTone('info'); return
    }
    try {
      let parsed: unknown = value
      if (value === '') { setDraft(current => { const next = { ...current }; delete next[key]; return next }); setEditing(false); return }
      if (['args', 'env', 'extensions'].includes(key)) parsed = JSON.parse(value)
      if ((key === 'extensions' || key === 'args') && (!Array.isArray(parsed) || !parsed.every(x => typeof x === 'string'))) throw new Error()
      if (key === 'env' && (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || !Object.values(parsed).every(x => typeof x === 'string'))) throw new Error()
      if (key === 'timeoutMs') { parsed = Number(value); if (typeof parsed !== 'number' || !Number.isSafeInteger(parsed) || parsed <= 0) throw new Error() }
      setDraft(current => ({ ...current, [key]: parsed })); setEditing(false); setMessage('Draft updated'); setMessageTone('info')
    } catch { setMessage(key === 'timeoutMs' ? 'Timeout must be a positive whole number of milliseconds.' : `${labels[field]}: enter ${key === 'env' ? 'an object with string values' : 'an array of strings'}.`); setMessageTone('error') }
  }
  const save = async (remove = false) => {
    if (!gateway || !settings || !server || pending.current || editing || (!remove && !Object.keys(draft).length)) return
    pending.current = true; setBusy(true); setRemoving(false); setMessage('Applying settings…'); setMessageTone('info')
    try {
      const result = await gateway.rpc<Settings & { warnings?: string[] }>('lsp.settings.save', { name: server.name, revision: settings.revision, action: remove ? 'remove' : creating ? 'create' : 'update', ...(!remove ? { changes: draft } : {}) })
      if (!result?.ok) throw new Error(result?.error || 'Could not save LSP settings')
      if (alive.current) {
        setSettings(result); setSelected(Math.max(0, result.servers.findIndex(row => row.name === server.name))); setCreating(false)
        setDraft({}); setMessage(result.warnings?.length ? result.warnings.join(' · ') : 'Saved. Settings applied; tools refreshed.'); setMessageTone(result.warnings?.length ? 'info' : 'ok')
      }
    } catch (error) { if (alive.current) { setMessage(`${String(error)} · Draft kept. F5 reload discards it.`); setMessageTone('error') } }
    finally { pending.current = false; if (alive.current) setBusy(false) }
  }
  const beginNew = () => {
    if (pending.current) return
    if (!settings || Object.keys(draft).length || creating) { setMessage('Save or reload the current draft first.'); setMessageTone('info'); return }
      setNaming(true); setEditing(true); setMessage('Name the new LSP server'); setMessageTone('info'); return
  }
  useKeyboard(event => {
    if (event.eventType === 'release') return
    if (discard.handles(event)) return
    if (removing) {
      event.preventDefault(); event.stopPropagation()
      if (pending.current) return
      if (isPlainLetter(event, 'y')) void save(true)
      else if (event.name === 'n' || event.name === 'escape') { setRemoving(false); setMessage(''); setMessageTone('info') }
      return
    }
    if (editing && event.name !== 'escape' && !(event.ctrl && event.name === 's') && !(isAcceptKey(event) && !multiline)) return
    if (!isAcceptKey(event) && !['escape', 'tab', 'up', 'down', 'f2', 'f4', 'f5', 'f6', 's', 'delete'].includes(event.name)) return
    if (event.name === 's' && !event.ctrl) return
    event.preventDefault(); event.stopPropagation()
    if (pending.current) return
    if (event.name !== 's') setStagedByChord(false)
    if (event.name === 'escape' && editing) { setEditing(false); setNaming(false); return }
    if (event.name === 'f5' || event.name === 'escape') { discard.request(creating || Object.keys(draft).length > 0, event.name === 'f5' ? load : () => patchOverlayState({ lspSettings: false })); return }
    if (event.name === 'f2') { beginNew(); return }
    if (editing) { if (event.name === 's') setStagedByChord(true); acceptInput(); return }
    if (!server) return
    if (event.name === 'f4') { if (creating || Object.keys(draft).length) { setMessage('Save or reload the draft first.'); setMessageTone('info') } else { setRemoving(true); setMessage('Remove this server from user settings? Y confirms · N cancels'); setMessageTone('warn') } return }
    if (event.name === 's' || event.name === 'f6') { if (!stagedByChord || event.name === 'f6') void save(); return }
    if (event.name === 'tab') { setField(value => (value + (event.shift ? fields.length - 1 : 1)) % fields.length); return }
    if (event.name === 'up' || event.name === 'down') {
      if (Object.keys(draft).length || creating) { setMessage('Save this draft or press F5 to discard it before switching servers.'); setMessageTone('info'); return }
      setSelected(value => (value + (event.name === 'up' ? settings!.servers.length - 1 : 1)) % settings!.servers.length); return
    }
    if (event.name === 'delete') { if (!['args', 'env', 'timeoutMs'].includes(key)) { setMessage('This field is required; edit its value.'); setMessageTone('error'); return } setDraft(value => ({ ...value, [key]: null })); setMessage('Field will be removed on save'); setMessageTone('info'); return }
    if (key === 'enabled') setDraft(value => ({ ...value, enabled: !(typeof value.enabled === 'boolean' ? value.enabled : server.enabled) }))
    else setEditing(true)
  })
  const keyboardHints: KeyboardHint[] = !server && !editing
    ? [{ key: 'F2', label: 'add server' }, { key: 'F5', label: 'reload' }, { key: 'Esc', label: 'close' }]
    : removing
      ? [{ key: 'Y', label: 'remove server' }, { key: 'N/Esc', label: 'back' }]
      : editing
        ? [{ key: multiline ? 'Ctrl+S' : 'Enter', label: 'stage' }, { key: 'Esc', label: 'back' }]
        : [
            ...(compact ? [] : [{ key: '↑/↓', label: 'server' }, { key: 'F2', label: 'new' }, { key: 'F4', label: 'remove' }]),
            { key: 'Tab', label: 'field' },
            { key: 'Enter', label: 'edit' },
            { key: stagedByChord ? 'F6' : 'Ctrl+S', label: 'save' },
            { key: 'F5', label: 'reload' },
            { key: 'Esc', label: 'close' }
          ]
  return (
    <FullScreenCanvasShell
      footer={discard.prompt || busy ? <Text wrap="wrap" color={discard.prompt ? t.color.warn : t.ds.secondary}>{discard.prompt || 'Saving/loading… Please wait.'}</Text> : undefined}
      keyboardHints={discard.prompt || busy ? undefined : keyboardHints}
      subtitle="Language intelligence for your project."
      t={t}
      title="Configuration · LSP servers"
      titleMeta={settings ? `${settings.servers.length} configured` : undefined}
    >
      {server || editing ? <Text wrap="wrap">{naming ? 'New server · enter name' : server ? `${creating ? 'New' : `${selected + 1}/${settings!.servers.length}`} · ${server.name}` : 'User settings'}</Text> : null}
      {!server && !editing ? <DialogEmpty t={t} title="No LSP servers configured" description="Add a language server for diagnostics and navigation." action="F2  Add server" onAction={beginNew} /> : <scrollbox ref={fieldScroll} style={{ flexGrow: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
        {!compact ? <Text wrap="wrap" color={t.ds.secondary}>Existing launch and credential values stay hidden. Blank input keeps the saved value. Delete removes optional fields.</Text> : null}
        {server ? fields.map((name, index) => compact && index !== field ? null : <Box key={name} id={`server-field-${index}`} flexDirection="column" flexShrink={0}><SettingRow t={t} label={labels[index]!} selected={field === index}>
          {name in draft ? draft[name] === null ? '(remove)' : ['enabled', 'languageId', 'extensions', 'timeoutMs'].includes(name) ? String(draft[name]) : '(replacement entered)' : name === 'enabled' ? String(server.enabled) : name === 'languageId' ? server.languageId : name === 'extensions' ? server.extensions.join(', ') : name === 'timeoutMs' ? String(server.timeoutMs) : '(keep saved value)'}
        </SettingRow>{editing && !naming && index === field ? <Box borderStyle="round" borderColor={t.color.accent} paddingX={1} flexShrink={0}><textarea id="server-edit" key={`${selected}-${field}`} ref={input} focused minHeight={2} maxHeight={5} focusedBackgroundColor={t.ds.selected} focusedTextColor={t.color.text} placeholder={`Enter ${labels[index]!.toLowerCase()}…`} placeholderColor={t.color.muted} /></Box> : null}</Box>) : null}
        {editing && naming ? <Box borderStyle="round" borderColor={t.color.accent} paddingX={1} flexShrink={0}><textarea id="server-edit" key={`${naming}-${selected}-${field}`} ref={input} focused minHeight={2} maxHeight={5} focusedBackgroundColor={t.ds.selected} focusedTextColor={t.color.text} placeholder="Enter a unique server name…" placeholderColor={t.color.muted} /></Box> : null}
      </scrollbox>}
      {message ? <Text wrap="wrap" color={messageTone === 'error' ? t.color.error : messageTone === 'ok' ? t.color.ok : messageTone === 'warn' ? t.color.warn : t.ds.secondary}>{message}</Text> : null}
    </FullScreenCanvasShell>
  )
}
