// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useKeyboard } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import type { Theme } from '../theme.js'
import { DialogFooter, DialogHeader } from './dialogChrome.js'
import { consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { Box, Text } from './primitives.js'
import { useDiscardGuard } from './settingsFormLayout.js'
type Note = { note: string; revision: number }; type NoteRes = { ok: boolean; routing_note?: Note; error?: string }
export function RoutingNoteEditor({ t, profile, model, onClose }: { t: Theme; profile: string; model: string; onClose: () => void }) {
  const gateway = useOptionalGateway(), [notes, setNotes] = useState<Note[]>([]), [field, setField] = useState(0), [reload, setReload] = useState(0), [error, setError] = useState(''), [busy, setBusy] = useState(false)
  const savedNotes = useRef<string[]>([]), input = useRef<TextareaRenderable | null>(null), pending = useRef(false), alive = useAliveRef(), discard = useDiscardGuard(), dirty = notes.map((n, i) => n.note !== savedNotes.current[i])
  useEffect(() => {
    let cancelled = false; setError(''); if (!gateway) { setError('Gateway unavailable'); return }
    void Promise.all((model ? ['', model] : ['']).map(m => gateway.rpc<NoteRes>('model.routing_note.get', { provider_profile: profile, model: m }))).then(res => {
      if (cancelled) return; const loaded = res.map(r => { if (!r?.ok || !r.routing_note) throw new Error(r?.error || 'Could not load routing notes'); return r.routing_note }); savedNotes.current = loaded.map(n => n.note); setNotes(loaded)
    }).catch(e => { if (!cancelled) setError(String(e)) })
    return () => { cancelled = true }
  }, [gateway, profile, model, reload])
  useEffect(() => { input.current?.setText(notes[field]?.note ?? '') }, [field, notes.length])
  const save = () => {
    const cur = notes[field]; if (!gateway || !cur || pending.current) return; if (cur.note.length > 2000) { setError('Notes must be at most 2000 characters.'); return }
    pending.current = true; setBusy(true); setError('')
    void gateway.rpc<NoteRes>('model.routing_note.save', { provider_profile: profile, model: field ? model : '', ...cur }).then(r => {
      if (!r?.ok || !r.routing_note) throw new Error(r?.error || 'Could not save routing note')
      const saved = { note: r.routing_note.note, revision: r.routing_note.revision }
      if (alive.current) { savedNotes.current[field] = saved.note; setNotes(p => p.map((v, i) => i === field ? saved : v)); input.current?.setText(saved.note); setError('Saved. Agents can read this preference through model discovery.') }
    }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { pending.current = false; if (alive.current) setBusy(false) })
  }
  useKeyboard(k => {
    if (k.eventType === 'release' || discard.handles(k) || !['escape', 'tab', 'f2', 'f5'].includes(k.name)) return; consumeKey(k); if (busy) return
    if (k.name === 'escape') discard.request(dirty.some(Boolean), onClose); else if (k.name === 'tab' && notes.length) setField(v => stepIndex(v, 1, notes.length, true)); else if (k.name === 'f2') save(); else if (k.name === 'f5' && !notes.length) setReload(v => v + 1)
  })
  return <Box flexDirection="column" flexGrow={1} minHeight={0}><DialogHeader t={t} title={<> Routing preferences</>} /><Text wrap="wrap">{profile} · {field ? model : 'All models in this provider profile'}</Text>{dirty.some(Boolean) ? <Text color={t.color.warn} wrap="wrap">Unsaved: {dirty.map((c, i) => c ? (i ? model : 'provider') : '').filter(Boolean).join(' · ')}</Text> : null}<Text wrap="wrap">User guidance for agent selection. These notes do not enforce limits. Blank saves remove guidance.</Text><scrollbox contentOptions={{ flexDirection: 'column' }} style={{ flexGrow: 1, minHeight: 0 }}>{notes.length ? <textarea focused={!busy} key={field} maxHeight={10} minHeight={4} onContentChange={() => { const note = input.current?.plainText ?? ''; setNotes(p => p.map((v, i) => i === field ? { ...v, note } : v)) }} ref={input} /> : <Text>{error ? 'Notes unavailable · F5 retry' : 'Loading notes…'}</Text>}{error ? <Text color={error.startsWith('Saved.') ? t.color.statusGood : t.color.warn} wrap="wrap">{error}</Text> : null}</scrollbox><DialogFooter t={t}><Text wrap="wrap">{discard.prompt || (busy ? 'Saving…' : 'Tab provider/model · F2 save selected note · Esc back')}</Text></DialogFooter></Box>
}
