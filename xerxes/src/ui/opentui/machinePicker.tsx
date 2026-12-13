// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useGateway } from '../app/gatewayContext.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { connectRemoteMachine, parseRemoteMachine, reconnectRemoteMachine, type RemoteMachine } from '../lib/machineHandoff.js'
import { prepareRemoteTask, type RemoteTaskDecision, type RemoteTaskReview } from '../lib/remoteTaskSetup.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import type { Theme } from '../theme.js'
import { MachineBrowser } from './machineBrowser.js'
import { MachineSetupReview } from './machineSetupReview.js'
import { consumeKey, StatusMessage, stepIndex, useAliveRef } from './overlayKit.js'
import { windowItems } from './overlayLayout.js'
import { InfoRow, ModalShell, type KeyboardHint } from './pickerChrome.js'
import { RemoteProviderReview } from './remoteProviderReview.js'

export interface MachinePickerProps { t: Theme; onCancel: () => void; connect?: typeof connectRemoteMachine; initialAlias?: string }
const FIELDS = [['Workspace name', 'e.g. training-server'], ['SSH host', 'e.g. me@gpu-host or an SSH alias'], ['Project folder', 'e.g. /home/me/projects/my-app']] as const
const quoteArg = (v: string) => { if (v.includes('"') && v.includes("'")) throw new Error('Use a path without mixed quote characters'); const d = v.includes('"') ? "'" : '"'; return d + v + d }
export function MachinePicker({ t, onCancel, connect = connectRemoteMachine, initialAlias }: MachinePickerProps) {
  const gateway = useGateway(), { height, width } = useTerminalDimensions()
  const [list, setList] = useState<{ items: RemoteMachine[]; loading: boolean; error: string }>({ items: [], loading: true, error: '' })
  const [status, setStatus] = useState({ busy: false, error: '', notice: '' }), [form, setForm] = useState({ open: false, field: 0, draft: ['', '', ''] })
  const [index, setIndex] = useState(0), [request, setRequest] = useState(0), [browser, setBrowser] = useState<'hosts' | 'folders' | null>(null), [review, setReview] = useState<RemoteMachine | null>(null)
  const [providerReview, setProviderReview] = useState<{ value: RemoteTaskReview; choose: (d: RemoteTaskDecision) => void; cancel: () => void } | null>(null)
  const input = useRef<TextareaRenderable | null>(null), alive = useAliveRef(), sessions = useRef(new Map<string, string>()), controller = useRef<AbortController | null>(null)
  useEffect(() => {
    let cancelled = false; setList(s => ({ ...s, loading: true, error: '' }))
    void gateway.rpc('slash.exec', { command: 'machine list' }).then(raw => {
      if (cancelled) return
      const res = asRpcResult(raw); if (!res?.ok || !Array.isArray(res.machines)) throw new Error(res?.error ?? 'Invalid machine list response')
      const saved = res.machines.map(parseRemoteMachine); setList({ items: saved, loading: false, error: '' })
      if (!initialAlias) return
      const sel = saved.findIndex(m => m.alias === initialAlias)
      if (sel < 0) setStatus(s => ({ ...s, error: 'Saved workspace no longer exists. Choose another workspace.' })); else { setIndex(sel); setReview(saved[sel]!) }
    }).catch(e => { if (!cancelled) setList(s => ({ ...s, loading: false, error: rpcErrorMessage(e) })) })
    return () => { cancelled = true; controller.current?.abort() }
  }, [gateway, initialAlias, request])
  const open = async () => {
    if (!review || status.busy || list.loading || controller.current) return
    setStatus({ busy: true, error: '', notice: '' }); const ctrl = new AbortController(); controller.current = ctrl
    try {
      const res = asRpcResult(await gateway.rpc('slash.exec', { command: `machine connect ${review.alias}` }))
      if (!alive.current || ctrl.signal.aborted) return
      if (!res?.ok) throw new Error(res?.error ?? 'Could not connect to machine')
      const m = parseRemoteMachine(res.machine), key = JSON.stringify([m.target, m.workspacePath])
      if (m.target !== review.target || m.workspacePath !== review.workspacePath) throw new Error('Saved destination changed. Close and reopen /machine to review the current destination before connecting.')
      await reconnectRemoteMachine(m, {
        signal: ctrl.signal, resumeSessionId: sessions.current.get(key), onSessionId: id => sessions.current.set(key, id), onProgress: notice => { if (alive.current) setStatus(s => ({ ...s, notice })) },
        prepare: remote => prepareRemoteTask(remote, (method, p) => gateway.rpc(method, p), (value, sig) => new Promise((resolve, reject) => {
          const abort = () => { if (alive.current) setProviderReview(null); reject(new Error('Remote setup cancelled')) }
          if (sig.aborted || !alive.current) { abort(); return }
          sig.addEventListener('abort', abort, { once: true }); setProviderReview({ value, choose: d => { sig.removeEventListener('abort', abort); setProviderReview(null); resolve(d) }, cancel: () => ctrl.abort() })
        }))
      }, connect)
      if (alive.current && !ctrl.signal.aborted) setStatus(s => ({ ...s, notice: 'Remote session closed. You are back in your local workspace.' }))
    } catch (e) { if (alive.current && !ctrl.signal.aborted) setStatus(s => ({ ...s, notice: '', error: rpcErrorMessage(e) })) } finally { controller.current = null; if (alive.current) setStatus(s => ({ ...s, busy: false })) }
  }
  const add = () => { setForm({ open: true, field: 0, draft: ['', '', ''] }); setStatus(s => ({ ...s, error: '', notice: '' })) }
  const inspect = () => { const sel = list.items[index]; if (sel && !status.busy) { setReview(sel); setStatus(s => ({ ...s, error: '', notice: '' })) } }
  const capture = () => form.draft.map((v, i) => (i === form.field ? input.current?.plainText ?? v : v))
  const save = async () => {
    if (status.busy) return
    const values = capture(); setForm(f => ({ ...f, draft: values })); setStatus(s => ({ ...s, busy: true, error: '' }))
    try {
      const res = asRpcResult(await gateway.rpc('slash.exec', { command: `machine add ${values.map(quoteArg).join(' ')}` }))
      if (!alive.current) return
      if (!res?.ok || !Array.isArray(res.machines)) throw new Error(res?.error ?? 'Could not save workspace')
      const saved = res.machines.map(parseRemoteMachine)
      setList({ items: saved, loading: false, error: '' }); setIndex(Math.max(0, saved.findIndex(m => m.alias === values[0]))); setForm(f => ({ ...f, open: false })); setStatus({ busy: false, error: '', notice: 'Workspace saved. Press Enter to review setup.' })
    } catch (e) { if (alive.current) setStatus(s => ({ ...s, busy: false, error: rpcErrorMessage(e) })) }
  }
  useKeyboard(key => {
    if (browser || review || providerReview) return
    if (isAcceptKey(key) || ['escape', 'up', 'down', 'tab'].includes(key.name) || (!form.open && ['n', 'r'].includes(key.name))) consumeKey(key)
    if (key.name === 'escape') { if (form.open) { if (!status.busy) { setForm(f => ({ ...f, open: false })); setStatus(s => ({ ...s, error: '' })) } } else { controller.current?.abort(); onCancel() }; return }
    if (status.busy || list.loading) return
    if (list.error) { if (key.name === 'r') setRequest(v => v + 1); return }
    if (form.open) {
      if (key.name === 'f2' && form.field > 0) { consumeKey(key); const v = capture(); setForm(f => ({ ...f, draft: v })); if (form.field === 2 && !v[1]?.trim()) setStatus(s => ({ ...s, error: 'Choose an SSH host first' })); else { setStatus(s => ({ ...s, error: '' })); setBrowser(form.field === 1 ? 'hosts' : 'folders') } }
      else if (key.name === 'tab' || key.name === 'up' || key.name === 'down') setForm(f => ({ ...f, draft: capture(), field: stepIndex(f.field, key.shift || key.name === 'up' ? -1 : 1, 3, true) }))
      else if (isAcceptKey(key)) void save()
    } else if (key.name === 'n') add(); else if (key.name === 'r') inspect(); else if (key.name === 'up' || key.name === 'down') setIndex(o => stepIndex(o, key.name === 'up' ? -1 : 1, list.items.length)); else if (isAcceptKey(key)) { if (!list.items.length) add(); else inspect() }
  })
  if (providerReview) return <RemoteProviderReview onCancel={providerReview.cancel} onChoose={providerReview.choose} t={t} value={providerReview.value} />
  if (browser) return <MachineBrowser initialPath={browser === 'folders' ? form.draft[2] : ''} onCancel={() => setBrowser(null)} onSelect={v => { setForm(f => ({ ...f, draft: f.draft.map((x, i) => (i === (browser === 'hosts' ? 1 : 2) ? v : x)) })); setBrowser(null) }} t={t} target={browser === 'folders' ? form.draft[1] : undefined} />
  if (review) return <MachineSetupReview busy={status.busy} error={status.error} machine={review} notice={status.notice} onBack={() => { controller.current?.abort(); setReview(null); setStatus(s => ({ ...s, error: '', notice: '' })) }} onConnect={() => void open()} t={t} />
  const compact = height < 25 || width < 65, drawerCap = Math.max(6, Math.min(height, 16)), win = windowItems(list.items, index, Math.max(1, Math.min(3, Math.floor((drawerCap - 6) / 2))))
  const hints: KeyboardHint[] = list.error ? [{ key: 'R', label: 'retry' }, { key: 'Esc', label: 'close' }] : list.loading ? [{ key: 'Esc', label: 'close' }] : status.busy ? (form.open ? [{ key: '', label: 'Saving…' }] : [{ key: '', label: 'Connecting…' }, { key: 'Esc', label: 'close' }]) : form.open ? [{ key: 'Tab', label: 'next' }, { key: 'Enter', label: 'save' }, { key: 'Esc', label: 'back' }] : list.items.length ? [{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: 'review' }, { key: 'N', label: 'add' }, { key: 'Esc', label: 'close' }] : [{ key: 'Enter', label: 'add workspace' }, { key: 'Esc', label: 'close' }]
  return (
    <ModalShell headerRight={<text fg={t.color.muted} flexShrink={0}>{form.open ? 'SSH' : `${list.items.length} saved`}</text>} height={height} keyboardHints={hints} panelHeight={drawerCap} panelWidth={Math.min(88, Math.max(1, width - 4))} t={t} title={form.open ? 'Add workspace' : 'Remote workspaces'} width={width}>
      <box flexDirection="column" flexShrink={1} minHeight={0} paddingLeft={1} paddingRight={1}>
        <text fg={t.color.muted} flexShrink={0} truncate wrapMode="none">Your projects, on any machine.</text>{list.loading ? <InfoRow color={t.color.muted}>Loading saved machines…</InfoRow> : null}
        {form.open ? <box flexDirection="column" flexShrink={1} minHeight={0}>{FIELDS.map(([label, ex], i) => <box flexDirection="column" flexShrink={0} key={label} paddingLeft={1} paddingRight={1}><text fg={form.field === i ? t.color.accent : t.color.muted} flexShrink={0}>{`${form.field === i ? '> ' : '  '}${i + 1}  ${label}${i > 0 ? ' · F2 browse' : ''}`}</text>{form.field === i ? <textarea focused={!status.busy} focusedTextColor={t.color.text} height={1} initialValue={form.draft[i]} key={form.field} maxHeight={1} minHeight={1} placeholder={ex} ref={input} /> : <text fg={form.draft[i] ? t.color.text : t.color.muted} flexShrink={0} truncate wrapMode="none">{form.draft[i] || ex}</text>}</box>)}</box> : list.error ? <InfoRow color={t.color.error}>Could not load workspaces: {list.error}</InfoRow> : !list.loading && !list.items.length ? <box alignItems="flex-start" flexDirection="column" flexShrink={0}><text fg={t.color.text} flexShrink={0}><b>No remote workspaces yet</b></text>{!compact ? <text fg={t.color.muted} flexShrink={0}>Bring a remote project into your terminal.</text> : null}<box onMouseDown={add}><text fg={t.color.accent} flexShrink={0}><b>{'> + Add workspace   ↵'}</b></text></box></box> : <box flexDirection="column" flexShrink={1} minHeight={0}>{win.items.map((m, pos) => <box flexDirection="column" flexShrink={0} key={m.alias} onMouseDown={() => setIndex(win.offset + pos)} paddingRight={1}><text fg={index === win.offset + pos ? t.ds.strong : t.color.text} flexShrink={0} truncate wrapMode="none">{`${index === win.offset + pos ? '>' : ' '} ${m.alias} · ${m.target}`}</text><text fg={t.color.muted} flexShrink={0} truncate wrapMode="none">{`  ${m.workspacePath}`}</text></box>)}</box>}
        <StatusMessage t={t} text={status.error} tone="error" />{status.error && !form.open && list.items.length > 0 ? <box onMouseDown={inspect}><text fg={t.color.accent} flexShrink={0}><b>R Review connection</b></text></box> : null}
        {status.notice ? <text fg={t.color.text} flexShrink={0} wrapMode="word">{status.notice}</text> : null}{!compact && !form.open ? <text fg={t.color.muted} flexShrink={0}>Local rendering · remote execution over SSH. Exit to return here.</text> : null}
      </box>
    </ModalShell>
  )
}
