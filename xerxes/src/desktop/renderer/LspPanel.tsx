// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, record, records, text } from './desktopRpc.js'
import type { Snapshot } from './store.js'
import { SettingsActionRow, SettingsSection, SettingsSwitchRow } from './panelPrimitives.js'

type Server = { name: string; enabled: boolean; languageId: string; extensions: string[]; timeoutMs: number }
type View = { revision: string; servers: Server[]; warnings: string[] }

export function readLspView(value: unknown): View {
  const data = record(value)
  if (typeof data.revision !== 'string' || !Array.isArray(data.warnings) || !data.warnings.every(v => typeof v === 'string')) throw new Error('Invalid language server settings')
  const servers = records(data.servers).map(row => {
    if (!text(row.name) || typeof row.enabled !== 'boolean' || typeof row.languageId !== 'string' || !Array.isArray(row.extensions) || !row.extensions.every(v => typeof v === 'string') || typeof row.timeoutMs !== 'number') throw new Error('Invalid language server settings')
    return { name: row.name as string, enabled: row.enabled, languageId: row.languageId, extensions: row.extensions as string[], timeoutMs: row.timeoutMs }
  })
  return { revision: data.revision, servers, warnings: data.warnings as string[] }
}

export function lspChanges(form: FormData): Record<string, unknown> {
  const changes: Record<string, unknown> = {
    enabled: form.get('enabled') === 'on', languageId: String(form.get('languageId') ?? '').trim(),
    extensions: String(form.get('extensions') ?? '').split(',').map(s => s.trim()).filter(Boolean), timeoutMs: Number(form.get('timeoutMs')),
  }
  const command = String(form.get('command') ?? '').trim()
  if (command) changes.command = command
  for (const key of ['args', 'env']) {
    const raw = String(form.get(key) ?? '').trim()
    if (!raw) continue
    const parsed: unknown = JSON.parse(raw)
    const bad = key === 'args' ? (!Array.isArray(parsed) || !parsed.every(v => typeof v === 'string')) : (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || !Object.values(parsed).every(v => typeof v === 'string'))
    if (parsed !== null && bad) throw new Error(key === 'args' ? 'Arguments must be a JSON array of strings.' : 'Environment must be a JSON object with string values.')
    changes[key] = parsed
  }
  return changes
}

function EnabledField({ initial }: { initial: boolean }): ReactElement {
  const [enabled, setEnabled] = useState(initial)
  return <><SettingsSwitchRow title="Enabled" description="Start this language server when a task needs it" checked={enabled} onChange={setEnabled} />
    {enabled && <input type="hidden" name="enabled" value="on" />}</>
}

export function LspCard({ snap }: { snap: Snapshot }): ReactElement {
  const [view, setView] = useState<View | null>(null), [editing, setEditing] = useState<Server | 'new' | null>(null)
  const [error, setError] = useState(''), [notice, setNotice] = useState(''), [busy, setBusy] = useState(false), [confirmRemove, setConfirmRemove] = useState<string | null>(null)
  const pending = useRef(false), epoch = useRef(0), available = snap.connection === 'online' && !!snap.sessionKey

  const run = async (method: string, params: Record<string, unknown> = {}): Promise<void> => {
    if (pending.current || !available) return
    const gen = epoch.current
    pending.current = true; setBusy(true); setError(''); setNotice('')
    try {
      const result = await desktopCall(window.xerxes, snap.sessionKey, method, params)
      if (gen !== epoch.current) return
      if (method === 'lsp.release') setNotice(text(result.message))
      else { setView(readLspView(result)); setEditing(null) }
    } catch (err) { if (gen === epoch.current) setError(desktopError(err)) }
    finally { if (gen === epoch.current) { pending.current = false; setBusy(false) } }
  }
  useEffect(() => { epoch.current++; pending.current = false; setView(null); setEditing(null); setBusy(false); void run('lsp.settings.get'); return () => { epoch.current++ } }, [snap.sessionKey, snap.connection])

  const server = editing && editing !== 'new' ? editing : null
  return (
    <>
      <h2 className="modal__title">Language servers</h2>
      <SettingsSection title="Configured servers" description="Manage the servers that provide code navigation and diagnostics when a task needs them.">
      {!available && <p role="status">Open a connected session to manage language servers.</p>}
      {error && <p className="studio-error" role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {busy && <p role="status">Updating language servers…</p>}
      {view?.warnings.map((w, i) => <p role="status" key={i}>{w}</p>)}
      {view && (
        <div className="rowlist">
          {view.servers.length > 0 ? view.servers.map(row => (
            <SettingsActionRow key={row.name} title={<><span className={`dot ${row.enabled ? 'dot--done' : 'dot--idle'}`} aria-hidden="true" /> {row.name}</>} status={`${row.languageId} · ${row.extensions.join(', ')} · ${row.enabled ? 'Enabled' : 'Disabled'}`} actions={<>
              <button type="button" className="btn btn--ghost" disabled={busy || !available} onClick={() => setEditing(row)}>Edit</button>
              <button type="button" className="btn btn--ghost" disabled={busy || !available} onClick={() => void run('lsp.release', { name: row.name })}>Stop server</button>
            </>} />
          )) : <div className="row"><span className="dot dot--idle" aria-hidden="true" /><div className="row__main"><div className="row__t">No language servers configured.</div><div className="row__s">Add a server below to enable go-to-definition and diagnostics.</div></div></div>}
        </div>
      )}
      <div className="lsp-actions">
        <button type="button" className="btn btn--ghost" disabled={busy || !available} onClick={() => void run('lsp.settings.get')}>Reload</button>
        <button type="button" className="btn btn--solid" disabled={busy || !available || !view} onClick={() => setEditing('new')}>Add server</button>
      </div>
      </SettingsSection>
      {editing && (
        <form className="lsp-editor" key={server?.name ?? 'new'} onSubmit={e => {
          e.preventDefault()
          try { const data = new FormData(e.currentTarget); void run('lsp.settings.save', { revision: view?.revision, name: server?.name ?? String(data.get('name')).trim(), action: server ? 'update' : 'create', changes: lspChanges(data) }) }
          catch (err) { setError(desktopError(err)) }
        }}>
          <h3>{server ? `Edit ${server.name}` : 'Add language server'}</h3>
          <fieldset disabled={busy || !available}>
            {!server && <div className="field"><label htmlFor="lsp-name">Name</label><input id="lsp-name" name="name" required maxLength={128} /></div>}
            <EnabledField initial={server?.enabled ?? true} />
            <div className="field"><label htmlFor="lsp-language">Language ID</label><input id="lsp-language" name="languageId" required defaultValue={server?.languageId} /></div>
            <div className="field"><label htmlFor="lsp-ext">File extensions, separated by commas</label><input id="lsp-ext" name="extensions" required defaultValue={server?.extensions.join(', ')} /><small>Example: .ts, .tsx</small></div>
            <div className="field"><label htmlFor="lsp-timeout">Timeout (milliseconds)</label><input id="lsp-timeout" name="timeoutMs" type="number" min={1} required defaultValue={server?.timeoutMs ?? 30000} /></div>
            <p className="modal__sub">{server ? 'Saved command, arguments and environment are private. Leave a field blank to keep its value.' : 'Enter the executable and any arguments it needs.'} Use null to clear arguments or environment.</p>
            <div className="field"><label htmlFor="lsp-command">Executable</label><input id="lsp-command" name="command" required={!server} autoComplete="off" /></div>
            <div className="field"><label htmlFor="lsp-args">Arguments (JSON array)</label><textarea id="lsp-args" name="args" rows={2} /><small>Example: <code>{'["--stdio"]'}</code></small></div>
            <div className="field"><label htmlFor="lsp-env">Environment (JSON object)</label><textarea id="lsp-env" name="env" rows={2} autoComplete="off" spellCheck={false} /></div>
            <div className="lsp-actions">
              {(!server || confirmRemove !== server.name) && <><button className="btn btn--solid" type="submit">Save server</button><button className="btn btn--ghost" type="button" onClick={() => setEditing(null)}>Cancel</button></>}
              {server && (confirmRemove === server.name
                ? <><span role="status">Remove {server.name}?</span><button className="btn btn--danger" type="button" onClick={() => { setConfirmRemove(null); void run('lsp.settings.save', { revision: view?.revision, name: server.name, action: 'remove' }) }}>Remove server</button><button className="btn btn--ghost" type="button" onClick={() => setConfirmRemove(null)}>Cancel</button></>
                : <button className="btn btn--ghost" type="button" onClick={() => setConfirmRemove(server.name)}>Remove server</button>)}
            </div>
          </fieldset>
        </form>
      )}
    </>
  )
}
