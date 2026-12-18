// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import { desktopCall, record, records, text, type RpcRecord } from './desktopRpc.js'
import type { McpConfigRow } from './mcpStatus.js'
import { SettingsActionRow, SettingsChoices, SettingsSwitch, SettingsSwitchRow } from './panelPrimitives.js'

type Bridge = Parameters<typeof desktopCall>[0]
interface EditServer {
  name: string
  transport: 'stdio' | 'sse' | 'streamable_http'
  enabled: boolean
  timeoutMs: number | null
  allowPrivateNetwork: boolean
  env: string[]
  headers: string[]
  hasArgs: boolean
}
type Settings = { revision: string; names: string[]; edit?: EditServer }
const hostUnavailable = 'MCP settings are unavailable on this host. Connect to a daemon with user MCP settings enabled.'
const missingHost = (err: unknown): boolean => err instanceof Error && err.message.includes('MCP settings host unavailable')
const unconfirmedSave = 'Could not confirm the save. Check the daemon connection and settings file, then reload settings before retrying.'

export class McpSaveError extends Error {
  constructor(message = unconfirmedSave, readonly retry = false) { super(message) }
}

const textList = (value: unknown): string[] => {
  if (!Array.isArray(value) || !value.every(v => typeof v === 'string')) throw new Error('Invalid MCP fields')
  return value
}

export async function readMcpSettings(bridge: Bridge, key: string, editName?: string): Promise<Settings> {
  const data = await desktopCall(bridge, key, 'mcp.settings.get', editName ? { edit_name: editName } : {})
  const revision = text(data.revision), rows = records(data.servers), names = rows.map(row => text(row.name))
  if (data.ok !== true || !/^[a-f0-9]{64}$/.test(revision) || names.some(name => !name.trim())) throw new Error('Invalid MCP settings')
  if (!editName) return { revision, names }
  const row = rows.find(row => row.name === editName)
  if (!row || typeof row.enabled !== 'boolean' || typeof row.allow_private_network !== 'boolean' ||
      (row.transport !== 'stdio' && row.transport !== 'sse' && row.transport !== 'streamable_http') ||
      (row.timeout_ms !== null && typeof row.timeout_ms !== 'number')) throw new Error('Invalid MCP settings')
  return { revision, names, edit: {
    name: editName, enabled: row.enabled, transport: row.transport, timeoutMs: row.timeout_ms,
    allowPrivateNetwork: row.allow_private_network, env: textList(row.env_keys), headers: textList(row.header_keys),
    hasArgs: textList(row.configured_fields).includes('args'),
  } }
}

export function mcpServerParams(form: FormData, settings: Settings, active: string[]): RpcRecord {
  const edit = settings.edit
  const field = (name: string): string => text(form.get(name)).trim()
  const name = edit?.name ?? field('name'), transport = field('transport'), local = transport === 'stdio'
  if (!name || name.length > 128 || /[\x00-\x1f\x7f]/.test(name) || name === '__proto__') throw new Error('Enter a server name of 1–128 printable characters.')
  if (!edit && (settings.names.includes(name) || active.includes(name))) throw new Error('This server name is already in use. Choose another name.')
  const changes: RpcRecord = edit?.transport === transport ? {} : { transport }
  const wasLocal = edit?.transport === 'stdio'
  if (local) {
    const command = field('command'), args = text(form.get('args')).split(/\r?\n/).filter(line => line.trim())
    if ((!command && !wasLocal) || command.includes('\0')) throw new Error('Enter an executable name or path.')
    if (args.some(arg => arg.includes('\0'))) throw new Error('Arguments cannot contain NUL characters.')
    if (command) changes.command = command
    if (form.has('clearArgs')) changes.args = null
    else if (args.length) changes.args = args
    if (edit && !wasLocal) { changes.url = null; changes.allowPrivateNetwork = null }
  } else {
    if (transport !== 'sse' && transport !== 'streamable_http') throw new Error('Choose a transport.')
    const url = field('url')
    if (url || !edit || wasLocal) {
      const endpoint = URL.canParse(url) ? new URL(url) : null
      if (!endpoint || !/^https?:\/\/[^/\s]/i.test(url) || /[\x00-\x20\x7f]/.test(url) || endpoint.username || endpoint.password) {
        throw new Error('Enter an absolute HTTP(S) URL without credentials. Use headers for authentication.')
      }
      if (endpoint.hash) throw new Error('Remove the fragment (#…) from the server URL.')
      changes.url = url
    }
    if (wasLocal) changes.command = null
    const allow = form.has('allowPrivateNetwork')
    if (allow !== (edit?.allowPrivateNetwork ?? false)) changes.allowPrivateNetwork = allow
  }
  const keys = form.getAll('key'), values = form.getAll('value'), seen = new Set<string>()
  if (keys.length !== values.length) throw new Error('Provide a name and value for each variable or header.')
  const pairs: Record<string, string> = {}
  const secretChanges: Partial<Record<'env' | 'headers', Record<string, string | null>>> = {}
  if (edit) {
    for (const group of ['env', 'headers'] as const) {
      const patch: Record<string, string | null> = Object.create(null)
      edit[group].forEach((key, index) => {
        const id = group + '-' + index, value = text(form.get(id))
        if (form.has('clear-' + id)) patch[key] = null
        else if (value) patch[key] = value
        if (group === (local ? 'env' : 'headers')) seen.add(local ? key : key.toLowerCase())
      })
      if (Object.keys(patch).length) secretChanges[group] = patch
    }
  }
  for (const [i, raw] of keys.entries()) {
    const key = text(raw).trim(), value = text(values[i]), id = local ? key : key.toLowerCase()
    if (!key && !value) continue
    if (!key || key === '__proto__' || /[\x00-\x1f=]/.test(key) || value.includes('\0')) throw new Error('Check the variable or header name and value.')
    if (seen.has(id)) throw new Error('Each variable or header needs a unique name.')
    seen.add(id); pairs[key] = value
  }
  if (Object.keys(pairs).length) {
    if (!local) {
      try { new Headers(pairs) } catch { throw new Error('Check the HTTP header names and values.') }
    }
    const group = local ? 'env' : 'headers'
    if (edit) secretChanges[group] = { ...secretChanges[group], ...pairs }
    else changes[group] = pairs
  }
  const timeout = field('timeoutMs')
  if (timeout && timeout !== String(edit?.timeoutMs ?? '')) {
    if (!/^\d+$/.test(timeout) || Number(timeout) < 1 || Number(timeout) > 2_147_483_647) throw new Error('Timeout must be 1–2,147,483,647 milliseconds.')
    changes.timeoutMs = Number(timeout)
  } else if (!timeout && edit?.timeoutMs != null) changes.timeoutMs = null
  return { revision: settings.revision, name, changes, ...(!edit ? { create: true } : {}),
    ...(Object.keys(secretChanges).length ? { secret_changes: secretChanges } : {}) }
}

export async function saveMcpServer(bridge: Bridge, key: string, params: RpcRecord): Promise<string> {
  let result: RpcRecord
  try { result = record(await bridge.call('mcp.settings.save', { ...params, ...(key ? { session_key: key } : {}) })) }
  catch { throw new McpSaveError() }
  // Only an explicit daemon result can confirm noncommit; never use thrown error text.
  if (result.kind === 'error') throw new McpSaveError()
  if (result.ok === false) {
    if (result.code === 'mcp_candidate_failed') {
      const transport = isPlainObject(params.changes) ? params.changes.transport : undefined
      const message = transport === 'stdio'
        ? 'Server didn’t start or respond. Check the executable, argument paths and environment variables, then try again. Nothing was saved.'
        : transport === 'sse' || transport === 'streamable_http'
          ? 'Server didn’t respond as expected. Check the URL, headers and network access, then try again. Nothing was saved.'
          : 'Could not connect to the server or discover its capabilities. Nothing was saved.'
      throw new McpSaveError(message, true)
    }
    if (result.error === 'MCP settings host unavailable') throw new McpSaveError(hostUnavailable)
    if (result.error === 'MCP settings changed; reload before saving') throw new McpSaveError('Settings changed. Reload settings and review your entries before saving again.')
    if (result.error === 'MCP server name already exists') throw new McpSaveError('That name is already in use. Reload settings and choose another name.')
    if (result.error === 'MCP name conflicts with a project or runtime registration') throw new McpSaveError('This name belongs to a project or runtime server in an open workspace. Resolve the conflict and refresh.')
    if (result.error === 'MCP settings were not saved. Check file permissions, size and the settings lock.') throw new McpSaveError('Nothing was saved. Check mcp.json permissions, the 1 MiB limit and the settings lock, then refresh.')
    if (result.error === 'Invalid MCP settings. Check the server fields and try again.') throw new McpSaveError('Invalid MCP settings. Check the server fields and try again.', true)
    if (result.error === 'An MCP settings update is already in progress') throw new McpSaveError('Another save is in progress. Reload settings when it finishes.')
  }
  if (result.ok !== true) throw new McpSaveError()
  const warnings = Array.isArray(result.warnings) ? result.warnings : []
  if (warnings.some(w => text(w).includes('inventory refresh failed'))) return 'Server saved. Restart the daemon to refresh the tool inventory.'
  if (warnings.some(w => w === 'Previous MCP client cleanup failed')) return 'Settings saved. Restart the daemon to stop the previous MCP client.'
  if (warnings.length) return 'Settings saved with a warning. Check the MCP settings file and lock before editing again.'
  if (params.remove) return 'MCP server removed.'
  if (isPlainObject(params.changes) && typeof params.changes.enabled === 'boolean') return params.changes.enabled ? 'MCP server enabled.' : 'MCP server disabled.'
  return 'MCP server saved.'
}

export function McpServerRow({ row, summary, confirming, disabled, edit, confirm, save }: {
  row: McpConfigRow; summary: string; confirming: boolean; disabled: boolean
  edit(): void; confirm(show: boolean): void; save(action: 'toggle' | 'remove'): void
}): ReactElement {
  const { name, enabled, saved, connected, live, source } = row
  const writable = saved && source === 'user' && !row.conflict
  const origin = source === 'user' ? 'User mcp.json' : source === 'project' ? 'Project .mcp.json' : source === 'runtime' ? 'Runtime' : 'Source unavailable'
  return <SettingsActionRow title={<><span className={'dot ' + (connected ? 'dot--done' : live && enabled ? 'dot--fail' : 'dot--idle')} /> {name}</>} source={origin} status={<>
      {row.conflict && 'Name conflict · '}{!writable && 'Read-only · '}{summary}
      {row.shadowsProject && <div className="row__s">A project server with this name can start on the next reconnect or restart if you remove this entry.</div>}
      {confirming && <div className="row__s" role="alert">Remove {name} and its saved settings from your user file?</div>}
    </>} actions={writable && (confirming ? <>
        <button type="button" className="btn btn--ghost" onClick={() => confirm(false)}>Cancel</button>
        <button type="button" className="btn btn--danger" onClick={() => save('remove')}>Confirm removal</button>
      </> : <>
        <button type="button" className="btn btn--ghost" disabled={disabled} onClick={edit}>Edit</button>
        <SettingsSwitch title={`Enable ${name}`} checked={enabled} disabled={disabled} onChange={() => save('toggle')} />
        <button type="button" className="btn btn--ghost" disabled={disabled} onClick={() => confirm(true)}>Remove</button>
      </>)} />
}

function SecretFields({ local, editing }: { local: boolean; editing: boolean }): ReactElement {
  const [rows, setRows] = useState<number[]>(editing ? [] : [0]), next = useRef(1)
  const label = local ? 'Environment variable' : 'HTTP header'
  return <>
    {rows.map((id, i) => <div key={id} className="mcp-pair">
      <div className="field"><label htmlFor={`mcp-key-${id}`}>{label} {i + 1}</label><input id={`mcp-key-${id}`} name="key" placeholder={local ? 'API_KEY' : 'Authorization'} spellCheck={false} /></div>
      <div className="field"><label htmlFor={`mcp-value-${id}`}>Value {i + 1}</label><input id={`mcp-value-${id}`} name="value" type="password" autoComplete="new-password" /></div>
      <button type="button" className="btn btn--ghost" aria-label={`Remove ${label} ${i + 1}`} onClick={() => setRows(rows.filter(r => r !== id))}>Remove</button>
    </div>)}
    <button className="btn btn--ghost" type="button" onClick={() => setRows([...rows, next.current++])}>Add {local ? 'variable' : 'header'}</button>
  </>
}

function SavedValue({ label, id }: { label: string; id: string }): ReactElement {
  const [clear, setClear] = useState(false)
  return <div className="mcp-pair">
    <div className="field">
      <label htmlFor={'mcp-' + id}>{label} · {clear ? 'will be cleared' : 'set'}</label>
      <input id={'mcp-' + id} type="password" autoComplete="new-password" name={id} disabled={clear} />
      {!clear && <small>Leave blank to keep the saved value</small>}
    </div>
    <label><input type="checkbox" aria-label={'Clear ' + label} name={'clear-' + id} checked={clear} onChange={event => setClear(event.target.checked)} /> Clear</label>
  </div>
}

function NetworkField({ initial }: { initial: boolean }): ReactElement {
  const [allow, setAllow] = useState(initial)
  return <><SettingsSwitchRow title="Allow private network access" description="Bypasses network safety checks. Enable only for trusted localhost or private network endpoints." checked={allow} onChange={setAllow} />
    {allow && <input type="hidden" name="allowPrivateNetwork" value="on" />}</>
}

export function McpFields({ edit }: { edit?: EditServer }): ReactElement {
  const [transport, setTransport] = useState<string>(edit?.transport ?? 'stdio'), local = transport === 'stdio'
  const [clearArgs, setClearArgs] = useState(false)
  const savedCommand = edit?.transport === 'stdio', savedUrl = !!edit && !savedCommand
  return <>
    <div className="field"><label htmlFor="mcp-name">Server name</label>
      <input id="mcp-name" name="name" defaultValue={edit?.name ?? ''} readOnly={!!edit} maxLength={128} required /></div>
    <div className="field"><span>Transport</span>
      <SettingsChoices label="Transport" name="transport" value={transport} onChange={setTransport} options={[
        { value: 'stdio', label: 'Local command (stdio)' }, { value: 'streamable_http', label: 'Streamable HTTP' }, { value: 'sse', label: 'Server-sent events (SSE)' },
      ]} /></div>
    {local ? <>
      <div className="field"><label htmlFor="mcp-command">Executable{savedCommand && ' · set'}</label>
        <input id="mcp-command" name="command" required={!savedCommand} /><small>{savedCommand ? 'Leave blank to keep the saved executable' : 'Enter a path or command name'}</small></div>
      <div className="field"><label htmlFor="mcp-args">Arguments (one per line, no shell quotes){edit?.hasArgs && ' · set'}</label>
        <textarea id="mcp-args" name="args" rows={3} disabled={clearArgs} />{edit?.hasArgs && !clearArgs && <small>Leave blank to keep the saved arguments</small>}</div>
      {edit?.hasArgs && <label><input type="checkbox" name="clearArgs" checked={clearArgs} onChange={event => setClearArgs(event.target.checked)} /> Clear arguments</label>}
    </> : <>
      <div className="field"><label htmlFor="mcp-url">Server URL{savedUrl && ' · set'}</label>
        <input id="mcp-url" type="url" name="url" required={!savedUrl} /><small>{savedUrl ? 'Leave blank to keep the saved URL' : 'Example: https://example.com/mcp'}</small></div>
      <NetworkField initial={edit?.allowPrivateNetwork ?? false} />
    </>}
    {edit && <>
      {edit.env.map((key, index) => <SavedValue key={'env-' + index} label={'Environment variable · ' + key} id={'env-' + index} />)}
      {edit.headers.map((key, index) => <SavedValue key={'headers-' + index} label={'HTTP header · ' + key} id={'headers-' + index} />)}
    </>}
    <SecretFields key={local ? 'env' : 'headers'} local={local} editing={!!edit} />
    <div className="field"><label htmlFor="mcp-timeout">Timeout (milliseconds)</label>
      <input id="mcp-timeout" name="timeoutMs" inputMode="numeric" defaultValue={edit?.timeoutMs ?? ''} /><small>Leave blank to use the server default</small></div>
  </>
}

type EditorProps = { sessionKey: string; active: string[]; editName?: string; cancel(): void; saved(notice: string): void }

export function McpEditor({ sessionKey, active, editName, cancel, saved }: EditorProps): ReactElement {
  const [settings, setSettings] = useState<Settings | null>(null), [error, setError] = useState('')
  const [busy, setBusy] = useState<'load' | 'save' | null>('load'), pending = useRef(false), mounted = useRef(false)
  const form = useRef<HTMLFormElement>(null)
  useEffect(() => {
    if (!settings) return
    form.current?.querySelector<HTMLElement>(editName ? 'input[name="transport"]:checked' : '#mcp-name')?.focus()
    form.current?.scrollIntoView?.({ block: 'start' })
  }, [settings, editName])
  const load = async (): Promise<void> => {
    if (pending.current) return
    pending.current = true; setBusy('load'); setError('')
    try { setSettings(await readMcpSettings(window.xerxes, sessionKey, editName)) }
    catch (err) { setSettings(null); setError(missingHost(err) ? hostUnavailable : 'Could not read MCP settings. Check the daemon connection and mcp.json, then retry.') }
    finally { pending.current = false; setBusy(null) }
  }
  useEffect(() => {
    mounted.current = true; void load()
    return () => { mounted.current = false }
  }, [])
  const save = async (data: FormData): Promise<void> => {
    if (!settings || pending.current) return
    let params: RpcRecord
    try { params = mcpServerParams(data, settings, active) }
    catch (err) { setError(err instanceof Error ? err.message : 'Check the server fields.'); return }
    pending.current = true; setBusy('save'); setError('')
    try {
      const notice = await saveMcpServer(window.xerxes, sessionKey, params)
      if (mounted.current) saved(notice)
    } catch (err) {
      if (!(err instanceof McpSaveError && err.retry)) setSettings(null)
      setError(err instanceof McpSaveError ? err.message : unconfirmedSave)
    }
    finally { pending.current = false; setBusy(null) }
  }
  return <form ref={form} className="lsp-editor" autoComplete="off" spellCheck={false} onSubmit={e => { e.preventDefault(); void save(new FormData(e.currentTarget)) }}>
    <h3>{editName ? 'Edit MCP server' : 'Add MCP server'}</h3>
    <p className="modal__sub">{settings?.edit?.enabled === false ? 'This server stays disabled until you enable it.' : 'Saving starts the server or connects to its URL immediately.'} Only use trusted servers. Values are stored in plain text in mcp.json.</p>
    {editName && <p className="field__note">Commands, arguments and URLs can contain tokens. Leave fields marked “set” blank to keep them. A new command or URL will receive any credentials you keep.</p>}
    <fieldset disabled={!!busy || !settings} key={settings?.revision ?? 'loading'}>
      {(!editName || settings?.edit) && <McpFields {...(settings?.edit ? { edit: settings.edit } : {})} />}
    </fieldset>
    {busy && <p role="status">{busy === 'load' ? 'Loading MCP settings…' : settings?.edit?.enabled === false ? 'Saving settings…' : 'Connecting and saving…'}</p>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    <div className="settings-actions">
      <button type="submit" className="btn btn--solid" disabled={!!busy || !settings}>{editName ? 'Save changes' : 'Save server'}</button>
      {!settings && !busy && <button type="button" className="btn btn--ghost" onClick={() => void load()}>Reload settings</button>}
      <button type="button" className="btn btn--ghost" disabled={busy === 'save'} onClick={cancel}>Cancel</button>
    </div>
  </form>
}
