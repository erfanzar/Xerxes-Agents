// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useMemo, useRef, useState, type ReactElement } from 'react'
import { createPortal } from 'react-dom'
import type { McpConnector } from '../../client/mcpConnectorCatalog.js'
import { moveMenuFocus } from '../../client/menuNavigation.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopCall, desktopError, records, text, type RpcRecord } from './desktopRpc.js'
import { googleMcpAllowed, runGoogleMcpAction, type GoogleMcpStatus } from './GoogleMcpCatalog.js'
import { HooksPanel } from './HooksPanel.js'
import { isVscodeHost } from './host.js'
import { parseMcpConfigSnapshot, type McpConfigRow } from './mcpStatus.js'
import { ModalShell } from './panelPrimitives.js'
import { PickerPortal, useDismissHandlers, useFixedPlacement } from './pickerPrimitives.js'
import {
  connectAction, connectorAccess, connectorRequests, libraryRows, matchPlugins, stateLabel, toolCount,
  type Connection, type ConnectorAction, type Destination, type Filter, type PluginRow,
} from './pluginLibrary.js'
import { PluginMark } from './PluginMark.js'
import { isMacPlatform } from './runModeView.js'
import { SelectField } from './SelectField.js'
import { store, type Snapshot } from './store.js'
import { T3Icon } from './T3Icons.js'
import { clampSidebarPopoverPosition } from './T3Sidebar.js'

interface LibraryProps {
  snap: Snapshot
  hidden?: boolean
  skills: readonly RpcRecord[]
  onNavigate: (target: Destination) => void
  onSkill: (skill: RpcRecord) => void
  onSkillsChanged: () => void
}

function browseScope(snap: Snapshot): string {
  return JSON.stringify([snap.storageScope, snap.sessionKey, snap.currentId, snap.cwd, snap.sessionOpenRevision])
}

export function PluginsLibrary(props: LibraryProps): ReactElement {
  return <LibraryBrowse key={browseScope(props.snap)} {...props} />
}

interface BrowseFilters { query: string; category: string; filter: Filter | 'Hooks' }

function LibraryBrowse(props: LibraryProps): ReactElement {
  const [filters, setFilters] = useState<BrowseFilters>({ query: '', category: '', filter: 'All' })
  const unavailable = connectorAccess(props.snap, isVscodeHost())
  // Keep browsing filters on reconnect, but discard old inventory and credential inputs when access changes.
  return <LibrarySession key={unavailable} {...props} unavailable={unavailable} filters={filters} setFilters={setFilters} />
}

function useInventory(snap: Snapshot, unavailable: string, paused: boolean) {
  const [plugins, setPlugins] = useState<RpcRecord[]>([]), [servers, setServers] = useState<readonly McpConfigRow[] | null>(null)
  const [google, setGoogle] = useState<GoogleMcpStatus | null>(null)
  const [connections, setConnections] = useState<Connection[] | null>(null)
  const [busy, setBusy] = useState(false), [loading, setLoading] = useState(!unavailable)
  const [errors, setErrors] = useState<string[]>([]), [statusError, setStatusError] = useState<Error | null>(null)
  const [actionError, setActionError] = useState<{ id: string; message: string } | null>(null)
  const [revision, refresh] = useState(0)
  const run = useRef<((action: ConnectorAction) => Promise<void>) | null>(null)
  const scope = browseScope(snap)
  // Finish a submitted mutation before suspending reads so returning cannot leave the controls stuck busy.
  const suspended = !!unavailable || (paused && !busy)
  useEffect(() => {
    if (suspended) return
    const controller = new AbortController()
    const current = () => {
      const live = store.getSnapshot()
      return !controller.signal.aborted && browseScope(live) === scope && !connectorAccess(live, isVscodeHost())
    }
    if (!current()) return
    const call = (method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, params)
    const requests = connectorRequests(params => call('mcp.connectors', params), current, rows => {
      setConnections(rows); setStatusError(null)
    })
    let mutating = false
    run.current = async action => {
      if (!current() || mutating) return
      const mutation = action.action !== 'status'
      if (mutation) { mutating = true; setBusy(true); setActionError(null) }
      try { await requests.run(action) }
      catch (error) {
        if (!current()) return
        if (action.action === 'status') setStatusError(new Error(desktopError(error)))
        else setActionError({ id: action.id, message: desktopError(error) })
      } finally {
        if (mutation && current()) { mutating = false; setBusy(false) }
      }
    }
    setLoading(true); setErrors([]); setServers(null)
    const failed = (source: string) => () => { if (current()) setErrors(old => [...old, source]) }
    const inventory = call('slash', { command: '/plugins list', quiet: true }).then(reply => {
      if (current()) setPlugins(records(reply.inventory))
    }).catch(failed('local plugins'))
    const mcp = call('mcp.status').then(reply => {
      if (!current()) return
      const config = parseMcpConfigSnapshot(reply)
      if (!config) throw new Error('Unsupported MCP status')
      setServers(config.rows)
    }).catch(failed('MCP servers'))
    if (googleMcpAllowed(snap, isMacPlatform(), isVscodeHost())) {
      void runGoogleMcpAction(async params => {
        if (!current()) throw new Error('Workspace changed')
        const result = await call('mcp.google', params)
        if (!current()) throw new Error('Workspace changed')
        return result
      }, { action: 'status' }, controller.signal, setGoogle).catch(failed('Google connections'))
    }
    void Promise.all([inventory, mcp, run.current({ action: 'status' })]).then(() => { if (current()) setLoading(false) })
    return () => { controller.abort(); run.current = null }
  }, [scope, revision, suspended])

  // Schedule only after the previous response, without disabling Cancel during polling.
  useEffect(() => {
    if (paused || busy || !connections?.some(c => c.state === 'pending')) return
    const timer = setTimeout(() => { void run.current?.({ action: 'status' }) }, statusError ? 4000 : 1200)
    return () => clearTimeout(timer)
  }, [connections, paused, busy, statusError])
  return { plugins, servers, connections, google, loading, errors, busy, statusError: statusError?.message ?? '', actionError,
    retry: () => refresh(v => v + 1), act: (action: ConnectorAction) => { void run.current?.(action) } }
}

/** The skills that can be downloaded. Installs run one after another, so several can be picked at once. */
function useSkillCatalog(snap: Snapshot, unavailable: string, onChanged: () => void) {
  const [catalog, setCatalog] = useState<readonly RpcRecord[]>([]), [states, setStates] = useState<Readonly<Record<string, InstallState>>>({})
  const queue = useRef(Promise.resolve()), alive = useRef(true), changed = useRef(onChanged)
  changed.current = onChanged
  const slash = (command: string) => desktopCall(window.xerxes, snap.sessionKey, 'slash', { command, quiet: true })
  useEffect(() => {
    alive.current = true
    if (!unavailable) void slash('/skills catalog').then(reply => { if (alive.current) setCatalog(records(reply.catalog)) }).catch(() => undefined)
    return () => { alive.current = false }
  }, [unavailable, snap.sessionKey])
  const install = (name: string) => {
    const update = (state: InstallState) => { if (alive.current) setStates(old => ({ ...old, [name]: state })) }
    if (states[name] === 'installing' || states[name] === 'installed') return
    update('installing')
    queue.current = queue.current.then(async () => {
      try {
        const reply = await slash(`/skills add ${name}`)
        if (reply.ok !== true) throw new Error(text(reply.error) || 'The skill was not installed')
        update('installed')
        if (alive.current) changed.current()
      } catch (error) { update({ error: desktopError(error) }) }
    })
  }
  return { catalog, states, install }
}
type InstallState = 'installing' | 'installed' | { error: string }

function LibrarySession({ snap, skills, onNavigate, onSkill, onSkillsChanged, hidden, unavailable, filters, setFilters }: LibraryProps & {
  unavailable: string; filters: BrowseFilters; setFilters: (filters: BrowseFilters) => void
}): ReactElement | null {
  const inventory = useInventory(snap, unavailable, !!hidden || snap.settingsOpen)
  const { plugins, servers, google, connections, loading, busy, actionError, errors, statusError } = inventory
  const { query, category } = filters, hooks = filters.filter === 'Hooks', filter: Filter = filters.filter === 'Hooks' ? 'All' : filters.filter
  const [selected, setSelected] = useState<McpConnector | null>(null)
  const search = useRef<HTMLInputElement>(null), list = useRef<HTMLDivElement>(null)
  const heading = useId(), { catalog, states, install } = useSkillCatalog(snap, unavailable, onSkillsChanged)
  const rows = useMemo(() => libraryRows({ connections: connections ?? [], plugins, servers: servers ?? [], google, catalog,
    // A skill installed just now keeps its place in the list, marked as installed.
    skills: skills.filter(skill => states[text(skill.name)] !== 'installed') }), [connections, plugins, servers, google, skills, catalog, states])
  if (hidden) return null
  // Resolve the selection against the latest inventory: MCP status may arrive after details opened.
  const manual = selected && rows.some(row => row.target === 'mcp' && row.id.toLowerCase() === selected.id)
  const blocked = unavailable || (manual ? 'Managed in MCP server settings' : (servers === null || connections === null)
    ? loading ? 'Checking connection…' : 'Refresh the library to check this connection' : '')
  const categories = [...new Set([category, ...matchPlugins(rows, '', filter, '').map(r => r.category)])].filter(Boolean).sort()
  const visible = matchPlugins(rows, query, filter, category)
  const installed = visible.filter(row => row.installed)
  const featured = visible.filter(row => row.kind === 'connector' && !row.installed)
  const available = visible.filter(row => row.target === 'skill')
  const popular = visible.filter((row): row is CatalogRow => row.target === 'catalog')
  const filtered = Boolean(query.trim() || category)
  const googleAllowed = !unavailable && googleMcpAllowed(snap, isMacPlatform(), isVscodeHost())
  const pick = (row: PluginRow) => {
    if (row.target === 'skill') onSkill(row.skill)
    else if (row.target === 'hosted') setSelected(row.connector)
    else if (row.target !== 'catalog') onNavigate(row.target)
  }
  const close = () => {
    setSelected(null)
    // A successful installation can move the opener between sections while the dialog is open.
    const opener = Array.from(list.current?.querySelectorAll<HTMLButtonElement>('[data-connector]') ?? []).find(el => el.dataset.connector === selected?.id)
    requestAnimationFrame(() => { if (opener?.isConnected) opener.focus({ preventScroll: true }); else search.current?.focus() })
  }
  const error = statusError || (errors.length ? `Could not load ${errors.join(', ')}` : '')
  const group = { pick, googleAllowed, unavailable }
  return <div className="plugins-library" role="region" aria-labelledby={heading} ref={list}>
    <div className="plugins-library__inner">
      <h1 id={heading}>Plugins</h1>
      <span id="workspace-page-description" hidden>Browse connectors and skills and manage installed plugins</span>
      <div className="plugins-library__bar" data-hooks={hooks || undefined}>
        <label className="plugins-library__search"><T3Icon name="search" size={16} />
          <input ref={search} type="search" placeholder={hooks ? 'Search hooks' : 'Search plugins'} aria-label={hooks ? 'Search hooks' : 'Search plugins'} spellCheck={false} value={query} onChange={event => setFilters({ ...filters, query: event.target.value })} />
        </label>
        <div className="plugins-library__segments" role="group" aria-label="Plugin type">
          {(['All', 'Connectors', 'Skills', 'Hooks'] as const).map(type => <button type="button" key={type} aria-pressed={type === filters.filter}
            onClick={() => { if (type !== filters.filter) setFilters({ ...filters, filter: type, category: '' }) }}>{type}</button>)}
        </div>
        {!hooks && <SelectField className="plugins-library__category" ariaLabel="Filter by category" listLabel="Categories" value={category}
          options={[{ value: '', label: 'All categories' }, ...categories.map(value => ({ value, label: value }))]} onChange={value => setFilters({ ...filters, category: value })} />}
        <AddMenu onNavigate={onNavigate} disabled={!!unavailable} />
      </div>
      {unavailable && <p className="plugins-library__note" role="status">{hooks && snap.connection === 'online' && unavailable.startsWith('Manage') ? 'Open a local Xerxes chat to see and change its hooks' : unavailable}</p>}
      {hooks && !unavailable && <HooksPanel snap={snap} query={query} />}
      {!hooks && <>
      {error && <div className="plugins-library__note" role="alert">{error}<button type="button" disabled={busy || loading} onClick={inventory.retry}>Retry</button></div>}
      {filter !== 'Skills' && ((!filtered && !unavailable) || installed.length > 0) && <PluginGroup title="Your plugins" rows={installed} single {...group} />}
      {!installed.length && !filtered && filter !== 'Skills' && !unavailable && <p className="plugins-library__empty" role="status">
        {loading ? 'Checking your plugins…' : error ? 'Some plugins may be missing' : 'No plugins yet. Connect a service or add a local plugin.'}
      </p>}
      {featured.length > 0 && <PluginGroup title={filtered ? 'Connectors' : 'Featured connectors'} rows={featured} expanded={filtered} {...group} />}
      {popular.length > 0 && <PopularSkills rows={popular} states={states} install={install} expanded={filtered} />}
      {available.length > 0 && <PluginGroup title="Skills you have" rows={available} expanded={filtered} {...group} />}
      {!visible.length && <div className="plugins-library__note" role="status">{filtered ? 'No matching plugins' : 'No skills available'}
        {filtered && <button type="button" onClick={() => { setFilters({ ...filters, query: '', category: '' }); search.current?.focus() }}>Clear filters</button>}
      </div>}
      </>}
      <nav className="plugins-library__links" aria-label="Manage plugins and skills">
        {([['plugins', 'Local plugins'], ['skills', 'Skill trust'], ['tools', 'Tools'], ['learned', 'Learned'], ['mcp', 'MCP servers']] as const).map(([target, label]) =>
          <button type="button" key={target} disabled={!!unavailable} onClick={() => onNavigate(target)}>{label}</button>)}
      </nav>
    </div>
    {selected && <ConnectorDetails connector={selected} connection={manual ? undefined : connections?.find(c => c.id === selected.id)} busy={busy}
      unavailable={blocked} {...(manual ? { onManage: () => onNavigate('mcp') } : {})}
      error={(actionError && actionError.id === selected.id ? actionError.message : '') || statusError} onAction={inventory.act} onClose={close} />}
  </div>
}

type CatalogRow = Extract<PluginRow, { target: 'catalog' }>
const POPULAR_ROWS = 12

export function PopularSkills({ rows, states, install, expanded }: { rows: readonly CatalogRow[]; states: Readonly<Record<string, InstallState>>; install: (name: string) => void; expanded?: boolean }): ReactElement {
  const [showAll, setShowAll] = useState(false), id = useId(), canExpand = !expanded && rows.length > POPULAR_ROWS
  return <section className="plugins-library__group" aria-labelledby={id}>
    <header><h2 id={id}>Popular skills</h2>
      {canExpand && <button type="button" aria-expanded={showAll} onClick={() => setShowAll(!showAll)}>
        {showAll ? 'Show less' : `Show all ${rows.length}`}<T3Icon name={showAll ? 'chevronUp' : 'chevronRight'} size={13} />
      </button>}
    </header>
    <ul className="plugins-library__rows">
      {(canExpand && !showAll ? rows.slice(0, POPULAR_ROWS) : rows).map(row => {
        const state = states[row.id], error = typeof state === 'object' ? state.error : ''
        return <li key={row.id}><div className="plugins-library__row plugins-library__row--install">
          <PluginMark id={row.id} name={row.name} size={28} kind="skill" />
          <span className="plugins-library__copy"><span className="plugins-library__name">{row.name}</span>
            <span className="plugins-library__description" title={row.description}>{row.description}</span>
            {error ? <span className="plugins-library__meta" role="alert" data-state="failed">{error}</span>
              : <a className="plugins-library__meta" href={row.url} target="_blank" rel="noreferrer" title="Read it on GitHub">{row.meta}</a>}
          </span>
          <button type="button" className="plugins-library__action" aria-label={`${state === 'installed' ? 'Installed' : error ? 'Try again' : 'Install'}: ${row.name}`}
            disabled={state === 'installing' || state === 'installed'} onClick={() => install(row.id)}>
            {state === 'installing' ? 'Installing…' : state === 'installed' ? 'Installed' : error ? 'Try again' : 'Install'}
          </button>
        </div></li>
      })}
    </ul>
  </section>
}

function PluginGroup({ title, rows, pick, single, expanded, googleAllowed, unavailable }: {
  title: string; rows: PluginRow[]; pick: (row: PluginRow) => void; single?: boolean; expanded?: boolean; googleAllowed: boolean; unavailable: string
}): ReactElement {
  const [showAll, setShowAll] = useState(false), id = useId()
  const limit = single ? 3 : 6, canExpand = !expanded && rows.length > limit
  return <section className="plugins-library__group" aria-labelledby={id}>
    <header><h2 id={id}>{title}</h2>
      {canExpand && <button type="button" aria-expanded={showAll} aria-label={`${showAll ? 'Show less' : 'Show all'}: ${title}`} onClick={() => setShowAll(!showAll)}>
        {showAll ? 'Show less' : 'Show all'}<T3Icon name={showAll ? 'chevronUp' : 'chevronRight'} size={13} />
      </button>}
    </header>
    <ul className="plugins-library__rows" data-single={single || undefined}>
      {(canExpand && !showAll ? rows.slice(0, limit) : rows).map(row => {
        const googleBlocked = row.target === 'google' && !googleAllowed
        const action = row.target === 'hosted' && unavailable ? 'Details' : row.action
        return <li key={`${row.target}:${row.id}`}>
          <button type="button" className="plugins-library__row" onClick={() => pick(row)} disabled={googleBlocked || (!!unavailable && row.target !== 'hosted')}
            data-connector={row.target === 'hosted' ? row.id : undefined} aria-haspopup={row.target === 'hosted' ? 'dialog' : undefined}>
            <PluginMark id={row.id} name={row.name} size={28} kind={row.kind} />
            <span className="plugins-library__copy"><span className="plugins-library__name">{row.name}</span>
              <span className="plugins-library__description" title={row.description}>{row.description}</span>
              <span className="plugins-library__meta" data-state={row.state}>{googleBlocked ? 'Built-in · Google setup on local macOS Desktop' : row.meta}</span>
            </span>
            <span className="plugins-library__action">{action}</span>
          </button>
        </li>
      })}
    </ul>
  </section>
}

function AddMenu({ onNavigate, disabled }: Pick<LibraryProps, 'onNavigate'> & { disabled: boolean }): ReactElement {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null), menu = useRef<HTMLDivElement>(null)
  const dismiss = () => { setOpen(false); trigger.current?.focus() }
  useDismissHandlers(open, [trigger, menu], () => setOpen(false), { onEscape: dismiss })
  useFixedPlacement(open, trigger, menu, (anchor, popup) => {
    const { left, top } = clampSidebarPopoverPosition({ anchor: anchor.getBoundingClientRect(), popup: popup.getBoundingClientRect(), viewport: { width: window.innerWidth, height: window.innerHeight } })
    Object.assign(popup.style, { left: `${left}px`, top: `${top}px` })
  }, { onPlace: popup => popup.querySelector('button')?.focus() })
  return <>
    <button className="plugins-library__add" type="button" ref={trigger} aria-haspopup="menu" aria-expanded={open} disabled={disabled}
      onClick={() => setOpen(!open)} onKeyDown={e => { if (e.key === 'ArrowDown') { e.preventDefault(); setOpen(true) } }}>
      <T3Icon name="plus" size={15} />Add<T3Icon name="chevronDown" size={12} />
    </button>
    {open && <PickerPortal><div ref={menu} className="plugins-library__menu" role="menu" aria-label="Add plugin"
      onKeyDown={e => { if (e.key === 'Tab') dismiss(); else moveMenuFocus(e, e.currentTarget) }}>
      {([['plugins', 'layers', 'Install local plugin'], ['mcp', 'server', 'Add MCP server'], ['creator', 'squarePen', 'Create a plugin']] as const).map(([target, icon, label]) =>
        <button type="button" key={target} role="menuitem" tabIndex={-1} onClick={() => { dismiss(); onNavigate(target) }}><T3Icon name={icon} size={16} />{label}</button>)}
    </div></PickerPortal>}
  </>
}

export function ConnectorDetails({ connector, connection, busy, error, unavailable, onAction, onClose, onManage }: {
  connector: McpConnector; connection: Connection | undefined; busy: boolean; error: string; unavailable: string
  onAction: (action: ConnectorAction) => void; onClose: () => void; onManage?: () => void
}): ReactElement {
  const { name, id, provider, description, auth, readonlyUrl, keyUrl, app, docs, example } = connector
  const [confirm, setConfirm] = useState(false), [linkError, setLinkError] = useState('')
  const state = connection?.state, installed = connection?.installed, pending = state === 'pending', connected = state === 'connected'
  const progress = {
    preparing: `Connecting to ${name}…`, consent: 'Approve access in your browser. This window updates automatically.',
    exchange: `Verifying ${name} access…`, discovery: 'Checking available tools…', saving: 'Saving your connection…',
  }[connection?.stage ?? 'preparing']
  const password = useRef<HTMLInputElement>(null), readOnly = useRef<HTMLInputElement>(null)
  const title = useId(), tools = connection?.tools ?? []
  const openLink = async (url: string) => {
    setLinkError('')
    try {
      if (new URL(url).protocol !== 'https:' || !window.xerxes.openExternal || await window.xerxes.openExternal(url) === false) setLinkError('Could not open the link in your browser')
    } catch { setLinkError('Could not open the link in your browser') }
  }
  const failure = error || connection?.error || linkError
  // Not a secret, so it stays readable and survives a failed try.
  const clientId = <input ref={password} className="input" name="client_id" autoComplete="off" spellCheck={false} disabled={busy} required={!installed}
    aria-label="Client ID" placeholder="1234567890.1234567890123" pattern="\s*\d{5,24}\.\d{5,24}\s*" title="Two numbers with a dot between them, such as 1234567890.1234567890123" />
  const dialog = <ModalShell open labelledBy={title} className="action-dialog plugins-library__dialog" backdropClass="atelier action-dialog-layer plugins-library__backdrop" onClose={onClose}>
    <header><PluginMark id={id} name={name} size={32} /><div><h2 id={title}>{name}</h2><span>{onManage ? 'Custom MCP server' : `${provider} · Hosted connector`}</span></div>
      <button type="button" className="action-dialog__close" aria-label="Close details" onClick={onClose}><T3Icon name="close" size={15} /></button>
    </header>
    {!onManage && <><p>{description}</p><p>Private local Desktop chats only. Tool requests go to {provider}.</p></>}
    <p role="status" data-state={state}>{unavailable || (pending ? progress : connected && connection?.error ? 'Previous connection still active' : state ? stateLabel[state] : 'Not connected')}</p>
    {failure && <p className="studio-error" role="alert">{failure}</p>}
    {onManage ? <footer><button type="button" className="btn" onClick={onManage}>Manage MCP server</button></footer> : <>
    {!pending && <><h3>Tools</h3>
    {tools.length ? <details open={tools.length <= 6}><summary>{toolCount(tools.length)}</summary><ul>{tools.map(tool => <li key={tool}><code>{tool}</code></li>)}</ul></details>
      : <p>{connected ? 'No tools reported by this server' : 'Connect to see the tools available to Xerxes'}</p>}</>}
    <h3>Try asking</h3><p className="plugins-library__example">{example || `What can you help me do with ${name}?`}</p>
    {!unavailable && <div className="plugins-library__links">
      {docs && <button type="button" onClick={() => void openLink(docs)}>Documentation</button>}
      {keyUrl && <button type="button" onClick={() => void openLink(keyUrl)}>Get an API key</button>}
    </div>}
    {!unavailable && <form onSubmit={event => {
      event.preventDefault()
      if (pending || busy) return
      const action = connectAction(connector, !!installed, password.current, !!readOnly.current?.checked)
      if (action) onAction(action)
    }}>
      {!pending && auth === 'key' && <label className="plugins-library__key">{installed ? 'Replace API key (optional)' : 'API key'}
        <input ref={password} className="input" name="key" type="password" autoComplete="off" required={!installed} pattern=".*\S.*" spellCheck={false} disabled={busy} />
      </label>}
      {!pending && app && !installed && <><h3>Set up once</h3>
        <p>{name} only accepts apps made in your own workspace. After this, connecting is just approving in your browser.</p>
        <ol className="plugins-library__steps">
          <li>Create the app. {name} opens with everything filled in.<button type="button" className="btn" onClick={() => void openLink(app.createUrl)}>Create the {name} app</button></li>
          <li>Copy the Client ID from the page that opens next, under App Credentials.{clientId}</li>
          <li>Choose Connect and approve access. Some workspaces ask an admin first.</li>
        </ol></>}
      {!pending && app && installed && <label className="plugins-library__key">Client ID (only to use a different app){clientId}</label>}
      {!pending && readonlyUrl && <label className="plugins-library__readonly"><input ref={readOnly} key={String(connection?.readonly)} type="checkbox" name="readonly" defaultChecked={connection?.readonly ?? false} disabled={busy} />Read-only access</label>}
      <footer aria-busy={busy}>
        {installed && !pending && <button type="button" className="btn" disabled={busy} onClick={() => {
          if (password.current) password.current.value = ''
          setConfirm(true)
        }}>Disconnect…</button>}
        {pending ? connection?.stage !== 'saving' && <button type="button" className="btn" disabled={busy} onClick={() => onAction({ action: 'cancel', id })}>{busy ? 'Cancelling…' : auth === 'oauth' ? 'Cancel sign-in' : 'Cancel'}</button>
          : <button type="submit" className="btn btn--solid" disabled={busy}>{busy ? 'Working…' : state === 'failed' ? 'Retry' : installed ? 'Reconnect' : 'Connect'}</button>}
      </footer>
    </form>}
    {confirm && <ActionDialog title={`Disconnect ${name}?`} confirmLabel="Disconnect" destructive onCancel={() => setConfirm(false)}
      onConfirm={() => { setConfirm(false); onAction({ action: 'disconnect', id }) }}>
      <p>Xerxes will stop using this connection and its tools. You can connect again later.</p>
    </ActionDialog>}
    </>}
  </ModalShell>
  return typeof document === 'undefined' ? dialog : createPortal(dialog, document.body)
}
