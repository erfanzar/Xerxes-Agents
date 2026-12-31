// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { ConnectorDetails, PluginsLibrary } from '../src/desktop/renderer/PluginsLibrary.js'
import {
  connectAction, connectorAccess, connectorRequests, libraryRows, matchPlugins, parseConnections, type Connection,
} from '../src/desktop/renderer/pluginLibrary.js'
import { MCP_CONNECTORS } from '../src/client/mcpConnectorCatalog.js'
import { store, type Snapshot } from '../src/desktop/renderer/store.js'

const noop = () => {}
const local: Snapshot = { ...store.getSnapshot(), connection: 'online', storageScope: '', noWorkspace: false }
const skill = { name: 'review-a-very-long-database-migration-with-care', description: 'Check the queries', tags: ['sql'] }
const linear = MCP_CONNECTORS.find(c => c.id === 'linear')!
const status: Connection = { id: 'linear', installed: true, state: 'connected', tools: ['list_issues'], readonly: true }
const pending: Connection = { id: 'linear', installed: false, state: 'pending', tools: [] }
const render = (snap = local) => renderToStaticMarkup(<PluginsLibrary snap={snap} skills={[skill]} onNavigate={noop} onSkill={noop} onSkillsChanged={noop} />)

describe('Plugins library', () => {
  test('one search and browsable sections, with Linear first, built-in Google services and the real skill', () => {
    const html = render()
    expect(html).toMatch(/^<div class="plugins-library" role="region" aria-labelledby="([^"]+)"[^>]*>.*<h1 id="\1">Plugins<\/h1>/)
    expect(html).toContain('id="workspace-page-description"')
    expect(html).not.toContain('studio-form')
    expect(html.match(/type="search"/g)).toHaveLength(1)
    for (const label of ['Plugins', 'Search plugins', 'All', 'Connectors', 'Skills', 'Hooks', 'All categories', 'Add', 'Show all', 'Gmail', 'Google Calendar', 'Built-in', skill.name]) expect(html).toContain(label)
    const headings = ['Your plugins', 'Featured connectors', 'Linear', 'Skills you have'].map(s => html.indexOf(s))
    expect(headings[0]).toBeGreaterThan(0)
    expect(headings).toEqual([...headings].sort((a, b) => a - b))
    expect(html).not.toContain('type="password"')
    expect(html).not.toContain('<img src="http')
  })

  test('remote, unknown, switching, offline and VS Code scopes cannot start local actions', () => {
    expect(connectorAccess(local, false)).toBe('')
    const { storageScope: _scope, ...unknownHost } = local
    for (const snap of [{ ...local, storageScope: 'ssh:work' }, unknownHost, { ...local, navigating: 'fresh' as const }]) expect(connectorAccess(snap, false)).toBeTruthy()
    expect(connectorAccess(local, true)).toBeTruthy()
    expect(render({ ...local, storageScope: 'ssh:work' })).toContain('local')
    const offline = render({ ...local, connection: 'offline' })
    expect(offline).toContain('Offline')
    expect(offline).toContain('>Details<')
    expect(offline).not.toContain('>Connect<')
    expect(offline).toMatch(/<button[^>]+disabled=""[^>]*>MCP servers<\/button>/)
    expect(offline.split('<button').find(fragment => fragment.includes(skill.name))?.split('>')[0]).toContain('disabled=""')
    expect(offline).not.toMatch(/<input[^>]*type="search"[^>]*disabled/)
  })

  test('a manually configured connector ID wins even when disabled or also returned by hosted status', () => {
    for (const name of ['linear', 'Linear']) for (const connections of [[], [status], [pending]]) {
      const rows = libraryRows({ connections, google: null, plugins: [], skills: [], servers: [
        { name, source: 'project', connected: false, tools: 0, resources: 0, prompts: 0, live: false, pending: false, enabled: false, saved: true },
      ] })
      const matches = rows.filter(r => r.id.toLowerCase() === 'linear')
      expect(matches).toHaveLength(1)
      expect(matches[0]).toMatchObject({ name: 'Linear', target: 'mcp', installed: true, state: 'disabled', action: 'Manage' })
      expect(matches[0]).not.toHaveProperty('connector')
      expect(matchPlugins(rows, 'roadmap', 'Connectors', '')).toContain(matches[0])
    }
    const manual = renderToStaticMarkup(<ConnectorDetails connector={linear} connection={undefined} busy={false} error=""
      unavailable="Managed in MCP server settings" onManage={noop} onAction={noop} onClose={noop} />)
    expect(manual).toContain('Manage MCP server')
    expect(manual).not.toContain('<form')
    expect(manual).not.toContain(linear.description)
  })

  test('joins installed sources without granting connector management to manually configured MCP servers', () => {
    const rows = libraryRows({ connections: [status], google: { ok: true, configured: true, gmail: 'connected', calendar: 'disconnected' },
      plugins: [{ name: 'My plugin', enabled: false }], servers: [{ name: 'private', connected: true, tools: 4, resources: 0, prompts: 0, live: true, pending: false, enabled: true, saved: true }], skills: [skill] })
    expect(rows.filter(r => r.installed).map(r => r.name).sort()).toEqual(['Gmail', 'Linear', 'My plugin', 'private'])
    expect(rows.find(r => r.name === 'private')?.target).toBe('mcp')
    expect(rows.find(r => r.name === 'My plugin')?.meta).toContain('Disabled')
    expect(rows.filter(r => r.name === 'Linear')).toHaveLength(1)
    const result = matchPlugins(rows, ' SQL ', 'Skills', '')[0]
    expect(result?.kind === 'skill' && result.skill).toBe(skill)
    expect(matchPlugins(rows, 'sql', 'Connectors', '').some(r => r.kind === 'skill')).toBe(false)
    expect(matchPlugins(rows, 'linear', 'All', linear.category).map(r => r.name)).toContain('Linear')
    expect(matchPlugins(rows, 'roadmap', 'Connectors', '').map(r => r.name)).toContain('Linear')
    expect(matchPlugins(rows, 'linear', 'All', 'no such category')).toHaveLength(0)
    expect(matchPlugins(rows, 'private', 'Skills', '')).toEqual([])
  })

  test('detail controls reflect connection state, scopes, real tools and sample prompts', () => {
    const detail = (connection?: Connection, connector = linear, unavailable = '') => renderToStaticMarkup(
      <ConnectorDetails connector={connector} connection={connection} busy={false} error="" unavailable={unavailable} onAction={noop} onClose={noop} />,
    )
    expect(detail()).toContain('Read-only')
    expect(detail()).toContain('Private local Desktop chats')
    expect(detail(status)).toContain('list_issues')
    expect(detail(status)).toContain('Disconnect')
    expect(detail(status)).toContain('Try asking')
    expect(detail(pending)).toContain('Cancel')
    expect(detail(pending)).not.toContain('Complete sign-in in your browser')
    expect(detail(pending)).toContain('Connecting to Linear')
    expect(detail({ ...pending, stage: 'consent' })).toContain('Approve access in your browser')
    expect(detail({ ...pending, stage: 'exchange' })).toContain('Verifying Linear access')
    expect(detail({ ...pending, stage: 'discovery' })).toContain('Checking available tools')
    expect(detail({ ...pending, stage: 'discovery' })).not.toContain('Connect to see the tools')
    expect(detail({ ...status, error: 'Access was denied' })).toContain('Previous connection still active')
    expect(detail({ ...pending, stage: 'saving' })).toContain('Saving your connection')
    expect(detail({ ...pending, stage: 'saving' })).not.toContain('Cancel sign-in')
    expect(detail({ ...status, state: 'expired' })).toContain('Reconnect')
    expect(detail({ ...pending, state: 'failed', error: 'Consent denied' })).toContain('Retry')
    expect(detail({ ...pending, state: 'failed', error: 'Consent denied' })).toContain('Consent denied')
    const slack = MCP_CONNECTORS.find(c => c.id === 'slack')!
    expect(detail(undefined, slack)).toContain('Create the Slack app')
    expect(detail(undefined, slack)).toContain('name="client_id"')
    expect(detail(undefined, slack)).not.toMatch(/API key|type="password"/)
    expect(detail({ ...status, id: 'slack' }, slack)).toContain('only to use a different app')
    expect(detail({ ...status, id: 'slack' }, slack)).not.toContain('Create the Slack app')
    expect(detail({ ...pending, id: 'slack' }, slack)).not.toContain('client_id')
    expect(detail(undefined, slack, 'Offline')).not.toContain('client_id')
    const keyed = MCP_CONNECTORS.find(c => c.id === 'github')!
    const form = detail(undefined, keyed)
    expect(form).toContain('API key')
    expect(form).toContain('Private local Desktop chats')
    expect(form).toContain('type="password"')
    expect(form).toContain('autoComplete="off"')
    expect(detail(undefined, keyed, 'Offline')).not.toContain('type="password"')
    expect(detail(undefined, keyed, 'Offline')).not.toContain('Get an API key')
    expect(detail({ ...pending, id: keyed.id }, keyed)).not.toContain('sign-in in your browser')
    expect(detail({ ...status, id: keyed.id }, keyed)).toContain('Replace API key')
  })
})

describe('local connector management', () => {
  test('clears only the secret, keeps read-only selected, and never forwards a key to OAuth or public servers', () => {
    const key = { value: '  test-only  ' }
    const keyed = MCP_CONNECTORS.find(c => c.id === 'github')!
    expect(connectAction(keyed, false, key, true)).toEqual({ action: 'connect', id: 'github', key: 'test-only', readonly: true })
    expect(key.value).toBe('')
    expect(connectAction(keyed, false, key, true)).toBeNull()
    expect(connectAction(keyed, true, key, true)).toEqual({ action: 'reconnect', id: 'github', readonly: true })
    expect(connectAction(linear, true, { value: 'unrelated' }, true)).toEqual({ action: 'reconnect', id: 'linear', readonly: true })
    const slack = MCP_CONNECTORS.find(c => c.id === 'slack')!, client = { value: ' 2141029472.691202649728 ' }
    expect(connectAction(slack, false, client, false)).toEqual({ action: 'connect', id: 'slack', client_id: '2141029472.691202649728' })
    expect(client.value).toContain('2141029472.691202649728')
    expect(connectAction(slack, false, { value: ' ' }, false)).toBeNull()
    expect(connectAction(slack, true, { value: '' }, false)).toEqual({ action: 'reconnect', id: 'slack' })
    const open = MCP_CONNECTORS.find(c => c.id === 'deepwiki')!
    expect(connectAction(open, false, { value: 'unrelated' }, true)).toEqual({ action: 'connect', id: 'deepwiki' })
  })

  test('validates wire states, retains only the status contract, and rejects duplicate or malformed records', () => {
    expect(parseConnections({ ok: true, connections: [{ ...status, key: 'discard' }] })).toEqual([status])
    expect(parseConnections({ ok: true, connections: [{ ...pending, stage: 'consent' }] })).toEqual([{ ...pending, stage: 'consent' }])
    for (const row of [{ ...status, installed: false }, { ...status, tools: [] }, { ...status, tools: [''] }]) {
      expect(() => parseConnections({ ok: true, connections: [row] })).toThrow('Invalid connector status')
    }
    expect(() => parseConnections({ ok: true, connections: [{ ...pending, stage: 'arbitrary text' }] })).toThrow()
    expect(() => parseConnections({ ok: false, error: 'Not available' })).toThrow('Not available')
    for (const connections of [null, [status, status], [{ ...status, state: 'enabled' }], [{ ...status, tools: [42] }], [{ ...status, installed: 1 }], [{ ...status, readonly: 'yes' }]]) {
      expect(() => parseConnections({ ok: true, connections })).toThrow()
    }
  })

  test('a cancelled sign-in supersedes an in-flight poll; overlapping mutations and stale replies are dropped', async () => {
    const poll = Promise.withResolvers<unknown>(), cancel = Promise.withResolvers<unknown>()
    const actions: string[] = [], updates: Connection[][] = []
    const requests = connectorRequests(async params => {
      actions.push(params.action)
      return params.action === 'status' ? poll.promise : cancel.promise
    }, () => true, connections => updates.push(connections))
    const stale = requests.run({ action: 'status' })
    const fresh = requests.run({ action: 'cancel', id: 'linear' })
    await requests.run({ action: 'connect', id: 'linear' })
    cancel.resolve({ ok: true, connections: [] }); await fresh
    poll.resolve({ ok: true, connections: [pending] }); await stale
    expect(actions).toEqual(['status', 'cancel'])
    expect(updates).toEqual([[]])
  })

  test('never dispatches to a stale session or exposes a key reflected by a failed request', async () => {
    let current = true, count = 0
    const updates: Connection[][] = []
    const requests = connectorRequests(async () => { count++; current = false; return { ok: true, connections: [status] } }, () => current, rows => updates.push(rows))
    await requests.run({ action: 'status' }); await requests.run({ action: 'status' })
    expect(count).toBe(1)
    expect(updates).toEqual([])
    const denied = connectorRequests(async () => ({ ok: false, error: 'invalid test-secret' }), () => true, noop)
    await expect(denied.run({ action: 'connect', id: 'test', key: 'test-secret' })).rejects.toThrow('Check your API key')
    const reflected = connectorRequests(async () => ({ ok: true, connections: [{ ...status, state: 'failed', error: 'invalid test-secret' }] }), () => true, rows => updates.push(rows))
    await reflected.run({ action: 'connect', id: 'test', key: 'test-secret' })
    expect(updates[0]?.[0]?.error).toBe('Check your API key and try again')
  })
})
