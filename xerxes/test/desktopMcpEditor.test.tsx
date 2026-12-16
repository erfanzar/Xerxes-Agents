// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { McpEditor, McpFields, McpServerRow, saveMcpServer, mcpServerParams, readMcpSettings } from '../src/desktop/renderer/McpEditor.js'

const revision = 'a'.repeat(64), settings = { revision, names: ['disabled'] }
const form = (fields: Record<string, string> = {}): FormData => {
  const data = new FormData()
  for (const [k, v] of Object.entries({ name: ' new ', transport: 'stdio', command: 'bun', ...fields })) data.set(k, v)
  return data
}

test('MCP editor starts without saved data and gates submission on settings', () => {
  const html = renderToStaticMarkup(<McpEditor sessionKey="active" active={['hidden']} cancel={() => {}} saved={() => {}} />)
  for (const label of ['Add MCP server', 'stdio', 'Streamable HTTP', 'SSE', 'Executable', 'Arguments', 'Environment variable', 'type="password"', 'Timeout', 'Cancel', 'Loading MCP settings']) expect(html).toContain(label)
  expect(html).toMatch(/disabled="">Save server/)
  expect(html).not.toContain('hidden')
})

test('MCP create uses only revision and names from the active session and sends a create-only stdio patch', async () => {
  const calls: unknown[] = []
  const bridge = { call: async (method: string, params?: Record<string, unknown>) => {
    calls.push([method, params])
    return method === 'mcp.settings.get' ? { ok: true, revision, servers: [{ name: 'disabled', enabled: false, env: { KEY: 'private' } }] } : { ok: true, revision: 'b'.repeat(64), warnings: [] }
  } }
  const view = await readMcpSettings(bridge, 'active')
  expect(view).toEqual(settings)
  const params = mcpServerParams(form({ args: 'run\nfile with spaces.ts\n', key: 'API_KEY', value: 'a=b', timeoutMs: '123', url: 'https://ignored', allowPrivateNetwork: 'on' }), view, [])
  expect(await saveMcpServer(bridge, 'active', params)).toBe('MCP server saved.')
  expect(calls).toEqual([
    ['mcp.settings.get', { session_key: 'active' }],
    ['mcp.settings.save', { session_key: 'active', revision, name: 'new', create: true, changes: { transport: 'stdio', command: 'bun', args: ['run', 'file with spaces.ts'], env: { API_KEY: 'a=b' }, timeoutMs: 123 } }],
  ])
})

test('MCP remote transports omit local fields, default timeout and private network overrides', () => {
  for (const transport of ['sse', 'streamable_http']) {
    const url = 'https://example.com/mcp'
    const data = form({ transport, url, key: 'Authorization', value: 'Bearer credential', args: 'ignored' })
    expect(mcpServerParams(data, settings, []).changes).toEqual({ transport, url, headers: { Authorization: 'Bearer credential' } })
    data.set('allowPrivateNetwork', 'on')
    expect(mcpServerParams(data, settings, []).changes).toMatchObject({ allowPrivateNetwork: true })
    data.append('key', 'authorization'); data.append('value', 'duplicate')
    expect(() => mcpServerParams(data, settings, [])).toThrow('unique')
  }
})

test('MCP invalid inputs and duplicate configured or runtime names fail before save', () => {
  const invalid: Record<string, string>[] = [
    { name: ' disabled ' }, { name: 'runtime' }, { name: '' }, { name: 'a'.repeat(129) }, { command: ' ' }, { args: 'arg\0' }, { transport: 'other' },
    { key: 'A=B', value: 'x' }, { key: '__proto__', value: 'x' }, { key: '', value: 'missing key' }, { timeoutMs: '0' }, { timeoutMs: '1.5' }, { timeoutMs: '2147483648' },
    { transport: 'sse', url: 'https://user:pass@example.com' }, { transport: 'sse', url: 'file:///path' }, { transport: 'sse', url: '/path' },
    { transport: 'streamable_http', url: 'https://example.com', key: 'bad header', value: 'x' },
    { transport: 'sse', url: 'https://example.com/mcp#fragment' },
  ]
  for (const fields of invalid) expect(() => mcpServerParams(form(fields), settings, ['runtime'])).toThrow()
})

test('MCP malformed settings, stale revisions and unconfirmed saves fail closed without echoing credentials or auto-retrying', async () => {
  await expect(readMcpSettings({ call: async () => ({ ok: true, revision: '', servers: [] }) }, 'active')).rejects.toThrow()
  let attempts = 0
  const bridge = { call: async () => { attempts++; return { ok: false, error: 'MCP settings changed; reload before saving' } } }
  await expect(saveMcpServer(bridge, 'active', {})).rejects.toThrow('Reload settings')
  expect(attempts).toBe(1)
  await expect(saveMcpServer({ call: async () => ({ ok: false, error: 'MCP settings host unavailable' }) }, 'active', {})).rejects.toThrow('Connect to a daemon')
  await expect(saveMcpServer({ call: async () => { throw new Error('PRIVATE') } }, 'active', {})).rejects.toThrow(/^Could not confirm[^P]+$/)
  await expect(saveMcpServer({ call: async () => ({}) }, 'active', {})).rejects.toThrow('Could not confirm')
  expect(await saveMcpServer({ call: async () => ({ ok: true, warnings: ['Settings saved, but tool inventory refresh failed; restart the daemon'] }) }, 'active', {})).toContain('Server saved. Restart')
})

test('MCP candidate failure gives fixed correction guidance and permits a manual retry only for a confirmed noncommit', async () => {
  const draft = form({ args: '~/fixture/mcp-cli.js', key: 'API_KEY', value: 'synthetic-secret' })
  const params = mcpServerParams(draft, settings, [])
  const response = { ok: false, code: 'mcp_candidate_failed', error: 'synthetic-secret' }
  const calls: unknown[] = []
  const bridge = { call: async (_method: string, patch?: Record<string, unknown>) => {
    calls.push(patch)
    return calls.length === 1 ? response : { ok: true, revision }
  } }
  await expect(saveMcpServer(bridge, 'active', params)).rejects.toMatchObject({
    retry: true, message: 'Server didn’t start or respond. Check the executable, argument paths and environment variables, then try again. Nothing was saved.',
  })
  expect(calls).toHaveLength(1)
  draft.set('args', '/fixture/mcp-cli.js')
  expect(await saveMcpServer(bridge, 'active', mcpServerParams(draft, settings, []))).toBe('MCP server saved.')
  expect(calls[1]).toMatchObject({ revision, changes: { args: ['/fixture/mcp-cli.js'], env: { API_KEY: 'synthetic-secret' } } })

  for (const transport of ['sse', 'streamable_http']) {
    const remote = mcpServerParams(form({ transport, url: 'https://example.invalid/mcp', key: 'Authorization', value: 'synthetic-secret' }), settings, [])
    await expect(saveMcpServer({ call: async () => response }, 'active', remote)).rejects.toMatchObject({
      retry: true, message: 'Server didn’t respond as expected. Check the URL, headers and network access, then try again. Nothing was saved.',
    })
  }

  const spoofed = Object.assign(new Error('MCP settings changed; reload before saving — synthetic-secret'), { code: response.code })
  for (const call of [
    async () => { throw spoofed },
    async () => ({ ok: false, error: 'mcp_candidate_failed: synthetic-secret' }),
    async () => ({ kind: 'error', ...response }),
    async () => ({ code: 'mcp_candidate_failed' }),
  ]) {
    await expect(saveMcpServer({ call }, 'active', params)).rejects.toMatchObject({
      retry: false, message: 'Could not confirm the save. Check the daemon connection and settings file, then reload settings before retrying.',
    })
  }
})

test('edit preloads safe settings and uses per-key patches without sending saved values back', async () => {
  const bridge = { call: async (_: string, params?: Record<string, unknown>) => {
    expect(params).toEqual({ edit_name: 'remote' })
    return { ok: true, revision, servers: [{
      name: 'remote', enabled: false, transport: 'streamable_http', timeout_ms: 4500, allow_private_network: true,
      configured_fields: ['url', 'headers'], env_keys: [], header_keys: ['Authorization', 'X-Region', 'X-Other'],
    }] }
  } }
  const settings = await readMcpSettings(bridge, '', 'remote')
  const html = renderToStaticMarkup(<McpFields edit={settings.edit!} />)
  for (const fragment of ['value="remote"', 'value="4500"', 'aria-checked="true" aria-label="Allow private network access"', 'name="allowPrivateNetwork" value="on"', 'Authorization · set', 'X-Region · set', 'Server URL · set', 'Clear']) expect(html).toContain(fragment)
  expect(html).toMatch(/<input type="radio"(?=[^>]*value="streamable_http")[^>]*checked=""/)
  const data = form({ transport: 'streamable_http', timeoutMs: '4500', allowPrivateNetwork: 'on', 'headers-0': '' })
  expect(mcpServerParams(data, settings, ['remote'])).toEqual({ name: 'remote', revision, changes: {} })
  data.set('headers-0', 'replacement')
  data.set('clear-headers-1', 'on')
  data.set('key', 'X-Added')
  data.set('value', 'new')
  data.set('timeoutMs', '')
  data.delete('allowPrivateNetwork')
  expect(mcpServerParams(data, settings, [])).toEqual({
    revision, name: 'remote', changes: { timeoutMs: null, allowPrivateNetwork: false },
    secret_changes: { headers: { Authorization: 'replacement', 'X-Region': null, 'X-Added': 'new' } },
  })
  data.set('key', 'authorization')
  expect(() => mcpServerParams(data, settings, [])).toThrow('unique')
})

test('stdio edit distinguishes unchanged, replaced and cleared launch fields and variables', async () => {
  const settings = await readMcpSettings({ call: async () => ({ ok: true, revision, servers: [{
    name: 'local', enabled: true, transport: 'stdio', timeout_ms: null, allow_private_network: false,
    configured_fields: ['command', 'args', 'env'], env_keys: ['TOKEN', 'SECOND'], header_keys: [],
  }] }) }, 'key', 'local')
  const html = renderToStaticMarkup(<McpFields edit={settings.edit!} />)
  for (const fragment of ['TOKEN · set', 'Clear arguments', 'Executable · set', 'type="password"']) expect(html).toContain(fragment)
  const data = form({ command: '' })
  expect(mcpServerParams(data, settings, [])).toEqual({ revision, name: 'local', changes: {} })
  data.set('clearArgs', 'on')
  data.set('env-0', 'replacement')
  data.set('clear-env-1', 'on')
  expect(mcpServerParams(data, settings, [])).toEqual({ revision, name: 'local', changes: { args: null }, secret_changes: { env: { TOKEN: 'replacement', SECOND: null } } })
  expect(mcpServerParams(form({ transport: 'sse', url: 'https://example.invalid' }), settings, []).changes)
    .toEqual({ command: null, transport: 'sse', url: 'https://example.invalid' })
})

test('only saved user rows have management controls and removal requires a distinct confirmation', () => {
  const render = (source: 'user' | 'project' | 'runtime', enabled = true, confirming = false) => renderToStaticMarkup(
    <McpServerRow row={{ source, name: 'example', enabled, saved: source !== 'runtime', live: true, pending: false, connected: enabled, tools: 1, resources: 0, prompts: 0 }}
      summary="fixture" confirming={confirming} disabled={false} edit={() => {}} confirm={() => {}} save={() => {}} />)
  for (const action of ['Edit', 'Remove']) expect(render('user')).toContain('>' + action + '<')
  expect(render('user')).toContain('role="switch" aria-checked="true" aria-label="Enable example"')
  expect(render('user', false)).toContain('role="switch" aria-checked="false" aria-label="Enable example"')
  expect(render('user')).not.toContain('Confirm removal')
  const removing = render('user', true, true)
  expect(removing).toContain('Confirm removal')
  expect(removing).toContain('Cancel')
  expect(removing).not.toContain('>Remove<')
  for (const other of [render('project'), render('runtime')]) {
    expect(other).toContain('Read-only')
    expect(other).not.toContain('<button')
  }
})

test('row saves target the sessionless manager without a fabricated chat key and ignore server text', async () => {
  const bridge = { call: async (method: string, params?: Record<string, unknown>) => {
    expect(method).toBe('mcp.settings.save')
    expect(params).toEqual({ revision, name: 'demo', remove: true })
    return { ok: true, revision: 'b'.repeat(64), server: null }
  } }
  expect(await saveMcpServer(bridge, '', { revision, name: 'demo', remove: true })).toContain('removed')
  await expect(saveMcpServer({ call: async () => ({ ok: false, error: 'MCP settings were not saved. Check file permissions, size and the settings lock.' }) }, '', {})).rejects.toThrow('Nothing was saved')
})
