// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { loadMcpConfig, parseMcpServerConfig } from '../src/mcp/config.js'
import { withTempDir } from './support/tempWorkspace.js'

const withConfig = (content: string | null, run: (path: string) => void) => withTempDir(async dir => {
  const path = join(dir, 'mcp.json')
  if (content !== null) await writeFile(path, content)
  run(path)
})

describe('loadMcpConfig', () => {
  test('a missing file means no servers and no warnings', () => withConfig(null, path => {
    expect(loadMcpConfig(path)).toEqual({ servers: [], warnings: [] })
  }))

  test('the list shape retains disabled servers for health discovery', () => withConfig(JSON.stringify({
    servers: [
      { name: 'filesystem', command: 'npx', args: ['-y', 'mcp-fs'] },
      { name: 'github', url: 'https://mcp.example.com', transport: 'streamable_http' },
      { name: 'off', command: 'noop', enabled: false },
    ],
  }), path => {
    const cfg = loadMcpConfig(path)
    expect(cfg.servers.map(s => s.name)).toEqual(['filesystem', 'github', 'off'])
    expect(cfg.servers[2]?.enabled).toBe(false)
    expect(cfg.warnings).toEqual([])
  }))

  test('the map shape is accepted with names folded in', () => withConfig(JSON.stringify({ filesystem: { command: 'npx' } }), path => {
    const cfg = loadMcpConfig(path)
    expect(cfg.servers).toHaveLength(1)
    expect(cfg.servers[0]?.name).toBe('filesystem')
  }))

  test('invalid entries become warnings; valid siblings still load', () => withConfig(JSON.stringify({
    servers: [{ command: 'npx' }, { name: 'broken' }, { name: 'good', command: 'noop' }, 'not an object'],
  }), path => {
    const cfg = loadMcpConfig(path)
    expect(cfg.servers.map(s => s.name)).toEqual(['good'])
    expect(cfg.warnings).toHaveLength(3)
    expect(cfg.warnings.some(w => w.includes("'broken'"))).toBe(true)
  }))

  test('malformed JSON is one actionable warning, not a crash', () => withConfig('{ nope', path => {
    const cfg = loadMcpConfig(path)
    expect(cfg.servers).toEqual([])
    expect(cfg.warnings[0]).toContain('not valid JSON')
  }))
})

describe('MCP configuration boundary', () => {
  test.each([
    { enabled: 'false' }, { allowPrivateNetwork: 'true' }, { args: [123] }, { env: { TOKEN: 42 } },
    { headers: { Authorization: ['secret'] } }, { timeoutMs: 0 }, { timeoutMs: 2 ** 32 }, { transport: 'http' },
    { protocolVersion: 42 }, { clientInfo: { name: 'fixture', version: 42 } }, { clientCapabilities: [] },
    { enable: false }, { command: 'bad\0command' },
  ])('rejects malformed settings before transport construction: %j', fields => {
    expect(parseMcpServerConfig({ name: 'fixture', command: 'bun', ...fields }).ok).toBe(false)
  })

  test('requires an explicit compatible transport and validates endpoints without echoing credentials', () => {
    expect(parseMcpServerConfig({ name: 'fixture', url: 'https://example.com' }).ok).toBe(false)
    for (const url of ['file:///private', 'https://user:private-secret@example.com', 'not a URL']) {
      const res = parseMcpServerConfig({ name: 'fixture', transport: 'streamable_http', url })
      expect(res.ok).toBe(false)
      expect(JSON.stringify(res)).not.toContain('private-secret')
    }
    expect(parseMcpServerConfig({ name: ' fixture ', transport: 'streamable_http', url: 'http://127.0.0.1/mcp', allowPrivateNetwork: true, headers: { Authorization: 'Bearer private-secret' } }))
      .toMatchObject({ ok: true, config: { name: 'fixture', allowPrivateNetwork: true } })
  })

  test('malformed JSON diagnostics never quote the credential-bearing source', () => withConfig('{"env":{"TOKEN":"private-parse-secret"}, missing-colon}', path => {
    const res = loadMcpConfig(path)
    expect(res.servers).toEqual([])
    expect(res.warnings).toHaveLength(1)
    expect(res.warnings[0]).not.toContain('private-parse-secret')
  }))

  test('invalid entries preserve valid siblings and disabled settings are validated', () => withConfig(JSON.stringify([
    { name: 'bad', command: 'bun', enabled: 'false', env: { TOKEN: 'private-value' } },
    { name: 'valid', command: 'bun', enabled: false },
  ]), path => {
    const res = loadMcpConfig(path)
    expect(res.servers.map(s => s.name)).toEqual(['valid'])
    expect(res.warnings[0]).toContain('enabled must be a boolean')
    expect(res.warnings[0]).not.toContain('private-value')
  }))
})
