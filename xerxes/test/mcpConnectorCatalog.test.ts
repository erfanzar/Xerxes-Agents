// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { CLIENT_ID, MCP_CONNECTORS, mcpConnector } from '../src/client/mcpConnectorCatalog.js'

describe('hosted MCP connector catalog', () => {
  test('lists distinct providers and resolves exact IDs, not search terms or arbitrary URLs', () => {
    expect(MCP_CONNECTORS.length).toBeGreaterThanOrEqual(40)
    for (const field of ['id', 'provider', 'url'] as const) {
      expect(new Set(MCP_CONNECTORS.map(entry => entry[field])).size).toBe(MCP_CONNECTORS.length)
    }
    for (const entry of MCP_CONNECTORS) {
      expect(entry.id).toMatch(/^[a-z][a-z0-9-]*$/)
      expect(mcpConnector(entry.id)).toBe(entry)
      for (const text of [entry.name, entry.provider, entry.description, entry.category]) {
        expect(text.trim().length).toBeGreaterThan(0)
      }
    }
    for (const id of ['gmail', 'google-calendar', 'Linear', ' linear', '__proto__', 'constructor', 'https://mcp.linear.app/mcp']) {
      expect(mcpConnector(id)).toBeUndefined()
    }
  })

  test('ships only HTTPS endpoints and sources, without credentials or transport fallbacks', () => {
    for (const entry of MCP_CONNECTORS) {
      for (const value of [entry.url, entry.docs, entry.readonlyUrl, entry.keyUrl]) {
        if (value === undefined) continue
        const url = new URL(value)
        expect(url.protocol).toBe('https:')
        expect(url.username + url.password).toBe('')
      }
      const server = new URL(entry.url)
      expect(server.search + server.hash).toBe('')
      expect(server.pathname).not.toMatch(/\/sse\/?$/)
      if (entry.readonlyUrl) {
        const read = new URL(entry.readonlyUrl)
        expect(read.origin).toBe(server.origin)
        expect(read.href).not.toBe(server.href)
        expect([...read.searchParams.keys()].every(key => ['readonly', 'read_only'].includes(key))).toBe(true)
      }
    }
  })

  test('keeps additional OAuth origins exact and separates key-based and public access', () => {
    for (const entry of MCP_CONNECTORS) {
      if (entry.auth !== 'oauth') {
        expect(entry.authOrigins).toBeUndefined()
        expect(entry.scopes).toBeUndefined()
      }
      for (const origin of entry.authOrigins ?? []) {
        expect(origin).toBe(new URL(origin).origin)
        expect(origin).toMatch(/^https:\/\/[a-z0-9.-]+$/)
        expect(origin).not.toBe(new URL(entry.url).origin)
      }
      if (entry.auth === 'key') {
        expect(entry.keyHeader ?? 'Authorization').toMatch(/^[A-Za-z0-9_-]+$/)
        expect(['', 'Bearer ']).toContain(entry.keyPrefix ?? 'Bearer ')
      } else {
        expect(entry.keyHeader).toBeUndefined()
        expect(entry.keyPrefix).toBeUndefined()
        expect(entry.keyUrl).toBeUndefined()
      }
    }
  })

  test('Slack connects through an app of the user\'s own that can only read', () => {
    const slack = mcpConnector('slack')
    expect(slack).toMatchObject({ auth: 'oauth', url: 'https://mcp.slack.com/mcp' })
    expect(MCP_CONNECTORS.filter(entry => entry.app).map(entry => entry.id)).toEqual(['slack'])
    const link = new URL(slack?.app?.createUrl ?? '')
    expect(link.origin + link.pathname).toBe('https://api.slack.com/apps')
    expect(link.searchParams.get('new_app')).toBe('1')
    const manifest = JSON.parse(link.searchParams.get('manifest_json') ?? '')
    expect(manifest.settings.is_mcp_enabled).toBeTrue()
    // A public client: no secret to hand over, and only this computer can receive the callback.
    expect(manifest.oauth_config.pkce_enabled).toBeTrue()
    expect(manifest.oauth_config.redirect_urls).toEqual([`http://localhost:${slack?.app?.port}/callback`])
    for (const url of [slack?.app?.authorizeUrl, slack?.app?.tokenUrl]) expect(slack?.authOrigins).toContain(new URL(url ?? '').origin)
    expect(manifest.oauth_config.scopes.bot).toBeUndefined()
    expect(manifest.oauth_config.scopes.user).toEqual(slack?.scopes)
    expect(CLIENT_ID.test('2141029472.691202649728')).toBeTrue()
    for (const other of ['A0123456789', 'xoxp-1-2', '2141029472', ' 2141029472.691202649728', '1.2']) expect(CLIENT_ID.test(other)).toBeFalse()
    for (const scope of manifest.oauth_config.scopes.user) expect(scope).toMatch(/^[a-z]+:(read|history)(\.[a-z]+)?$/)
  })

  test('pins featured server contracts and keeps read-only access on the same listing', () => {
    expect(MCP_CONNECTORS[0]?.id).toBe('linear')
    expect(mcpConnector('linear')).toMatchObject({
      auth: 'oauth', url: 'https://mcp.linear.app/mcp', readonlyUrl: 'https://mcp.linear.app/mcp/readonly',
      scopes: ['read', 'write'],
    })
    expect(mcpConnector('notion')).toMatchObject({ auth: 'oauth', url: 'https://mcp.notion.com/mcp' })
    expect(mcpConnector('github')).toMatchObject({ auth: 'key', url: 'https://api.githubcopilot.com/mcp/' })
    expect(mcpConnector('deepwiki')).toMatchObject({ auth: 'none', url: 'https://mcp.deepwiki.com/mcp' })
    expect(mcpConnector('stripe')?.authOrigins).toEqual(['https://access.stripe.com'])
    expect(mcpConnector('buildkite')?.readonlyUrl).toBe('https://mcp.buildkite.com/mcp/readonly')
    expect(mcpConnector('ref')).toMatchObject({ auth: 'key', keyHeader: 'x-ref-api-key', keyPrefix: '' })
    expect(mcpConnector('supabase')).toMatchObject({ auth: 'key', readonlyUrl: 'https://mcp.supabase.com/mcp?read_only=true' })
  })
})
