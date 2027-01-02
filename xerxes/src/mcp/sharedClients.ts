// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isDeepStrictEqual } from 'node:util'
import { MCPClient } from './client.js'
import type { MCPClientFactory, MCPClientPort } from './manager.js'
import type { MCPServerConfig } from './types.js'

interface Entry {
  readonly config: MCPServerConfig
  readonly client: Promise<MCPClientPort>
  connecting: Promise<MCPClientPort> | undefined
  live: MCPClientPort | undefined
  holders: number
}

/**
 * One connection per distinct server configuration, shared by every open project. A server is never told which
 * project it serves, so a copy per project only costs memory. Each project holds a lease, and the last one to let
 * go stops the server.
 */
export class SharedMcpClients {
  private readonly entries = new Set<Entry>()

  constructor(private readonly create: MCPClientFactory = config => new MCPClient(config)) {}

  /** A factory for one manager. Asking again for a connection it already had means a reconnect, which gets a new one. */
  factory(): MCPClientFactory {
    const had = new WeakSet<Entry>()
    return config => {
      let entry = [...this.entries].find(e => isDeepStrictEqual(e.config, config))
      // Other projects keep the old connection until they let go of it; nobody new joins it.
      if (entry && (had.has(entry) || entry.live?.connected === false)) { this.entries.delete(entry); entry = undefined }
      if (!entry) {
        entry = { config, client: Promise.resolve().then(() => this.create(config)), connecting: undefined, live: undefined, holders: 0 }
        entry.client.catch(() => undefined)
        this.entries.add(entry)
      }
      had.add(entry)
      return this.lease(entry, config)
    }
  }

  private lease(entry: Entry, config: MCPServerConfig): MCPClientPort {
    const subscriptions = new Set<() => void>()
    let released = false
    entry.holders += 1
    const live = (): MCPClientPort => {
      if (released || !entry.live) throw new Error(`MCP server '${config.name}' is not connected`)
      return entry.live
    }
    return {
      config,
      get prompts() { return entry.live?.prompts ?? [] },
      get resources() { return entry.live?.resources ?? [] },
      get tools() { return entry.live?.tools ?? [] },
      get connected() { return !released && entry.live !== undefined && entry.live.connected !== false },
      connect: async () => {
        if (released) throw new Error(`MCP server '${config.name}' was released`)
        entry.connecting ??= (async () => {
          const client = await entry.client
          await client.connect()
          return client
        })()
        try { entry.live = await entry.connecting } catch (error) { this.entries.delete(entry); throw error }
      },
      disconnect: async () => {
        if (released) return
        released = true
        for (const unsubscribe of subscriptions) unsubscribe()
        entry.holders -= 1
        if (entry.holders > 0) return
        this.entries.delete(entry)
        const client = await entry.client.catch(() => undefined)
        await client?.disconnect()
      },
      callTool: async (name, args, options) => live().callTool(name, args, options),
      readResource: async uri => live().readResource(uri),
      getPrompt: async (name, args) => live().getPrompt(name, args),
      onCapabilitiesChanged: handler => {
        const unsubscribe = live().onCapabilitiesChanged?.(handler) ?? (() => undefined)
        subscriptions.add(unsubscribe)
        return () => { subscriptions.delete(unsubscribe); unsubscribe() }
      },
    }
  }
}
