// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { CATEGORIES, COMMAND_REGISTRY, resolveCommand, type CommandCategory, type CommandDefinition } from '../bridge/commands.js'

const PLUGIN_COMMAND_NAME = /^[a-z0-9][a-z0-9_-]*$/

export interface SlashPluginContext { readonly sessionKey?: string; readonly cwd?: string }
export type SlashHandler = (args: string, context: SlashPluginContext) => unknown | Promise<unknown>
export interface SlashPlugin { readonly command: CommandDefinition; readonly handler: SlashHandler }
export interface SlashPluginOptions { readonly aliases?: readonly string[]; readonly argsHint?: string; readonly category?: CommandCategory; readonly cliOnly?: boolean; readonly description?: string; readonly gatewayOnly?: boolean }

export class SlashPluginConflictError extends Error {
  constructor(readonly token: string, readonly owner: 'built-in' | 'plugin') {
    super(`Slash command token '${token}' is already owned by a ${owner} command`); this.name = 'SlashPluginConflictError'
  }
}

const optString = (v: string | undefined, label: string): string | undefined => { if (v !== undefined && typeof v !== 'string') throw new TypeError(`${label} must be a string`); return v }
const optBool = (v: boolean | undefined, label: string): boolean => { if (v !== undefined && typeof v !== 'boolean') throw new TypeError(`${label} must be a boolean`); return v ?? false }

function normalizeToken(value: string, label: string): string {
  if (typeof value !== 'string') throw new TypeError(`${label} must be a string`)
  const token = value.trim().replace(/^\/+/, '').toLowerCase()
  if (!PLUGIN_COMMAND_NAME.test(token)) throw new TypeError(`${label} may contain only letters, numbers, hyphens, or underscores`)
  return token
}

/** Plugin-contributed slash commands, isolated from the built-in bridge registry. */
export class SlashPluginRegistry {
  private readonly aliases = new Map<string, string>()
  private readonly plugins = new Map<string, SlashPlugin>()

  register(name: string, handler: SlashHandler, options: SlashPluginOptions = {}): SlashPlugin {
    if (typeof handler !== 'function') throw new TypeError('slash command handler must be a function')
    const cleanName = normalizeToken(name, 'slash command name'), rawAliases = options.aliases ?? []
    if (!Array.isArray(rawAliases)) throw new TypeError('slash command aliases must be an array')
    const category = options.category ?? 'tools'
    if (!(CATEGORIES as readonly string[]).includes(category)) throw new TypeError(`unknown slash command category: ${String(category)}`)
    const cleanAliases = rawAliases.map(a => normalizeToken(a, 'slash command alias')), tokens = [cleanName, ...cleanAliases]
    if (new Set(tokens).size !== tokens.length) throw new TypeError('slash command names and aliases must be unique')
    for (const token of tokens) {
      if (resolveCommand(token) !== undefined) throw new SlashPluginConflictError(token, 'built-in')
      if (this.plugins.has(token) || this.aliases.has(token)) throw new SlashPluginConflictError(token, 'plugin')
    }
    const command: CommandDefinition = Object.freeze({
      name: cleanName, description: optString(options.description, 'slash command description')?.trim() || `plugin-registered command /${cleanName}`,
      category, aliases: Object.freeze([...cleanAliases]), argsHint: optString(options.argsHint, 'slash command args hint') ?? '',
      cliOnly: optBool(options.cliOnly, 'slash command cliOnly'), gatewayOnly: optBool(options.gatewayOnly, 'slash command gatewayOnly'),
      deprecated: false, examples: Object.freeze([]),
    })
    const plugin: SlashPlugin = Object.freeze({ command, handler })
    this.plugins.set(cleanName, plugin)
    for (const alias of cleanAliases) this.aliases.set(alias, cleanName)
    return plugin
  }

  unregister(name: string): boolean {
    let cleanName: string; try { cleanName = normalizeToken(name, 'slash command name') } catch { return false }
    const plugin = this.plugins.get(cleanName)
    if (!plugin) return false
    this.plugins.delete(cleanName)
    for (const alias of plugin.command.aliases) this.aliases.delete(alias)
    return true
  }

  resolve(text: string): SlashPlugin | undefined {
    if (typeof text !== 'string') return undefined
    const token = ((text.trim().replace(/^\/+/, '').split(/\s+/, 1)[0] ?? '').split('@', 1)[0] ?? '').toLowerCase()
    return token ? this.plugins.get(this.aliases.get(token) ?? token) : undefined
  }

  list(): SlashPlugin[] { return [...this.plugins.values()].sort((a, b) => (a.command.name < b.command.name ? -1 : a.command.name > b.command.name ? 1 : 0)) }
  allCommands(): CommandDefinition[] { return [...COMMAND_REGISTRY, ...this.list().map(p => p.command)] }
}

export const defaultSlashPluginRegistry = new SlashPluginRegistry()
export const getDefaultSlashPluginRegistry = (): SlashPluginRegistry => defaultSlashPluginRegistry
export const registerSlash = (name: string, handler: SlashHandler, options: SlashPluginOptions = {}): SlashPlugin => defaultSlashPluginRegistry.register(name, handler, options)
export const unregisterSlash = (name: string): boolean => defaultSlashPluginRegistry.unregister(name)
export const resolveSlash = (text: string): SlashPlugin | undefined => defaultSlashPluginRegistry.resolve(text)
export const registeredSlashes = (): SlashPlugin[] => defaultSlashPluginRegistry.list()
