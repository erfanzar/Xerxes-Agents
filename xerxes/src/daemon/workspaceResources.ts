// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentPresetRoster } from '../agents/presets.js'
import type { SkillRegistry } from '../extensions/skills.js'
import type { MCPClientFactory, MCPManager } from '../mcp/manager.js'
import type { SharedMcpClients } from '../mcp/sharedClients.js'
import { resolveProjectDirectory as resolve } from './paths.js'

export interface WorkspaceResources { readonly skillRegistry: SkillRegistry; readonly mcpManager: MCPManager; readonly agentPresetRoster: AgentPresetRoster }

export class DaemonWorkspaces {
  private readonly pending = new Map<string, Promise<WorkspaceResources>>()
  private readonly ready = new Map<string, WorkspaceResources>()
  // Includes workspaces still discovering their initial clients, so a save
  // cannot race startup and leave an old registration behind.
  private readonly managers = new Set<MCPManager>()
  get mcpManagers(): ReadonlySet<MCPManager> { return this.managers }
  private closed = false
  private mcpClients: SharedMcpClients | undefined

  constructor(private readonly options: { readonly beforeOpen?: (cwd: string) => Promise<void>; readonly mcpClientFactory?: MCPClientFactory; readonly home: string; readonly allowWorkspace: boolean; readonly report: (message: string) => void }) {}

  peek(cwd: string): WorkspaceResources | undefined { return this.ready.get(resolve(cwd)) }

  get(cwd: string): Promise<WorkspaceResources> {
    if (this.closed) return Promise.reject(new Error('Daemon workspace resources are closed'))
    const root = resolve(cwd), existing = this.pending.get(root)
    if (existing) return existing
    const loading = this.load(root).then(res => { if (this.pending.get(root) === loading) this.ready.set(root, res); return res })
    this.pending.set(root, loading)
    loading.catch(() => { if (this.pending.get(root) === loading) this.pending.delete(root) })
    return loading
  }

  private async load(root: string): Promise<WorkspaceResources> {
    await this.options.beforeOpen?.(root)
    const [{ AgentPresetRoster }, { SkillRegistry, defaultSkillDiscoveryRoots, trustedHashWorkspaceSkills }, { MCPManager }, { startConfiguredMcpServers }, { SharedMcpClients }] = await Promise.all([
      import('../agents/presets.js'), import('../extensions/skills.js'), import('../mcp/manager.js'), import('../mcp/configured.js'), import('../mcp/sharedClients.js'),
    ])
    this.mcpClients ??= new SharedMcpClients(this.options.mcpClientFactory)
    const res: WorkspaceResources = { skillRegistry: new SkillRegistry({ workspaceTrust: trustedHashWorkspaceSkills() }), mcpManager: new MCPManager({ clientFactory: this.mcpClients.factory() }), agentPresetRoster: new AgentPresetRoster({ projectDirectory: root }) }
    try {
      await res.skillRegistry.refresh(...defaultSkillDiscoveryRoots({ cwd: root }))
      this.managers.add(res.mcpManager)
      await startConfiguredMcpServers(res.mcpManager, { ...this.options, workspace: root })
      return res
    } catch (error) { this.managers.delete(res.mcpManager); await res.mcpManager.disconnectAll(); throw error }
  }

  async release(cwd: string): Promise<void> {
    const root = resolve(cwd), pending = this.pending.get(root)
    this.pending.delete(root)
    let res = this.ready.get(root)
    if (!res && pending) res = await pending.catch(() => undefined)
    if (!res) return
    if (this.ready.get(root) === res) this.ready.delete(root)
    this.managers.delete(res.mcpManager)
    try { await res.mcpManager.disconnectAll() }
    catch (error) { this.options.report(`Disconnecting MCP servers for '${root}' failed: ${error instanceof Error ? error.message : String(error)}`) }
  }

  async close(): Promise<void> {
    this.closed = true
    await Promise.allSettled(this.pending.values())
    this.managers.clear()
    await Promise.all([...this.ready.values()].map(r => r.mcpManager.disconnectAll()))
    this.ready.clear(); this.pending.clear()
  }
}
