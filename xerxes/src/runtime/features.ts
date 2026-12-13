// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statSync } from 'node:fs'
import { isAbsolute, join, relative, resolve } from 'node:path'

import { HOOK_POINTS, HookRunner, type HookPoint } from '../extensions/hooks.js'
import { PluginRegistry } from '../extensions/plugins.js'
import {
  SkillRegistry, trustedHashWorkspaceSkills,
  type Skill, type SkillDependencyLookup, type SkillDiscoveryRootInput, type WorkspaceSkillTrust,
} from '../extensions/skills.js'
import { HIGH_POWER_OPERATOR_TOOLS, OperatorState, type OperatorRuntimeConfig } from '../operators/index.js'
import { PolicyEngine, ToolPolicy } from '../security/policy.js'
import { SandboxRouter, type SandboxBackend, type SandboxConfig } from '../security/sandbox.js'

export interface AgentRuntimeOverrides {
  readonly enabledSkills?: readonly string[]; readonly guardrails?: readonly string[]
  readonly policy?: ToolPolicy; readonly sandbox?: SandboxConfig
}
export interface RuntimeFeaturesConfig {
  readonly enabled?: boolean; readonly workspaceRoot?: string; readonly pluginDirectories?: readonly string[]
  readonly skillDirectories?: readonly string[]; readonly discoverConventionalExtensions?: boolean
  readonly guardrails?: readonly string[]; readonly policy?: ToolPolicy; readonly sandbox?: SandboxConfig
  readonly enabledSkills?: readonly string[]; readonly workspaceSkillTrust?: WorkspaceSkillTrust
  readonly operator?: OperatorRuntimeConfig
  readonly agentOverrides?: ReadonlyMap<string, AgentRuntimeOverrides> | Readonly<Record<string, AgentRuntimeOverrides>>
}
export interface RuntimeFeatureFilesystem {
  isDirectory(path: string): boolean | Promise<boolean>; join(...segments: readonly string[]): string; resolve(path: string): string
}
export interface RuntimeExtensionLoader {
  discoverPlugins(registry: PluginRegistry, directory: string): Promise<readonly string[]>
  discoverSkills(registry: SkillRegistry, directories: readonly SkillDiscoveryRootInput[]): Promise<readonly string[]>
}
export interface RuntimeFeatureCompositionOptions {
  readonly extensionLoader?: RuntimeExtensionLoader; readonly filesystem?: RuntimeFeatureFilesystem
  readonly hookRunner?: HookRunner; readonly operatorState?: OperatorState; readonly pluginRegistry?: PluginRegistry
  readonly sandboxBackend?: SandboxBackend; readonly skillRegistry?: SkillRegistry; readonly toolLookup?: SkillDependencyLookup
}
export interface RuntimeExtensionDirectories { readonly pluginDirectories: readonly string[]; readonly skillDirectories: readonly string[] }
export interface RuntimeExtensionDiscovery extends RuntimeExtensionDirectories { readonly pluginNames: readonly string[]; readonly skillNames: readonly string[] }

export class RuntimeExtensionDependencyError extends Error {
  readonly errors: readonly string[]
  constructor(errors: readonly string[]) {
    super(`Runtime extension dependency validation failed:\n${errors.join('\n')}`)
    this.name = 'RuntimeExtensionDependencyError'
    this.errors = Object.freeze([...errors])
  }
}

export const createRuntimeFeatureFilesystem = (): RuntimeFeatureFilesystem => Object.freeze({
  isDirectory: (path: string) => { try { return statSync(path).isDirectory() } catch { return false } },
  join: (...segments: readonly string[]) => join(...segments),
  resolve: (path: string) => resolve(path),
})

export const createNativeRuntimeExtensionLoader = (): RuntimeExtensionLoader => Object.freeze({
  discoverPlugins: (registry: PluginRegistry, directory: string) => registry.discover(directory),
  discoverSkills: (registry: SkillRegistry, directories: readonly SkillDiscoveryRootInput[]) => registry.discover(...directories),
})

export async function resolveRuntimeExtensionDirectories(
  config: RuntimeFeaturesConfig,
  filesystem: RuntimeFeatureFilesystem = createRuntimeFeatureFilesystem(),
): Promise<RuntimeExtensionDirectories> {
  const root = normalizeWorkspaceRoot(config.workspaceRoot, filesystem)
  const pluginDirectories = resolveConfiguredDirectories(config.pluginDirectories ?? [], root, filesystem)
  const skillDirectories = resolveConfiguredDirectories(config.skillDirectories ?? [], root, filesystem)
  if ((config.discoverConventionalExtensions ?? true) && root !== undefined) {
    const candidate = filesystem.resolve(filesystem.join(root, 'skills'))
    if (!skillDirectories.includes(candidate) && await filesystem.isDirectory(candidate)) skillDirectories.push(candidate)
  }
  return Object.freeze({ pluginDirectories: Object.freeze(pluginDirectories), skillDirectories: Object.freeze(skillDirectories) })
}

export async function composeRuntimeFeatures(
  config: RuntimeFeaturesConfig,
  options: RuntimeFeatureCompositionOptions = {},
): Promise<RuntimeFeaturesState> {
  const pluginRegistry = options.pluginRegistry ?? new PluginRegistry()
  const skillRegistry = options.skillRegistry ?? new SkillRegistry({ workspaceTrust: config.workspaceSkillTrust ?? trustedHashWorkspaceSkills() })
  const hookRunner = options.hookRunner ?? new HookRunner()
  const loader = options.extensionLoader ?? createNativeRuntimeExtensionLoader()
  const fs = options.filesystem ?? createRuntimeFeatureFilesystem()
  const directories = await resolveRuntimeExtensionDirectories(config, fs)
  const pluginNames: string[] = []
  if (config.enabled === true) {
    for (const dir of directories.pluginDirectories) pluginNames.push(...await loader.discoverPlugins(pluginRegistry, dir))
  }
  const resolvedRoot = config.workspaceRoot === undefined ? undefined : fs.resolve(config.workspaceRoot)
  const skillRoots: readonly SkillDiscoveryRootInput[] = directories.skillDirectories.map(path => ({
    path, workspace: resolvedRoot !== undefined && isWithin(resolvedRoot, path),
  }))
  const skillNames = await loader.discoverSkills(skillRegistry, skillRoots)
  const toolLookup: SkillDependencyLookup = {
    hasTool: name => pluginRegistry.getTool(name) !== undefined || options.toolLookup?.hasTool(name) === true,
  }
  const errors = [
    ...pluginRegistry.validateDependencies().map(e => `Plugin dependency issue: ${e}`),
    ...skillRegistry.validateDependencies(toolLookup).map(e => `Skill dependency issue: ${e}`),
  ]
  if (errors.length) throw new RuntimeExtensionDependencyError(errors)

  const registeredHooks = {} as Record<HookPoint, number>
  for (const hp of HOOK_POINTS) {
    const cbs = pluginRegistry.getHooks(hp)
    for (const cb of cbs) hookRunner.register(hp, cb)
    registeredHooks[hp] = cbs.length
  }
  const effectivePolicy = policyWithOperatorAccess(config.policy, config.operator)
  const agentPols = new Map<string, ToolPolicy>()
  for (const [id, ov] of normalizeOverrides(config.agentOverrides)) {
    if (ov.policy !== undefined) agentPols.set(id, policyWithOperatorAccess(ov.policy, config.operator))
  }
  const policyEngine = new PolicyEngine({ globalPolicy: effectivePolicy, agentPolicies: agentPols })
  const operatorState = config.operator?.enabled === true ? (options.operatorState ?? new OperatorState({ config: config.operator })) : undefined
  return new RuntimeFeaturesState({
    config, effectivePolicy, hookRunner, pluginRegistry, policyEngine, registeredHooks, skillRegistry,
    discovery: { ...directories, pluginNames: Object.freeze([...pluginNames]), skillNames: Object.freeze([...skillNames]) },
    ...(operatorState === undefined ? {} : { operatorState }),
    ...(options.sandboxBackend === undefined ? {} : { sandboxBackend: options.sandboxBackend }),
  })
}

interface RuntimeFeaturesStateOptions {
  readonly config: RuntimeFeaturesConfig; readonly discovery: RuntimeExtensionDiscovery; readonly effectivePolicy: ToolPolicy
  readonly hookRunner: HookRunner; readonly operatorState?: OperatorState; readonly pluginRegistry: PluginRegistry
  readonly policyEngine: PolicyEngine; readonly registeredHooks: Readonly<Record<HookPoint, number>>
  readonly sandboxBackend?: SandboxBackend; readonly skillRegistry: SkillRegistry
}

const EMPTY_OVERRIDES: AgentRuntimeOverrides = Object.freeze({})

export class RuntimeFeaturesState {
  readonly config: RuntimeFeaturesConfig; readonly discovery: RuntimeExtensionDiscovery; readonly effectivePolicy: ToolPolicy
  readonly hookRunner: HookRunner; readonly operatorState: OperatorState | undefined; readonly pluginRegistry: PluginRegistry
  readonly policyEngine: PolicyEngine; readonly registeredHooks: Readonly<Record<HookPoint, number>>; readonly skillRegistry: SkillRegistry
  private readonly overrides: ReadonlyMap<string, AgentRuntimeOverrides>
  private readonly sandboxBackend: SandboxBackend | undefined
  private readonly sandboxRouters = new Map<string, SandboxRouter>()

  constructor(options: RuntimeFeaturesStateOptions) {
    this.config = options.config
    this.discovery = Object.freeze({
      pluginDirectories: Object.freeze([...options.discovery.pluginDirectories]),
      skillDirectories: Object.freeze([...options.discovery.skillDirectories]),
      pluginNames: Object.freeze([...options.discovery.pluginNames]),
      skillNames: Object.freeze([...options.discovery.skillNames]),
    })
    this.effectivePolicy = options.effectivePolicy
    this.hookRunner = options.hookRunner
    this.operatorState = options.operatorState
    this.pluginRegistry = options.pluginRegistry
    this.policyEngine = options.policyEngine
    this.registeredHooks = Object.freeze({ ...options.registeredHooks })
    this.sandboxBackend = options.sandboxBackend
    this.skillRegistry = options.skillRegistry
    this.overrides = normalizeOverrides(options.config.agentOverrides)
  }

  get enabled(): boolean { return this.config.enabled ?? false }
  getAgentOverrides(agentId: string | undefined): AgentRuntimeOverrides { return agentId === undefined ? EMPTY_OVERRIDES : (this.overrides.get(agentId) ?? EMPTY_OVERRIDES) }
  getGuardrails(agentId?: string): readonly string[] { return Object.freeze([...(this.getAgentOverrides(agentId).guardrails ?? this.config.guardrails ?? [])]) }
  getEnabledSkillNames(agentId?: string): readonly string[] { return Object.freeze([...(this.getAgentOverrides(agentId).enabledSkills ?? this.config.enabledSkills ?? [])]) }
  getEnabledSkills(agentId?: string): Skill[] { return this.getEnabledSkillNames(agentId).map(n => this.skillRegistry.get(n)).filter((s): s is Skill => s !== undefined) }
  getMissingEnabledSkillNames(agentId?: string): string[] { return this.getEnabledSkillNames(agentId).filter(n => this.skillRegistry.get(n) === undefined) }
  getSandboxConfig(agentId?: string): SandboxConfig | undefined { return this.getAgentOverrides(agentId).sandbox ?? this.config.sandbox }
  getOperatorConfig(): OperatorRuntimeConfig | undefined { return this.config.operator }

  getSandboxRouter(agentId?: string): SandboxRouter | undefined {
    const cfg = this.getSandboxConfig(agentId)
    if (!cfg) return undefined
    const key = agentId ?? '__default__'
    let router = this.sandboxRouters.get(key)
    if (!router) {
      router = new SandboxRouter({ config: cfg, ...(this.sandboxBackend === undefined ? {} : { backend: this.sandboxBackend }) })
      this.sandboxRouters.set(key, router)
    }
    return router
  }

  async close(): Promise<void> { await this.operatorState?.close() }
}

const requireDirText = (value: string, name: string): string => {
  if (typeof value !== 'string' || !value.trim()) throw new TypeError(`${name} must be a non-empty path`)
  if (value.includes('\0')) throw new TypeError(`${name} must not contain a null byte`)
  return value.trim()
}

function normalizeWorkspaceRoot(root: string | undefined, fs: RuntimeFeatureFilesystem): string | undefined {
  if (root === undefined) return undefined
  const val = requireDirText(root, 'workspaceRoot')
  if (!isAbsolute(val)) throw new TypeError('workspaceRoot must be an absolute path')
  return fs.resolve(val)
}

const isWithin = (root: string, target: string): boolean => {
  const rel = relative(root, target)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

function resolveConfiguredDirectories(configured: readonly string[], root: string | undefined, fs: RuntimeFeatureFilesystem): string[] {
  const out: string[] = []
  for (const dir of configured) {
    const val = requireDirText(dir, 'extension directory')
    if (!isAbsolute(val) && root === undefined) throw new TypeError(`Relative extension directory '${val}' requires an explicit workspaceRoot`)
    const candidate = isAbsolute(val) ? fs.resolve(val) : fs.resolve(fs.join(root!, val))
    if (!out.includes(candidate)) out.push(candidate)
  }
  return out
}

function policyWithOperatorAccess(configured: ToolPolicy | undefined, operator: OperatorRuntimeConfig | undefined): ToolPolicy {
  const policy = configured ?? new ToolPolicy()
  const optionalTools = new Set(policy.optionalTools)
  if (operator?.enabled === true) {
    for (const toolName of HIGH_POWER_OPERATOR_TOOLS) {
      if (operator.powerToolsEnabled) optionalTools.delete(toolName.toLowerCase())
      else optionalTools.add(toolName.toLowerCase())
    }
  }
  return new ToolPolicy({ allow: policy.allow, deny: policy.deny, optionalTools })
}

function normalizeOverrides(overrides: RuntimeFeaturesConfig['agentOverrides']): ReadonlyMap<string, AgentRuntimeOverrides> {
  if (!overrides) return new Map()
  return typeof (overrides as ReadonlyMap<string, AgentRuntimeOverrides>).entries === 'function'
    ? new Map(overrides as ReadonlyMap<string, AgentRuntimeOverrides>)
    : new Map(Object.entries(overrides))
}
