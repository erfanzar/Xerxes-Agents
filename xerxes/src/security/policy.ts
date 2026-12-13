// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolPolicyViolation } from '../core/errors.js'

export { ToolPolicyViolation } from '../core/errors.js'

export const PolicyAction = { ALLOW: 'allow', DENY: 'deny' } as const
export type PolicyAction = (typeof PolicyAction)[keyof typeof PolicyAction]

export interface ToolPolicyOptions {
  readonly allow?: Iterable<string>
  readonly deny?: Iterable<string>
  readonly optionalTools?: Iterable<string>
}

const normSet = (names: Iterable<string> | undefined): ReadonlySet<string> =>
  new Set(names === undefined ? [] : Array.from(names, n => n.toLowerCase()))

export class ToolPolicy {
  readonly allow: ReadonlySet<string>
  readonly deny: ReadonlySet<string>
  readonly optionalTools: ReadonlySet<string>

  constructor(options: ToolPolicyOptions = {}) {
    this.allow = normSet(options.allow)
    this.deny = normSet(options.deny)
    this.optionalTools = normSet(options.optionalTools)
  }

  evaluate(toolName: string): PolicyAction {
    const n = toolName.toLowerCase()
    if (this.deny.has(n)) return PolicyAction.DENY
    if (this.allow.size > 0) return this.allow.has(n) ? PolicyAction.ALLOW : PolicyAction.DENY
    return this.optionalTools.has(n) ? PolicyAction.DENY : PolicyAction.ALLOW
  }
}

export type PolicyListener = (toolName: string, agentId: string | undefined, action: PolicyAction) => void

export interface PolicyEngineOptions {
  readonly agentPolicies?: ReadonlyMap<string, ToolPolicy> | Readonly<Record<string, ToolPolicy>>
  readonly globalPolicy?: ToolPolicy
}

export class PolicyEngine {
  private readonly listeners: PolicyListener[] = []
  globalPolicy: ToolPolicy
  readonly agentPolicies: Map<string, ToolPolicy>

  constructor(options: PolicyEngineOptions = {}) {
    this.globalPolicy = options.globalPolicy ?? new ToolPolicy()
    const ap = options.agentPolicies
    this.agentPolicies = ap === undefined ? new Map()
      : typeof (ap as ReadonlyMap<string, ToolPolicy>).entries === 'function' ? new Map(ap as ReadonlyMap<string, ToolPolicy>)
      : new Map(Object.entries(ap))
  }

  setGlobalPolicy(policy: ToolPolicy): void { this.globalPolicy = policy }
  setAgentPolicy(agentId: string, policy: ToolPolicy): void { this.agentPolicies.set(agentId, policy) }
  removeAgentPolicy(agentId: string): void { this.agentPolicies.delete(agentId) }
  addListener(listener: PolicyListener): void { this.listeners.push(listener) }

  check(toolName: string, agentId?: string): PolicyAction {
    const action = ((agentId === undefined ? undefined : this.agentPolicies.get(agentId)) ?? this.globalPolicy).evaluate(toolName)
    for (const listener of this.listeners) { try { listener(toolName, agentId, action) } catch { /* observers never block policy */ } }
    return action
  }

  enforce(toolName: string, agentId?: string): void {
    if (this.check(toolName, agentId) === PolicyAction.DENY) {
      throw new ToolPolicyViolation(toolName, `is denied by policy${agentId === undefined ? '' : ` for agent '${agentId}'`}`, {
        ...(agentId === undefined ? {} : { agentId }),
      })
    }
  }
}
