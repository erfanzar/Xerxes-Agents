// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export interface DependencySpec { readonly name: string; readonly versionConstraint?: string }
export interface ResolveResult { readonly conflicts: readonly string[]; readonly missing: readonly string[]; readonly resolutionOrder: readonly string[]; readonly satisfied: boolean }

/** Raised when a plugin dependency graph loops back to an ancestor. */
export class CircularDependencyError extends Error {
  constructor(readonly cycle: readonly string[]) { super(`Circular dependency detected: ${cycle.join(' -> ')}`); this.name = 'CircularDependencyError' }
}

const padVersion = (parts: readonly number[]): number[] => [...parts, ...Array(Math.max(0, 3 - parts.length)).fill(0)]
const parseVersion = (v: string): number[] | undefined => (/^\d+(?:\.\d+)*$/.test(v.trim()) ? v.trim().split('.').map(Number) : undefined)
const cmpVersions = (a: readonly number[], b: readonly number[]): number => {
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) { const d = (a[i] ?? 0) - (b[i] ?? 0); if (d !== 0) return Math.sign(d) }
  return 0
}

/** Small semver-like constraint evaluator used for plugin compatibility checks. */
export class VersionConstraint {
  private readonly constraints: Array<{ readonly operator: string; readonly parts: number; readonly target: readonly number[] | undefined }> = []

  constructor(readonly raw: string) {
    for (const part of raw.split(',').map(s => s.trim()).filter(Boolean)) {
      const match = /^(~=|==|!=|>=|<=|>|<)\s*(.+)$/.exec(part)
      const unpadded = parseVersion(match?.[2] ?? part)
      this.constraints.push({ operator: match?.[1] ?? '==', target: unpadded && padVersion(unpadded), parts: unpadded?.length ?? 0 })
    }
  }

  satisfies(version: string): boolean {
    const parsed = parseVersion(version), actual = parsed && padVersion(parsed)
    return this.constraints.every(({ operator, target, parts }) => {
      if (!actual || !target) return operator === '!='
      const cmp = cmpVersions(actual, target)
      if (operator === '~=') {
        if (cmp < 0) return false
        const prefix = target.slice(0, Math.max(0, parts - 1))
        if (!prefix.length) return true
        prefix[prefix.length - 1] = (prefix[prefix.length - 1] ?? 0) + 1
        return cmpVersions(actual, padVersion(prefix)) < 0
      }
      return operator === '==' ? cmp === 0 : operator === '!=' ? cmp !== 0 : operator === '>=' ? cmp >= 0
        : operator === '<=' ? cmp <= 0 : operator === '>' ? cmp > 0 : operator === '<' ? cmp < 0 : false
    })
  }
}

export class DependencyResolver {
  resolve(available: Readonly<Record<string, string>>, requirements: readonly DependencySpec[]): ResolveResult {
    const missing: string[] = [], conflicts: string[] = []
    for (const { name, versionConstraint } of requirements) {
      const version = available[name]
      if (version === undefined) missing.push(name)
      else if (versionConstraint && !new VersionConstraint(versionConstraint).satisfies(version)) conflicts.push(`${name}: requires ${versionConstraint}, found ${version}`)
    }
    return { satisfied: !missing.length && !conflicts.length, missing, conflicts, resolutionOrder: [] }
  }

  topologicalSort(graph: Readonly<Record<string, readonly string[]>>): string[] {
    const state = new Map<string, 'done' | 'visiting'>(), path: string[] = [], ordered: string[] = []
    const visit = (node: string): void => {
      const cur = state.get(node)
      if (cur === 'done') return
      if (cur === 'visiting') throw new CircularDependencyError([...path.slice(path.indexOf(node)), node])
      state.set(node, 'visiting'); path.push(node)
      for (const dep of graph[node] ?? []) if (dep in graph) visit(dep)
      path.pop(); state.set(node, 'done'); ordered.push(node)
    }
    for (const node of Object.keys(graph).sort()) visit(node)
    return ordered
  }
}

export function parseDependency(value: string): DependencySpec {
  const trimmed = value.trim(), match = /^([A-Za-z0-9_-]+)(.*)$/.exec(trimmed)
  if (!match) return { name: trimmed }
  const name = match[1] ?? '', versionConstraint = (match[2] ?? '').trim()
  return versionConstraint ? { name, versionConstraint } : { name }
}
