// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SlashCatalog } from '../types.js'

const normalizeName = (name: string) => name.trim().replace(/^\/+/, '')
const uniqueSorted = (values: string[]) => [...new Set(values.filter(Boolean))].sort((a, b) => a.localeCompare(b))

export function catalogFromSessionSkills(skills?: Record<string, string[]>, descriptions?: Record<string, string>): null | SlashCatalog {
  const names = uniqueSorted(Object.values(skills ?? {}).flat().map(normalizeName))
  if (!names.length) return null
  const pairs = names.map(name => [`/${name}`, descriptions?.[name] ?? 'skill'] as [string, string])
  const sub: Record<string, string[]> = {}
  for (const name of names) {
    const [root, ...rest] = name.split(':'), child = rest.join(':')
    if (root && child) sub[root] = uniqueSorted([...(sub[root] ?? []), child])
  }
  return { canon: Object.fromEntries(pairs.map(([n]) => [n, n])), categories: [{ name: 'project skills', pairs }], pairs, skillCount: names.length, sub }
}

export function skillInfoFromCatalog(catalog: Pick<SlashCatalog, 'categories'>): null | { skillDescriptions: Record<string, string>; skills: Record<string, string[]> } {
  const pairs = catalog.categories.find(c => c.name === 'project skills')?.pairs ?? []
  const names = uniqueSorted(pairs.map(([name]) => normalizeName(name)))
  if (!names.length) return null
  const nameSet = new Set(names)
  const skillDescriptions = Object.fromEntries(pairs.map(([n, d]) => [normalizeName(n), d] as const).filter(([n]) => nameSet.has(n)))
  return { skillDescriptions, skills: { skills: names } }
}

export function mergeSkillCatalog(base: null | SlashCatalog, skills: SlashCatalog): SlashCatalog {
  const skillLabels = new Set(skills.pairs.map(([name]) => name))
  return {
    canon: { ...(base?.canon ?? {}), ...skills.canon },
    categories: [...(base?.categories ?? []).filter(c => c.name !== 'project skills'), ...skills.categories],
    pairs: [...(base?.pairs ?? []).filter(([n]) => !skillLabels.has(n)), ...skills.pairs],
    skillCount: skills.skillCount,
    sub: { ...(base?.sub ?? {}), ...skills.sub }
  }
}

export function isSkillTurnCommand(catalog: null | Pick<SlashCatalog, 'categories'>, command: string): boolean {
  const [name = '', reference = ''] = command.trim().replace(/^\/+/, '').split(/\s+/, 2).map(p => p.toLowerCase())
  if (name === 'skill') return Boolean(reference)
  const skills = catalog?.categories.find(c => c.name === 'project skills')?.pairs ?? []
  return skills.some(([label]) => normalizeName(label).toLowerCase() === name)
}
