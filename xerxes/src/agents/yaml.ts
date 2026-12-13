// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AgentSpecError } from '../core/errors.js'

export type YamlScalar = boolean | number | null | string
export type YamlMap = { readonly [key: string]: YamlValue }
export type YamlSequence = readonly YamlValue[]
export type YamlValue = YamlMap | YamlScalar | YamlSequence

/** Parse YAML via Bun's native parser, normalizing empty documents to `{}`. */
export function parseYaml(content: string, source = '<yaml>'): YamlValue {
  const clean = content.replace(/^\uFEFF/, '')
  const stripped = clean
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(line => line && !line.startsWith('#') && line !== '---' && line !== '...')
  if (!stripped.length) return {}
  try {
    const parsed = Bun.YAML.parse(clean)
    return parsed === null || parsed === undefined ? {} : (parsed as YamlValue)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    throw new AgentSpecError(`Invalid YAML in ${source}: ${message}`)
  }
}

export function yamlMap(value: YamlValue, source: string): YamlMap {
  if (Array.isArray(value) || value === null || typeof value !== 'object') {
    throw new AgentSpecError(`Expected a mapping in ${source}`)
  }
  return value as YamlMap
}
