// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { JsonSchema, ToolDefinition } from '../types/toolCalls.js'

type Extra = Readonly<Record<string, unknown>>
const prim = (type: string, d?: string, e?: Extra): JsonSchema => ({ type, ...(d === undefined ? {} : { description: d }), ...e })

export const sStr = (d?: string, e?: Extra): JsonSchema => prim('string', d, e)
export const sInt = (d?: string, e?: Extra): JsonSchema => prim('integer', d, e)
export const sNum = (d?: string, e?: Extra): JsonSchema => prim('number', d, e)
export const sBool = (d?: string, e?: Extra): JsonSchema => prim('boolean', d, e)
export const sRec = (d?: string, e?: Extra): JsonSchema => prim('object', d, e)
export const sEnum = (values: readonly string[], d?: string, e?: Extra): JsonSchema => prim('string', d, { enum: [...values], ...e })
export const sArr = (items: JsonSchema, d?: string, e?: Extra): JsonSchema => prim('array', d, { items, ...e })
export const sObj = (properties: Readonly<Record<string, JsonSchema>>, required?: readonly string[], extra?: Extra): JsonSchema =>
  ({ type: 'object', additionalProperties: false, properties, ...(required && required.length > 0 ? { required: [...required] } : {}), ...extra })
export const sOpenObj = (properties: Readonly<Record<string, JsonSchema>>, required?: readonly string[], extra?: Extra): JsonSchema =>
  ({ type: 'object', properties, ...(required && required.length > 0 ? { required: [...required] } : {}), ...extra })
export const toolDef = (name: string, description: string, properties: Readonly<Record<string, JsonSchema>>, required?: readonly string[], extra?: Extra): ToolDefinition =>
  ({ type: 'function', function: { name, description, parameters: sObj(properties, required, extra) } })
export const openToolDef = (name: string, description: string, properties: Readonly<Record<string, JsonSchema>>, required?: readonly string[], extra?: Extra): ToolDefinition =>
  ({ type: 'function', function: { name, description, parameters: sOpenObj(properties, required, extra) } })
