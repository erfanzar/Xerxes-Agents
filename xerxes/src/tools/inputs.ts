// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { coerceDeclared } from '../runtime/argumentValidation.js'
import type { JsonObject } from '../types/toolCalls.js'

export function requiredString(inputs: JsonObject, name: string): string {
  const v = inputs[name]
  if (typeof v !== 'string' || !v) throw new ValidationError(name, 'must be a non-empty string', v)
  return v
}

export function requiredText(inputs: JsonObject, name: string): string {
  const v = inputs[name]
  if (typeof v !== 'string') throw new ValidationError(name, 'must be a string', v)
  return v
}

export function optionalString(inputs: JsonObject, name: string): string | undefined {
  const v = inputs[name]
  if (v === undefined) return undefined
  if (typeof v !== 'string') throw new ValidationError(name, 'must be a string', v)
  return v
}

export function optionalBoolean(inputs: JsonObject, name: string, defaultValue: boolean): boolean {
  const v = coerceDeclared(inputs[name], 'boolean')
  if (v === undefined) return defaultValue
  if (typeof v !== 'boolean') throw new ValidationError(name, 'must be a boolean', v)
  return v
}

export function optionalInteger(inputs: JsonObject, name: string, defaultValue: number): number {
  const v = coerceDeclared(inputs[name], 'integer')
  if (v === undefined) return defaultValue
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(name, 'must be an integer', v)
  return v
}

export function optionalNullableInteger(inputs: JsonObject, name: string, defaultValue: number): number {
  const v = inputs[name]
  if (v === undefined || v === null) return defaultValue
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(name, 'must be an integer or null', v)
  return v
}

export function optionalStringArray(inputs: JsonObject, name: string): string[] {
  const v = inputs[name]
  if (v === undefined) return []
  if (!Array.isArray(v) || v.some(i => typeof i !== 'string')) throw new ValidationError(name, 'must be an array of strings', v)
  return [...(v as string[])]
}

export function requireRange(value: number, name: string, minimum: number, maximum: number): number {
  if (value < minimum || value > maximum) throw new ValidationError(name, `must be between ${minimum} and ${maximum}`, value)
  return value
}
