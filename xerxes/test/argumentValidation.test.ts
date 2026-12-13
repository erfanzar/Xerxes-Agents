// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { FunctionExecutionError, ValidationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { coerceDeclared, validateToolArguments } from '../src/runtime/argumentValidation.js'
import { optionalBoolean, optionalInteger } from '../src/tools/inputs.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const schema = {
  type: 'object', additionalProperties: false, required: ['path', 'mode'],
  properties: { path: { type: 'string' }, mode: { type: 'string', enum: ['read', 'write'] }, retries: { type: 'integer' } },
} as const

const coercionSchema = {
  type: 'object',
  properties: { offset: { type: 'integer' }, ratio: { type: 'number' }, replace_all: { type: 'boolean' }, level: { type: 'integer', enum: [1, 2] } },
} as const

test('tool argument validation reports required, unknown, type, and enum mistakes before execution', () => {
  const missing = validateToolArguments('ReadFile', {}, schema)
  expect(missing).toMatchObject({ ok: false, toolName: 'ReadFile', missing: ['path', 'mode'] })
  expect(missing.error).toBe('missing required parameter(s): path, mode. Expected parameters: path (string, required), mode (string, required), retries (integer).')
  expect(missing.error).not.toContain('ReadFile')
  expect(validateToolArguments('ReadFile', { path: 1, mode: 'read' }, schema).error).toContain("parameter 'path' expected string")
  expect(validateToolArguments('ReadFile', { path: 'a', mode: 'delete' }, schema).error).toContain("parameter 'mode' must be read or write")
  const extra = validateToolArguments('ReadFile', { path: 'a', mode: 'read', extra: true }, schema).error
  expect(extra).toContain("unknown parameter 'extra'")
  expect(extra).toContain('Accepted parameters: path, mode, retries')
  expect(validateToolArguments('ReadFile', { path: 'a', mode: 'read', retries: 2 }, schema)).toMatchObject({ ok: true, error: '' })
})

test('validation accepts JSON object strings and rejects non-object or malformed provider payloads', () => {
  expect(validateToolArguments('ReadFile', '{"path":"a","mode":"read"}', schema)).toMatchObject({ ok: true, coerced: { path: 'a', mode: 'read' } })
  expect(validateToolArguments('ReadFile', '{', schema).error).toContain('arguments are not valid JSON')
  expect(validateToolArguments('ReadFile', '[]', schema).error).toContain('expected arguments to be an object, got array')
})

test('declared-type coercion repairs exactly the literal provider forms and nothing looser', () => {
  for (const [val, typ, out] of [
    ['true', 'boolean', true], ['false', 'boolean', false], ['0', 'integer', 0], ['-12', 'integer', -12], ['7', 'number', 7], ['-1.5', 'number', -1.5],
    ['9007199254740993', 'integer', '9007199254740993'], ['9007199254740991', 'integer', 9_007_199_254_740_991],
    [1, 'boolean', 1], ['true', 'string', 'true'], ['1', 'string', '1'], ['1', 'array', '1'], ['1', 'unknown-type', '1'],
  ] as const) expect(coerceDeclared(val, typ)).toBe(out)
  expect(coerceDeclared(null, 'boolean')).toBeNull()
  expect(coerceDeclared(undefined, 'integer')).toBeUndefined()
  for (const v of ['', ' ', '0', '1', 'yes', 'no', 'on', 'off', 'TRUE', 'True', ' true', 'true ']) expect(coerceDeclared(v, 'boolean')).toBe(v)
  for (const v of ['', ' ', '1.5', '1e3', '+1', ' 1', '1 ', '0x10', 'NaN', 'Infinity', '1,000', '--1']) expect(coerceDeclared(v, 'integer')).toBe(v)
  for (const v of ['', '.5', '5.', '1e3', '+1.5', 'NaN', 'Infinity', '1.2.3']) expect(coerceDeclared(v, 'number')).toBe(v)
})

test('a JSON-encoded array or object string is decoded only into its declared container', () => {
  expect(coerceDeclared('["-c", "echo \\"hi\\""]', 'array')).toEqual(['-c', 'echo "hi"'])
  expect(coerceDeclared('  ["a"]  ', 'array')).toEqual(['a'])
  expect(coerceDeclared('{"a": 1}', 'object')).toEqual({ a: 1 })
  for (const v of ['{"a":1}', '[1,', 'a,b', '1', '"[1]"', 'null', '']) expect(coerceDeclared(v, 'array')).toBe(v)
  for (const v of ['[1]', '{', 'null', 'x']) expect(coerceDeclared(v, 'object')).toBe(v)
  const s = { type: 'object', additionalProperties: false, required: ['cmd'], properties: { cmd: { type: 'string' }, args: { type: 'array', items: { type: 'string' } } } } as const
  expect(validateToolArguments('exec_command', { cmd: '/bin/bash', args: '["-c", "ls"]' }, s)).toMatchObject({ ok: true, coerced: { cmd: '/bin/bash', args: ['-c', 'ls'] } })
  expect(validateToolArguments('exec_command', { cmd: 'x', args: '[1]' }, s).error).toContain("parameter 'args[0]' expected string, got number")
  expect(validateToolArguments('exec_command', { cmd: 'x', args: 'ls -la' }, s).error).toContain("parameter 'args' expected array, got string")
})

test('validation coerces declared literals in place and still rejects the near-miss spellings', () => {
  const repaired = validateToolArguments('Edit', { offset: '0', ratio: '1.5', replace_all: 'true', note: 'untyped stays as written' }, coercionSchema)
  expect(repaired.ok).toBe(true)
  expect(repaired.coerced).toEqual({ offset: 0, ratio: 1.5, replace_all: true, note: 'untyped stays as written' })
  expect(validateToolArguments('Edit', { level: '2' }, coercionSchema)).toMatchObject({ ok: true, coerced: { level: 2 } })
  expect(validateToolArguments('Edit', { level: '3' }, coercionSchema).error).toContain("parameter 'level'")
  for (const v of ['', 'yes', 'on', '0', '1', null]) expect(validateToolArguments('Edit', { replace_all: v }, coercionSchema).ok).toBe(false)
  for (const v of ['', '1.5', '1e3', ' 1', null, true]) expect(validateToolArguments('Edit', { offset: v }, coercionSchema).ok).toBe(false)
  expect(validateToolArguments('Edit', { offset: '1.5' }, coercionSchema).error).toContain("parameter 'offset' expected integer, got string")
  const clean: JsonObject = { offset: 3, replace_all: false }
  expect(validateToolArguments('Edit', clean, coercionSchema).coerced).toBe(clean)
})

test('tool registry hands the handler the coerced payload, not the raw provider strings', async () => {
  const reg = new ToolRegistry()
  let seen: JsonObject | undefined
  reg.register({ type: 'function', function: { name: 'edit', description: 'edit', parameters: coercionSchema } }, i => { seen = i; return 'ok' })
  expect(await reg.execute({ id: 'call-coerce', type: 'function', function: { name: 'edit', arguments: { offset: '10', replace_all: 'false' } } }, { metadata: {} })).toBe('ok')
  expect(seen).toEqual({ offset: 10, replace_all: false })
  await expect(reg.execute({ id: 'call-reject', type: 'function', function: { name: 'edit', arguments: { replace_all: 'yes' } } }, { metadata: {} }))
    .rejects.toThrow("parameter 'replace_all' expected boolean, got string")
})

test('input helpers apply the same literal repair for handlers invoked without a schema', () => {
  expect(optionalBoolean({ flag: 'true' }, 'flag', false)).toBe(true)
  expect(optionalBoolean({ flag: 'false' }, 'flag', true)).toBe(false)
  expect(optionalBoolean({}, 'flag', true)).toBe(true)
  expect(optionalInteger({ limit: '25' }, 'limit', 5)).toBe(25)
  expect(optionalInteger({}, 'limit', 5)).toBe(5)
  for (const v of ['', '0', '1', 'yes', 'on', null]) expect(() => optionalBoolean({ flag: v }, 'flag', false)).toThrow(ValidationError)
  for (const v of ['', '1.5', 'ten', null, true]) expect(() => optionalInteger({ limit: v }, 'limit', 5)).toThrow(ValidationError)
})

test('tool registry validates its selected per-agent definition before calling a handler', async () => {
  const reg = new ToolRegistry()
  let calls = 0
  reg.register({ type: 'function', function: { name: 'read', description: 'read', parameters: schema } }, () => { calls += 1; return 'unreachable' })
  await expect(reg.execute({ id: 'call-1', type: 'function', function: { name: 'read', arguments: { path: 'a' } } }, { metadata: {} }))
    .rejects.toBeInstanceOf(FunctionExecutionError)
  expect(calls).toBe(0)
})

test('array parameters are checked against their declared element shape', () => {
  const batch = {
    type: 'object', additionalProperties: false, required: ['agents'],
    properties: {
      agents: { type: 'array', items: { type: 'object', required: ['title', 'prompt'], properties: { title: { type: 'string' }, prompt: { type: 'string' }, model: { type: 'string' } } } },
      tags: { type: 'array', items: { type: 'string' } },
    },
  } as const
  expect(validateToolArguments('SpawnAgents', { agents: [{ title: 't', prompt: 'p' }] }, batch)).toMatchObject({ ok: true })
  const missing = validateToolArguments('SpawnAgents', { agents: [{ title: 'ok', prompt: 'p' }, { prompt: 'no title' }] }, batch)
  expect(missing.ok).toBe(false)
  expect(missing.error).toContain("parameter 'agents[1]' is missing required field(s): title")
  expect(missing.error).toContain('title (string, required)')
  const bad = validateToolArguments('SpawnAgents', { agents: [{ title: 't', prompt: 'p' }], tags: ['a', 7] }, batch)
  expect(bad.ok).toBe(false)
  expect(bad.error).toContain("parameter 'tags[1]' expected string, got number")
  expect(validateToolArguments('Loose', { any: [1, 'two', null] }, { type: 'object', properties: { any: { type: 'array' } } }).ok).toBe(true)
})
