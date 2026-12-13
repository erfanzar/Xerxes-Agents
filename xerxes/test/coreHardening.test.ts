// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { LLMConfig, SecurityConfig, XerxesConfig } from '../src/core/config.js'
import { ClientError, ConfigurationError, FunctionExecutionError, XerxesError } from '../src/core/errors.js'
import { agentsSubdirFor, xerxesSubdirFor } from '../src/core/paths.js'
import { mergeChunk, mergeFields, safeJsonStringify, toJsonValue } from '../src/core/utils.js'
import { withTempDir } from './support/tempWorkspace.js'

test('mergeFields and mergeChunk skip prototype-polluting keys from hostile deltas', () => {
  const polluted = JSON.parse('{"__proto__": {"polluted": "yes"}, "constructor": {"x": 1}, "prototype": {"y": 2}}')
  const target: Record<string, unknown> = { content: 'a', nested: {} }
  mergeFields(target, { content: 'b', nested: polluted }); expect(target).toEqual({ content: 'ab', nested: {} })
  const response: Record<string, unknown> = { content: 'a' }
  mergeChunk(response, { content: 'b', ...polluted }); expect(response).toEqual({ content: 'ab' })
  expect(({} as Record<string, unknown>).polluted).toBeUndefined()
  expect((Object.prototype as Record<string, unknown>).polluted).toBeUndefined()
  expect((Object.prototype as Record<string, unknown>).x).toBeUndefined()
})

test('toJsonValue and safeJsonStringify preserve __proto__ as data without prototype mutation', () => {
  const input = JSON.parse('{"__proto__": {"role": "data"}, "plain": 1}') as Record<string, unknown>
  const copied = toJsonValue(input) as Record<string, unknown>
  expect(Object.hasOwn(copied, '__proto__')).toBe(true); expect(Object.getPrototypeOf(copied)).toBe(Object.prototype)
  expect((copied.__proto__ as Record<string, unknown>).role).toBe('data'); expect(copied.plain).toBe(1)
  const roundTripped = JSON.parse(safeJsonStringify(input))
  expect(Object.hasOwn(roundTripped, '__proto__')).toBe(true); expect(roundTripped).toEqual(input)
  expect(({} as Record<string, unknown>).role).toBeUndefined()
})

test('LLM and security secrets are redacted from toJSON and never reach persisted config files', () => withTempDir(async root => {
  const llm = new LLMConfig({ api_key: 'explicit-secret' }, {})
  expect(llm.apiKey).toBe('explicit-secret'); expect(llm.toJSON().api_key).toBeNull(); expect(llm.toJSON().api_key_env_var).toBe('OPENAI_API_KEY')
  const security = new SecurityConfig({ api_key: 'security-secret' })
  expect(security.apiKey).toBe('security-secret'); expect(security.toJSON().api_key).toBeNull()
  const merged = new XerxesConfig({ llm: { api_key: 'llm-secret' }, security: { api_key: 'auth-secret' } }, {}).merge(new XerxesConfig({}, {}))
  expect(merged.llm.apiKey).toBe('llm-secret'); expect(merged.security.apiKey).toBe('auth-secret')
  expect(merged.toJSON().llm.api_key).toBeNull(); expect(merged.toJSON().security.api_key).toBeNull()
  for (const path of [join(root, 'xerxes.yaml'), join(root, 'xerxes.json')]) {
    merged.toFile(path)
    const content = await readFile(path, 'utf8')
    expect(content).not.toContain('llm-secret'); expect(content).not.toContain('auth-secret')
    expect(JSON.parse(JSON.stringify(merged.toJSON())).llm.api_key).toBeNull()
  }
}, 'xerxes-core-secret-redaction-'))

test('LLMConfig treats blank environment API keys as absent', () => {
  expect(new LLMConfig({}, { OPENAI_API_KEY: '' }).apiKey).toBeUndefined()
  expect(new LLMConfig({}, { OPENAI_API_KEY: '   ' }).apiKey).toBeUndefined()
  expect(new LLMConfig({}, { OPENAI_API_KEY: 'real-key' }).apiKey).toBe('real-key')
  expect(new LLMConfig({ api_key: 'explicit' }, { OPENAI_API_KEY: '   ' }).apiKey).toBe('explicit')
})

test('home subdir helpers reject traversal and absolute segments', () => {
  const env = { XERXES_HOME: '/tmp/xerxes-core-traversal' }
  expect(xerxesSubdirFor(env, 'daemon', 'logs')).toBe('/tmp/xerxes-core-traversal/daemon/logs')
  expect(xerxesSubdirFor(env, 'a/b')).toBe('/tmp/xerxes-core-traversal/a/b')
  for (const segs of [['..'], ['a', '..'], ['a/../../b'], ['/etc/passwd']]) expect(() => xerxesSubdirFor(env, ...segs)).toThrow(/unsafe path segment/)
  expect(agentsSubdirFor('/tmp/xerxes-core-home', 'skills')).toBe('/tmp/xerxes-core-home/.agents/skills')
  for (const seg of ['..', '/absolute']) expect(() => agentsSubdirFor('/tmp/xerxes-core-home', seg)).toThrow(/unsafe path segment/)
})

test('readConfigFile wraps read failures and parse failures with the original cause', () => withTempDir(async root => {
  const catchErr = (fn: () => void) => { try { fn() } catch (e) { return e }; return undefined }
  const readError = catchErr(() => XerxesConfig.fromFile(join(root, 'missing.json'), { environment: {} }))
  expect(readError).toBeInstanceOf(ConfigurationError); expect((readError as ConfigurationError).message).toContain('cannot be read'); expect((readError as ConfigurationError).cause).toBeInstanceOf(Error)
  const invalidPath = join(root, 'invalid.json')
  await writeFile(invalidPath, '{ not json', 'utf8')
  const parseError = catchErr(() => XerxesConfig.fromFile(invalidPath, { environment: {} }))
  expect(parseError).toBeInstanceOf(ConfigurationError); expect((parseError as ConfigurationError).message).toContain('contains invalid JSON'); expect((parseError as ConfigurationError).cause).toBeInstanceOf(Error)
}, 'xerxes-core-config-errors-'))

test('core errors forward causes through the native Error cause chain', () => {
  const original = new Error('root failure')
  expect(new XerxesError('base failed', {}, { cause: original }).cause).toBe(original)
  const fnErr = new FunctionExecutionError('search', 'failed', original)
  expect(fnErr.cause).toBe(original); expect(fnErr).toBeInstanceOf(XerxesError)
  expect(new ClientError('anthropic', 'failed', original).cause).toBe(original)
  expect(new ConfigurationError('llm.apiKey', 'missing', {}, { cause: original }).cause).toBe(original)
  expect(new FunctionExecutionError('noop', 'failed').cause).toBeUndefined()
})
