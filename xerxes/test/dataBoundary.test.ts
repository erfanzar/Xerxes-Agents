// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { ALL_FILES_BOUNDARY, HYBRID_BOUNDARY, HYBRID_BOUNDARY_DEFAULTS } from '../src/daemon/runMode.js'
import { DataBoundaryError, type OutboundRequestSummary } from '../src/security/boundaryTypes.js'
import { DataBoundary, boundaryPermissionPort, deriveDataTrust, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { DisclosureLog } from '../src/security/disclosureLog.js'
import { permissionDisposition } from '../src/streaming/permissions.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const roots: string[] = []
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }) })

function workspace(): string {
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'xerxes-boundary-')))
  roots.push(root)
  for (const d of ['secret', 'src', 'out']) mkdirSync(join(root, d), { recursive: true })
  writeFileSync(join(root, 'secret/customers.csv'), 'name\nalice\n')
  writeFileSync(join(root, 'src/main.ts'), 'export {}\n')
  writeFileSync(join(root, 'out/report.md'), '# old\n')
  return root
}

const call = (name: string, args: JsonObject) => ({ function: { name, arguments: args } })
const boundary = (root: string, runtime: Record<string, unknown> = {}) =>
  new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['secret/**'] }, ...runtime }, {}), root)
const summary = (ov: Partial<OutboundRequestSummary> = {}): OutboundRequestSummary => {
  const text = ov.text ?? 'hello'
  return { provider: 'openai', model: 'gpt', trust: 'cloud', purpose: 'turn', sessionId: 's1', text, bytes: text.length, ...ov }
}

test('config defaults keep the boundary off and the env var wins', () => {
  expect(parseDataBoundaryConfig({}, {})).toEqual({ mode: 'off', approveOutbound: 'off', readOnlyInputs: false, privatePaths: [], outputDir: 'out', cloudResults: 'withhold', summaryMaxBytes: 8000, privateFolders: [], commands: 'ask', askSensitive: false })
  const hybrid = parseDataBoundaryConfig({ data_boundary: 'cloud' }, { XERXES_DATA_BOUNDARY: 'hybrid' })
  expect(hybrid).toMatchObject({ mode: 'hybrid', approveOutbound: 'first', readOnlyInputs: true })
  expect(parseDataBoundaryConfig({ data_boundary: 'private' }, {}).approveOutbound).toBe('off')
  expect(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { approve_outbound: 'every', read_only_inputs: false, output_dir: 'build/' } }, {}))
    .toMatchObject({ approveOutbound: 'every', readOnlyInputs: false, outputDir: 'build' })
})

test('invalid settings name the offending key', () => {
  for (const [runtime, env, field] of [
    [{ data_boundary: 'loose' }, {}, 'data_boundary'], [{}, { XERXES_DATA_BOUNDARY: 'nope' }, 'XERXES_DATA_BOUNDARY'],
    [{ boundary: 'x' }, {}, 'boundary'], [{ boundary: { approve_outbound: 'sometimes' } }, {}, 'boundary.approve_outbound'],
    [{ boundary: { read_only_inputs: 'yes' } }, {}, 'boundary.read_only_inputs'], [{ boundary: { private_paths: 'secret' } }, {}, 'boundary.private_paths'],
    [{ boundary: { private_paths: ['../escape/**'] } }, {}, 'boundary.private_paths[0]'], [{ boundary: { output_dir: '/abs' } }, {}, 'boundary.output_dir'],
    [{ boundary: { surprise: true } }, {}, 'boundary.surprise'],
  ] as Array<[Record<string, unknown>, Record<string, string>, string]>) {
    let caught: unknown
    try { parseDataBoundaryConfig(runtime, env) } catch (e) { caught = e }
    expect(caught).toBeInstanceOf(ValidationError); expect((caught as ValidationError).field).toBe(field)
  }
})

test('project data-policy.yaml adds private paths and can only tighten read_only_inputs', () => {
  const files: Record<string, string> = {}; const project = { root: '/proj', readFile: (p: string) => files[p] }
  files['/proj/.xerxes/data-policy.yaml'] = 'private_paths:\n  - hr/**\nread_only_inputs: false\n'
  const cfg = parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['secret/**'], read_only_inputs: true } }, {}, project)
  expect(cfg.privatePaths).toEqual(['secret/**', 'hr/**']); expect(cfg.readOnlyInputs).toBe(true)
  files['/proj/.xerxes/data-policy.yaml'] = 'read_only_inputs: true\n'
  expect(parseDataBoundaryConfig({ data_boundary: 'cloud', boundary: { read_only_inputs: false } }, {}, project).readOnlyInputs).toBe(true)
  files['/proj/.xerxes/data-policy.yaml'] = 'unknown_key: 1\n'
  expect(() => parseDataBoundaryConfig({ data_boundary: 'hybrid' }, {}, project)).toThrow(ValidationError)
  expect(parseDataBoundaryConfig({}, {}, project).privatePaths).toEqual([])
})

test('deriveDataTrust: explicit field wins, loopback and sockets are local, everything else cloud', () => {
  for (const [input, expected] of [
    [{ base_url: 'http://localhost:11581/v1' }, 'local'], [{ base_url: 'http://127.0.0.2:8080' }, 'local'], [{ base_url: 'http://[::1]:8080/v1' }, 'local'],
    [{ base_url: 'unix:/tmp/llama.sock' }, 'local'], [{ base_url: '/tmp/llama.sock' }, 'local'], [{ base_url: 'https://api.openai.com/v1' }, 'cloud'],
    [{ base_url: 'http://127.example.com' }, 'cloud'], [{ base_url: '' }, 'cloud'], [{ base_url: 'claude-code://local' }, 'cloud'],
    [undefined, 'cloud'], [{ base_url: 'http://localhost:1', data_trust: 'cloud' as const }, 'cloud'], [{ base_url: 'https://gpu.lan', data_trust: 'local' as const }, 'local'],
  ] as const) expect(deriveDataTrust(input)).toBe(expected)
})

test('isPrivatePath matches relative globs, ancestors and canonicalized paths', () => {
  const root = workspace(); const gate = boundary(root)
  for (const p of ['secret/customers.csv', join(root, 'secret'), './src/../secret/customers.csv', 'secret/new-file.csv']) expect(gate.isPrivatePath(p)).toBe(true)
  for (const p of ['src/main.ts', 'secretive.txt']) expect(gate.isPrivatePath(p)).toBe(false)
})

test('read_only_inputs refuses edits to existing inputs but allows new files and the output dir', () => {
  const root = workspace(); const gate = boundary(root); const local = { trust: 'local' as const }
  expect(gate.toolDisposition(call('FileEditTool', { file_path: 'src/main.ts', old_string: 'a', new_string: 'b' }), local)).toBe('deny')
  expect(gate.toolDisposition(call('WriteFile', { file_path: 'src/new.ts', content: 'x' }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('WriteFile', { file_path: 'out/report.md', content: 'x', overwrite: true }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('WriteFile', { file_path: 'secret/new.csv', content: 'x' }), local)).toBe('deny')
  expect(gate.toolVerdict(call('AppendFile', { file_path: 'src/main.ts', lines: 'x' }), local)?.code).toBe('DATA_BOUNDARY_READ_ONLY')
  expect(boundary(root, { boundary: { private_paths: ['secret/**'], read_only_inputs: false } }).toolDisposition(call('FileEditTool', { file_path: 'src/main.ts' }), local)).toBeUndefined()

  const images = boundary(root)
  expect(images.toolDisposition(call('generate_image', { prompt: 'cat', output_path: 'src/main.ts' }), local)).toBe('deny')
  expect(images.toolDisposition(call('generate_image', { prompt: 'cat', output_path: 'out/cat.png' }), local)).toBeUndefined()
  expect(images.toolDisposition(call('generate_image', { prompt: 'cat' }), local)).toBeUndefined()
  expect(images.toolDisposition(call('generate_image', { prompt: 'cat', output_path: 'secret/cat.png' }), local)).toBe('deny')
  expect(gate.toolDisposition(call('generate_image', { prompt: 'cat', output_path: 'out/cat.png' }), local)).toBe('prompt')
})

test('read_only_inputs treats only the writing operation of a data processor as a write', () => {
  const gate = boundary(workspace()); const local = { trust: 'local' as const }
  expect(gate.toolDisposition(call('JSONProcessor', { operation: 'save', file_path: 'src/main.ts', data: {}, overwrite: true }), local)).toBe('deny')
  expect(gate.toolDisposition(call('CSVProcessor', { operation: 'write', file_path: 'src/main.ts', data: [], overwrite: true }), local)).toBe('deny')
  expect(gate.toolDisposition(call('JSONProcessor', { operation: 'save', file_path: 'out/result.json', data: {} }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('JSONProcessor', { operation: 'query', data: {}, query: 'a' }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('CSVProcessor', { operation: 'read', file_path: 'src/main.ts' }), local)).toBeUndefined()
})

test('non read-only shell prompts; read-only shell has no opinion', () => {
  const gate = boundary(workspace())
  expect(gate.toolDisposition(call('exec_command', { cmd: 'git', args: ['status'] }), { trust: 'cloud' })).toBeUndefined()
  expect(gate.toolDisposition(call('exec_command', { cmd: 'rm', args: ['-rf', 'src'] }), { trust: 'local' })).toBe('prompt')
  expect(gate.toolDisposition(call('Bash', { command: 'ls src && touch x' }), { trust: 'cloud' })).toBe('prompt')
})

test('permission gate: deny wins, prompt beats allow, no opinion keeps the mode result', () => {
  const answers: Record<string, 'deny' | 'prompt' | undefined> = { A: 'deny', B: 'prompt', C: undefined }
  const opts = { boundary: { toolDisposition: (c: { function: { name: string } }) => answers[c.function.name] } }
  expect(permissionDisposition(call('A', {}), 'accept-all', undefined, undefined, opts)).toBe('deny')
  expect(permissionDisposition(call('B', {}), 'accept-all', undefined, undefined, opts)).toBe('prompt')
  expect(permissionDisposition(call('C', {}), 'accept-all', undefined, undefined, opts)).toBe('allow')
  expect(permissionDisposition(call('C', {}), 'manual', undefined, undefined, opts)).toBe('prompt')
  expect(permissionDisposition(call('B', {}), 'accept-all', { check: () => 'deny' }, undefined, opts)).toBe('deny')
  expect(permissionDisposition(call('ReadFile', { file_path: 'x' }), 'auto', undefined, undefined, { boundary: { toolDisposition: () => 'deny' } })).toBe('deny')
})

test('boundaryPermissionPort passes the agent id and its trust', () => {
  const gate = boundary(workspace())
  const port = boundaryPermissionPort(gate, id => (id === 'local-child' ? 'local' : 'cloud'))
  const read = call('ReadFile', { file_path: 'secret/customers.csv' })
  expect(permissionDisposition(read, 'accept-all', undefined, 'parent', { boundary: port })).toBe('deny')
  expect(permissionDisposition(read, 'accept-all', undefined, 'local-child', { boundary: port })).toBe('allow')
  expect(gate.isTainted('local-child')).toBe(true); expect(gate.isTainted('parent')).toBe(false)
})

test('tier lock: hybrid refuses cloud over a local tier or from a tainted local parent; private refuses any cloud', () => {
  const root = workspace(); const gate = boundary(root)
  expect(() => gate.assertTierAllowed({ requestedTrust: 'cloud', tierTrust: 'local', parentTrust: 'cloud' })).toThrow(expect.objectContaining({ code: 'DATA_BOUNDARY_TIER_LOCKED' }))
  gate.assertTierAllowed({ requestedTrust: 'cloud', tierTrust: 'cloud', parentTrust: 'local', parentAgentId: 'clean' })
  gate.markTainted('dirty', 'test')
  expect(() => gate.assertTierAllowed({ requestedTrust: 'cloud', parentTrust: 'local', parentAgentId: 'dirty' })).toThrow(DataBoundaryError)
  gate.assertTierAllowed({ requestedTrust: 'local', tierTrust: 'local', parentTrust: 'local', parentAgentId: 'dirty' })
  const strict = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'private' }, {}), root)
  expect(() => strict.assertTierAllowed({ requestedTrust: 'cloud', parentTrust: 'local' })).toThrow(expect.objectContaining({ code: 'DATA_BOUNDARY_NO_LOCAL_ROUTE' }))
  new DataBoundary(parseDataBoundaryConfig({}, {}), root).assertTierAllowed({ requestedTrust: 'cloud', tierTrust: 'local', parentTrust: 'local' })
})

test('a tainted agent must ask before any content-carrying outbound tool; a clean one is not gated', () => {
  const root = workspace(); const gate = boundary(root); const local = { trust: 'local' as const, agentId: 'worker' }
  const outbound = [
    call('APIClient', { url: 'https://example.com', method: 'POST', data: 'x' }), call('vision_analyze', { image_b64: 'aGk=' }),
    call('text_to_speech', { text: 'hello' }), call('send_message', { platform: 'slack', recipient: 'x', text: 'hi' }),
    call('WebScraper', { url: 'https://example.com/?q=x' }), call('RSSReader', { feed_url: 'https://example.com/feed' }),
    call('URLAnalyzer', { url: 'https://example.com' }), call('DuckDuckGoSearch', { query: 'x' }), call('GoogleSearch', { query: 'x' }),
    call('web.open', { url: 'https://example.com/?q=x' }), call('web.click', { link_id: 1 }), call('web.search_query', { query: 'x' }),
    call('web.image_query', { query: 'x' }), call('web.weather', { location: 'x' }), call('web.finance', { ticker: 'x' }), call('web.sports', { league: 'x' }),
    call('mcp__github__create_issue', { title: 'x' }), call('plugin_uploader', { text: 'x' }), call('AskAdvisor', { question: 'x', context: 'y' }),
    call('mixture_of_agents', { prompt: 'x' }), call('RemoteTriggerTool', { name: 'deploy', payload: { text: 'x' } }),
    call('ha_call_service', { domain: 'notify', service: 'send', data: { message: 'x' } }),
  ]
  for (const e of outbound) expect(gate.toolDisposition(e, local)).toBeUndefined()
  expect(gate.toolDisposition(call('ReadFile', { file_path: 'secret/customers.csv' }), local)).toBeUndefined()
  expect(gate.isTainted('worker')).toBe(true)
  for (const e of outbound) expect(gate.toolDisposition(e, local)).toBe('prompt')
  expect(gate.toolDisposition(call('APIClient', { url: 'https://example.com' }), { trust: 'local', agentId: 'other' })).toBeUndefined()
  expect(gate.toolDisposition(call('ReadFile', { file_path: 'src/main.ts' }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('web.time', { utc_offset: '+00:00' }), local)).toBeUndefined()
  expect(gate.toolDisposition(call('web.find', { pattern: 'x' }), local)).toBeUndefined()
  const off = new DataBoundary(parseDataBoundaryConfig({}, {}), root); off.markTainted('worker', 'test')
  expect(off.toolDisposition(call('APIClient', { url: 'https://example.com' }), local)).toBeUndefined()
})

test('outbound gate: first asks once per session+provider, every asks each time, denial is logged', async () => {
  const root = workspace(); const log = new DisclosureLog({ path: join(root, 'log/disclosures.jsonl') })
  const asked: string[] = []; let answer = true
  const approve = async (r: OutboundRequestSummary) => { asked.push(`${r.sessionId}/${r.provider}`); return answer }
  const first = boundary(root).outboundGate({ approve, log })
  expect(await first.check(summary())).toEqual({ allow: true, decision: 'approved' })
  expect(await first.check(summary())).toEqual({ allow: true, decision: 'sent' })
  expect(await first.check(summary({ provider: 'anthropic' }))).toEqual({ allow: true, decision: 'approved' })
  expect(await first.check(summary({ trust: 'local', provider: 'llama' }))).toEqual({ allow: true, decision: 'sent' })
  expect(asked).toEqual(['s1/openai', 's1/anthropic'])
  answer = false
  const every = boundary(root, { boundary: { private_paths: ['secret/**'], approve_outbound: 'every' } }).outboundGate({ approve, log })
  expect((await every.check(summary({ sessionId: 's2' }))).allow).toBe(false)
  expect((await every.check(summary({ sessionId: 's2' }))).allow).toBe(false)
  expect(asked.length).toBe(4)
  expect(log.read({ limit: 50 }).map(r => r.decision)).toEqual(['denied', 'denied', 'sent', 'approved', 'sent', 'approved'])
})

test('outbound gate off sends without logging; approval errors are logged and propagate', async () => {
  const root = workspace(); const log = new DisclosureLog({ path: join(root, 'disclosures.jsonl') })
  const off = new DataBoundary(parseDataBoundaryConfig({}, {}), root).outboundGate({ approve: async () => false, log })
  expect(await off.check(summary())).toEqual({ allow: true, decision: 'sent' }); expect(log.read()).toEqual([])
  await expect(boundary(root).outboundGate({ approve: async () => { throw new Error('aborted') }, log }).check(summary())).rejects.toThrow('aborted')
  expect(log.read()[0]?.decision).toBe('denied')
})

test('one local agent can send a cloud lead only a few short replies, and reading one again costs nothing', () => {
  const b = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { private_paths: ['**'], cloud_results: 'summary', summary_max_bytes: 1000 } }, {}), '/tmp/x')
  const send = (id: string, text: string) => { b.markTainted(id, 'read a file'); return b.filterSubagentResult(text, { childAgentId: id, childTrust: 'local', parentTrust: 'cloud' }) }
  // Polled while it is still being written, then again when it is done.
  expect(send('a', 'x'.repeat(400)).forwardedBytes).toBe(400)
  expect(send('a', 'x'.repeat(5000)).forwardedBytes).toBe(1000)
  expect(send('a', 'x'.repeat(5000)).forwardedBytes).toBe(1000)
  expect(send('a', 'y'.repeat(5000)).forwardedBytes).toBe(1000)
  expect(send('a', 'z'.repeat(5000)).forwardedBytes).toBe(1000)
  const last = send('a', 'w'.repeat(5000))
  expect(last.forwardedBytes).toBe(0); expect(last.text).toContain('has sent all it may'); expect(last.text).not.toContain('ww')
  expect(send('b', 'v'.repeat(10)).forwardedBytes).toBe(10)
})

test('Hybrid saved by an earlier build follows today\'s rules, and a boundary written by hand is left alone', () => {
  const saved = { private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' }
  const read = (boundary: Record<string, unknown>, data_boundary = 'hybrid') => parseDataBoundaryConfig({ data_boundary, boundary }, {})
  expect(read(saved)).toMatchObject({ readOnlyInputs: false, outputDir: '.', summaryMaxBytes: 3000, cloudResults: 'summary' })
  expect(read({ ...saved, cloud_results: 'withhold' })).toMatchObject({ readOnlyInputs: false, cloudResults: 'withhold' })
  expect(new DataBoundary(read(saved), '/tmp/x').toolDisposition({ function: { name: 'WriteFile', arguments: { file_path: 'sales.csv', content: 'x' } } }, { trust: 'local', agentId: 'w' })).toBeUndefined()
  for (const own of [{ ...saved, read_only_inputs: true }, { ...saved, summary_max_bytes: 8000, output_dir: 'out', read_only_inputs: true }, { ...saved, private_paths: ['data/**'] }, { ...saved, approve_outbound: 'every' }])
    expect(read(own)).toMatchObject({ readOnlyInputs: true, outputDir: 'out', summaryMaxBytes: 8000 })
  expect(read(saved, 'cloud')).toMatchObject({ readOnlyInputs: true })
})

test('in Hybrid with every file private a local agent creates and edits files in the chat folder, and the cloud lead touches none', () => {
  const b = new DataBoundary(parseDataBoundaryConfig({ data_boundary: 'hybrid', boundary: { ...HYBRID_BOUNDARY_DEFAULTS, ...ALL_FILES_BOUNDARY } }, {}), '/tmp/x')
  const write = (trust: 'local' | 'cloud') => b.toolDisposition({ function: { name: 'WriteFile', arguments: { file_path: 'report.md', content: 'x' } } }, { trust, agentId: 'worker' })
  expect(write('local')).toBeUndefined(); expect(write('cloud')).toBe('deny')
  expect(b.toolDisposition({ function: { name: 'ReadFile', arguments: { file_path: 'invoice.pdf' } } }, { trust: 'cloud' })).toBe('deny')
  expect(b.leadInstruction('cloud')).toContain('in the folder of the chat'); expect(b.leadInstruction('cloud')).not.toContain('inputs are read-only')
})
