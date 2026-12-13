// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { realpath, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

import type { LspConnectionOptions } from '../src/lsp/connection.js'
import { LspHost } from '../src/lsp/host.js'
import { withTempDir } from './support/tempWorkspace.js'

const DEFAULT_CAPS = { textDocumentSync: 1, hoverProvider: true, definitionProvider: true, referencesProvider: true, documentSymbolProvider: true }
const req = (action: string, filePath = 'source.ts') => ({ action, filePath, line: 0, character: 0 })

async function withFixture<T>(body: (f: {
  root: string; options: Parameters<typeof LspHost.start>[0]; requests: { method: string; params: unknown }[]; notifications: { method: string; params: unknown }[]
  emit: (p: unknown) => void; closed: () => boolean; setNotificationHandler: (v: (m: string, p: unknown) => Promise<void>) => void; setHandler: (v: (m: string, p: unknown, s?: AbortSignal) => Promise<unknown>) => void
}) => Promise<T>, capabilities: unknown = DEFAULT_CAPS): Promise<T> {
  return withTempDir(async root => {
    await writeFile(join(root, 'source.ts'), 'const world = "🌍";\n')
    let notify: NonNullable<LspConnectionOptions['onNotification']> = () => {}, closed = false
    let notificationHandler: ((m: string, p: unknown) => Promise<void>) | undefined, handler: ((m: string, p: unknown, s?: AbortSignal) => Promise<unknown>) | undefined
    const requests: { method: string; params: unknown }[] = [], notifications: { method: string; params: unknown }[] = []
    const options: Parameters<typeof LspHost.start>[0] = {
      cwd: root, command: 'fake', languageId: 'typescript',
      connectionFactory: opts => {
        notify = opts.onNotification!
        return {
          get connected() { return !closed },
          request: async (method, params, signal) => { requests.push({ method, params }); return method === 'initialize' ? { capabilities } : (handler ? handler(method, params, signal) : { method, params }) },
          notify: async (method, params) => { notifications.push({ method, params }); await notificationHandler?.(method, params) },
          close: async () => { closed = true },
        }
      },
    }
    return body({ root, options, requests, notifications, emit: p => notify('textDocument/publishDiagnostics', p), closed: () => closed, setNotificationHandler: v => { notificationHandler = v }, setHandler: v => { handler = v } })
  }, 'xerxes-lsp-host-')
}
const withHost = (body: (f: Parameters<Parameters<typeof withFixture>[0]>[0], host: LspHost) => Promise<void>, capabilities: unknown = DEFAULT_CAPS) =>
  withFixture(async f => { const host = await LspHost.start(f.options); try { await body(f, host) } finally { await host.close() } }, capabilities)

test('LSP host initializes a workspace and synchronizes changed documents before navigation', () => withHost(async (f, host) => {
  expect(f.requests[0]).toMatchObject({ method: 'initialize', params: { capabilities: { general: { positionEncodings: ['utf-16'] } } } }); expect(f.notifications[0]?.method).toBe('initialized')
  await host.execute(req('hover')); await host.execute(req('references')); expect(f.notifications.filter(r => r.method === 'textDocument/didOpen')).toHaveLength(1)
  await writeFile(join(f.root, 'source.ts'), 'updated\n'); await host.execute(req('definition'))
  expect(f.notifications.at(-1)).toMatchObject({ method: 'textDocument/didChange', params: { textDocument: { version: 2 }, contentChanges: [{ text: 'updated\n' }] } }); expect(f.requests.at(-1)?.method).toBe('textDocument/definition')
  await host.execute(req('symbols')); expect(f.requests.at(-1)).toMatchObject({ method: 'textDocument/documentSymbol' }); expect((f.requests.at(-1)?.params as Record<string, unknown>).position).toBeUndefined()
  await expect(host.execute({ ...req('hover'), character: 999 })).rejects.toThrow('outside')
}))
test('LSP diagnostics are version-matched and malformed results are never fresh', () => withHost(async (f, host) => {
  const first = await host.execute(req('diagnostics')) as { uri: string; version: number; fresh: boolean }, diagnostic = { message: 'problem', range: { start: { line: 0, character: 0 }, end: { line: 0, character: 3 } } }
  expect(first.fresh).toBe(false); f.emit({ uri: first.uri, diagnostics: [diagnostic] }); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: false })
  f.emit({ uri: first.uri, version: first.version, diagnostics: [diagnostic] }); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: true, diagnostics: [diagnostic] })
  await writeFile(join(f.root, 'source.ts'), 'new text'); const second = await host.execute(req('diagnostics')) as typeof first; expect(second.version).toBeGreaterThan(first.version)
  f.emit({ uri: first.uri, version: first.version, diagnostics: [diagnostic] }); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: false })
  f.emit({ uri: first.uri, version: second.version, diagnostics: [{ message: 'bad' }] }); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: false, reason: 'Malformed diagnostics response' })
}))
test('LSP scopes document reads and rejects unsupported actions and capabilities', () => withHost(async (f, host) => {
  await withTempDir(async outside => {
    await writeFile(join(outside, 'private.ts'), 'private'); await symlink(join(outside, 'private.ts'), join(f.root, 'escape.ts'))
    await expect(host.execute(req('diagnostics', 'escape.ts'))).rejects.toThrow('outside workspace'); await expect(host.execute(req('diagnostics', '../private.ts'))).rejects.toThrow('escapes workspace')
    expect(f.notifications.filter(r => r.method === 'textDocument/didOpen')).toHaveLength(0)
    await expect(host.execute(req('constructor'))).rejects.toThrow('Unsupported'); await expect(host.execute(req('hover'))).rejects.toThrow('does not support')
  }, 'xerxes-lsp-outside-')
}, { textDocumentSync: 2 }))
test('LSP queued cancellation settles before preceding work and never dispatches the cancelled request', () => withHost(async (f, host) => {
  const entered = Promise.withResolvers<void>(), release = Promise.withResolvers<void>(); f.setHandler(async () => { entered.resolve(); await release.promise; return null })
  const first = host.execute(req('hover'))
  try {
    await entered.promise; const controller = new AbortController(), result = host.execute(req('definition'), controller.signal).catch(e => e)
    controller.abort('private reason'); expect(await result).toMatchObject({ name: 'AbortError', message: 'LSP request cancelled' })
    release.resolve(); await first; await host.execute(req('symbols')); expect(f.requests.some(r => r.method === 'textDocument/definition')).toBe(false)
  } finally { release.resolve(); await first }
}))
test.each([null, { positionEncoding: 'utf-8', textDocumentSync: 1 }, { textDocumentSync: 0 }])('invalid initialization closes its connection: %j', capabilities => withFixture(async f => {
  await expect(LspHost.start(f.options)).rejects.toThrow(); expect(f.closed()).toBe(true)
}, capabilities))
test('navigation refuses results after the underlying file changes during a request', () => withHost(async (f, host) => {
  f.setHandler(async () => { await writeFile(join(f.root, 'source.ts'), 'changed externally'); return { contents: 'old document result' } })
  await expect(host.execute(req('hover'))).rejects.toThrow('changed during navigation')
}))
test('document eviction closes the old document and never reuses its diagnostic version', () => withHost(async (f, host) => {
  const first = await host.execute(req('diagnostics')) as { uri: string; version: number }
  for (let i = 0; i < 32; i++) { await writeFile(join(f.root, `${i}.ts`), 'content'); await host.execute(req('diagnostics', `${i}.ts`)) }
  expect(f.notifications.some(r => r.method === 'textDocument/didClose' && (r.params as { textDocument: { uri: string } }).textDocument.uri === first.uri)).toBe(true)
  expect((await host.execute(req('diagnostics')) as { version: number }).version).toBeGreaterThan(first.version)
  f.emit({ uri: first.uri, version: first.version, diagnostics: [] }); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: false })
}))
test('initialization cancellation never launches an already-cancelled host', () => withFixture(async f => {
  let launched = false; const controller = new AbortController(); controller.abort()
  await expect(LspHost.start({ ...f.options, connectionFactory: o => ((launched = true), f.options.connectionFactory!(o)) }, controller.signal)).rejects.toMatchObject({ name: 'AbortError' }); expect(launched).toBe(false)
}))
test('native host initializes and receives versioned diagnostics over a real Bun stdio server', () => withFixture(async f => {
  const script = join(f.root, 'server.ts')
  await writeFile(script, `import { LspMessageDecoder, encodeLspMessage } from ${JSON.stringify(pathToFileURL(join(import.meta.dir, '../src/lsp/framing.ts')).href)};
let root; const send = v => Bun.stdout.write(encodeLspMessage(v));
const decoder = new LspMessageDecoder(m => {
  if (m.method === 'initialize') { root = m.params.rootUri; send({jsonrpc:'2.0',id:m.id,result:{capabilities:{textDocumentSync:1,hoverProvider:true}}}); }
  else if (m.method === 'textDocument/didOpen' || m.method === 'textDocument/didChange') { const d=m.params.textDocument; send({jsonrpc:'2.0',method:'textDocument/publishDiagnostics',params:{uri:d.uri,version:d.version,diagnostics:[]}}); }
  else if (m.method === 'textDocument/hover') send({jsonrpc:'2.0',id:m.id,result:{contents:'hover',root}});
  else if (m.method === 'shutdown') send({jsonrpc:'2.0',id:m.id,result:null});
  else if (m.method === 'exit') process.exit(0);
});
for await (const chunk of Bun.stdin.stream()) decoder.push(chunk);`)
  const host = await LspHost.start({ command: process.execPath, args: [script], cwd: f.root, languageId: 'typescript' })
  try {
    expect(await host.execute(req('hover'))).toMatchObject({ contents: 'hover', root: pathToFileURL(await realpath(f.root)).href })
    expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: true, version: 1, diagnostics: [] })
    await writeFile(join(f.root, 'source.ts'), 'changed'); await host.execute(req('hover')); expect(await host.execute(req('diagnostics'))).toMatchObject({ fresh: true, version: 2, diagnostics: [] })
  } finally { await host.close() }
}))
test('diagnostics waits for matching publication but leaves timeout results unconfirmed', () => withHost(async (f, host) => {
  f.setNotificationHandler(async (m, p) => { if (m === 'textDocument/didOpen') { const d = (p as { textDocument: { uri: string; version: number } }).textDocument; setTimeout(() => { f.emit({ ...d, version: d.version - 1, diagnostics: [] }); setTimeout(() => f.emit({ ...d, diagnostics: [] }), 5) }, 5) } })
  expect(await host.execute({ ...req('diagnostics'), diagnosticsWaitMs: 1000 })).toMatchObject({ fresh: true, diagnostics: [] })
  await writeFile(join(f.root, 'source.ts'), 'updated'); expect(await host.execute({ ...req('diagnostics'), diagnosticsWaitMs: 10 })).toMatchObject({ fresh: false })
  await expect(host.execute({ ...req('diagnostics'), diagnosticsWaitMs: 5001 })).rejects.toThrow('0–5000')
}))
test('diagnostics rejects source changes while awaiting publication', () => withHost(async (f, host) => {
  f.setNotificationHandler(async (m, p) => { if (m === 'textDocument/didOpen') { await writeFile(join(f.root, 'source.ts'), 'edited outside the host'); f.emit({ ...(p as { textDocument: object }).textDocument, diagnostics: [] }) } })
  await expect(host.execute({ ...req('diagnostics'), diagnosticsWaitMs: 1000 })).rejects.toThrow('changed during diagnostics')
}))
test.each(['cancel', 'close'] as const)('diagnostics wait releases promptly on %s', kind => withHost(async (f, host) => {
  const ready = Promise.withResolvers<void>(); f.setNotificationHandler(async m => { if (m === 'textDocument/didOpen') ready.resolve() })
  const controller = new AbortController(), work = host.execute({ ...req('diagnostics'), diagnosticsWaitMs: 5000 }, controller.signal).catch(e => e)
  await ready.promise; await Bun.sleep(5); const start = Date.now()
  if (kind === 'cancel') controller.abort(); else await host.close()
  expect(await work).toBeInstanceOf(Error); expect(Date.now() - start).toBeLessThan(1000)
}))
test.skipIf(process.platform === 'win32')('named pipes are rejected without waiting for a writer', () => withHost(async (f, host) => {
  expect(Bun.spawnSync(['mkfifo', join(f.root, 'pipe.ts')]).exitCode).toBe(0); const start = Date.now()
  await expect(host.execute(req('diagnostics', 'pipe.ts'))).rejects.toThrow('regular file'); expect(Date.now() - start).toBeLessThan(1000)
}))
