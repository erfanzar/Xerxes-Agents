// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ClientError, ValidationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { BrowserSession, registerBrowserTools, type BrowserDocument, type BrowserPort } from '../src/tools/browserTools.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { toolCall } from './support/mockProvider.js'

const exec = async (reg: ToolRegistry, name: string, args: JsonObject) =>
  JSON.parse(await reg.execute(toolCall(name, args), { metadata: {} })) as JsonObject

const documentFor = (url: string): BrowserDocument => ({
  url, title: new URL(url).pathname === '/next' ? 'Page next' : 'Page start', text: 'text '.repeat(1_000),
  elements: [{ ref: 'e1', tag: 'a', role: 'link', name: 'Next', href: 'https://example.test/next' }, { ref: 'e2', tag: 'input', role: 'textbox', name: 'Search' }],
  images: [{ src: 'https://example.test/image.png', alt: 'Example image' }], console: ['[log] ready'], scrollY: 0,
})

class FakeBrowserPort implements BrowserPort {
  readonly events: string[] = []; nextUrl: string | undefined; private current = documentFor('https://example.test/start')
  async navigate(url: string) { this.events.push('navigate:' + url); this.current = documentFor(this.nextUrl ?? url); this.nextUrl = undefined; return this.current }
  async back() { this.events.push('back'); this.current = documentFor('https://example.test/start'); return { ok: true, document: this.current } }
  async snapshot() { this.events.push('snapshot'); return this.current }
  async vision() { this.events.push('vision'); return { url: this.current.url, imageB64: 'UE5H', format: 'png', summary: this.current.title, text: 'visual summary' } }
  async getImages() { this.events.push('images'); return { url: this.current.url, images: this.current.images } }
  async consoleLog() { this.events.push('console'); return { url: this.current.url, console: this.current.console } }
  async click(ref: string) { this.events.push('click:' + ref); return ref !== 'e1' ? { ok: false, reason: 'unknown ref ' + ref } : { ok: true, note: 'clicked e1' } }
  async typeText(ref: string, text: string, o: { readonly submit: boolean }) { this.events.push(`type:${ref}:${text}:${o.submit}`); return ref !== 'e2' ? { ok: false, reason: 'unknown ref ' + ref } : { ok: true } }
  async press(key: string) { this.events.push('press:' + key); return { ok: true } }
  async scroll(dy: number) { this.events.push('scroll:' + dy); this.current = { ...this.current, scrollY: Math.max(0, this.current.scrollY + dy) }; return { ok: true, scrollY: this.current.scrollY, document: this.current } }
}

test('browser tool handlers delegate their full surface through an injected port', async () => {
  const port = new FakeBrowserPort(); const reg = new ToolRegistry()
  registerBrowserTools(reg, { session: new BrowserSession({ port }) })
  expect(await exec(reg, 'browser_navigate', { url: 'https://example.test/next' })).toEqual({ url: 'https://example.test/next', title: 'Page next', elements: 2 })
  const snap = await exec(reg, 'browser_snapshot', {})
  expect(snap.url).toBe('https://example.test/next'); expect((snap.text as string).length).toBe(4_000)
  expect(snap.elements).toEqual([
    { ref: 'e1', tag: 'a', role: 'link', name: 'Next', href: 'https://example.test/next' },
    { ref: 'e2', tag: 'input', role: 'textbox', name: 'Search', href: '' },
  ])
  expect(await exec(reg, 'browser_vision', {})).toEqual({ url: 'https://example.test/next', image_b64: 'UE5H', format: 'png', summary: 'Page next', text: 'visual summary' })
  expect(await exec(reg, 'browser_get_images', {})).toEqual({ url: 'https://example.test/next', images: [{ src: 'https://example.test/image.png', alt: 'Example image' }] })
  expect(await exec(reg, 'browser_console', {})).toEqual({ url: 'https://example.test/next', console: ['[log] ready'] })
  expect(await exec(reg, 'browser_click', { ref: 'e1' })).toEqual({ ok: true, ref: 'e1', note: 'clicked e1' })
  expect(await exec(reg, 'browser_type', { ref: 'e2', text: 'query', submit: true })).toEqual({ ok: true, ref: 'e2', submitted: true })
  expect(await exec(reg, 'browser_press', { key: 'Enter' })).toEqual({ ok: true, key: 'Enter' })
  expect(await exec(reg, 'browser_scroll', {})).toEqual({ ok: true, scroll_y: 400 })
  expect(await exec(reg, 'browser_back', {})).toEqual({ url: 'https://example.test/start', title: 'Page start', elements: 2, ok: true })
  expect(port.events).toEqual(['navigate:https://example.test/next', 'snapshot', 'vision', 'images', 'console', 'click:e1', 'type:e2:query:true', 'press:Enter', 'scroll:400', 'back'])
})

test('browser session blocks local input and rejects a port that reports an unsafe redirect', async () => {
  const port = new FakeBrowserPort(); const session = new BrowserSession({ port })
  await expect(session.navigate('file:///etc/passwd')).rejects.toBeInstanceOf(ValidationError)
  await expect(session.navigate('http://127.0.0.1/private')).rejects.toBeInstanceOf(ValidationError)
  expect(port.events).toEqual([])
  port.nextUrl = 'http://127.0.0.1/redirected'
  await expect(session.navigate('https://example.test/public')).rejects.toBeInstanceOf(ClientError)
  expect(port.events).toEqual(['navigate:https://example.test/public'])
})

test('browser action failures remain explicit and unconfigured browser tools do not pretend to succeed', async () => {
  const reg = new ToolRegistry(); registerBrowserTools(reg, { session: new BrowserSession({ port: new FakeBrowserPort() }) })
  expect(await exec(reg, 'browser_click', { ref: 'missing' })).toEqual({ ok: false, reason: 'unknown ref missing' })
  expect(await exec(reg, 'browser_type', { ref: 'missing', text: 'query' })).toEqual({ ok: false, reason: 'unknown ref missing' })
  const unconf = new ToolRegistry(); registerBrowserTools(unconf, {})
  await expect(unconf.execute(toolCall('browser_navigate', { url: 'https://example.test' }), { metadata: {} })).rejects.toThrow('no BrowserSession is configured')
})

test('browser session serializes port replacement behind an in-flight operation and closes the old port', async () => {
  const gate = Promise.withResolvers<void>(); const events: string[] = []
  const first: BrowserPort = {
    async navigate(url) { events.push('first:navigate:start'); await gate.promise; events.push('first:navigate:end'); return documentFor(url) },
    async close() { events.push('first:close') },
  }
  const second: BrowserPort = { async snapshot() { events.push('second:snapshot'); return documentFor('https://example.test/second') } }
  const session = new BrowserSession({ port: first })
  const nav = session.navigate('https://example.test/slow'); await Bun.sleep(0)
  const repl = session.setPort(second); const snap = session.snapshot()
  expect(events).toEqual(['first:navigate:start']); gate.resolve()
  await nav; await repl; expect((await snap).url).toBe('https://example.test/second')
  expect(events).toEqual(['first:navigate:start', 'first:navigate:end', 'first:close', 'second:snapshot'])
})

test('browser session keeps its old port when replacement close fails', async () => {
  let snapshots = 0
  const session = new BrowserSession({ port: { async snapshot() { snapshots += 1; return documentFor('https://example.test/old') }, async close() { throw new Error('close failed') } } })
  await expect(session.setPort({})).rejects.toThrow('close failed')
  expect((await session.snapshot()).url).toBe('https://example.test/old'); expect(snapshots).toBe(1)
})

test('browser session reports missing adapter capabilities rather than synthesizing state', async () => {
  await expect(new BrowserSession({ port: { async navigate(url) { return documentFor(url) } } }).snapshot()).rejects.toThrow('does not support snapshot')
})
