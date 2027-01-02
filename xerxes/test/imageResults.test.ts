// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterAll, beforeAll, expect, test } from 'bun:test'
import { mkdir, mkdtemp, readdir, realpath, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { encode as encodePng } from 'fast-png'

import { imageBudget, omittedScreenshotMarker, savedImagePaths, screenshotParts, supersedeScreenshotToolResults, withResultText } from '../src/context/screenshotSuperseder.js'
import { pruneToolResult, shedToolResults } from '../src/context/toolResultPruner.js'
import { imageSize } from '../src/core/imageFit.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { mcpErrorText, renderMcpResult } from '../src/mcp/resultImages.js'
import type { MCPContent } from '../src/mcp/types.js'
import { runWithActiveSession } from '../src/runtime/sessionContext.js'
import { activeScratch, sessionScratch, withSavedImages } from '../src/runtime/sessionScratch.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerViewImageTool } from '../src/tools/viewImage.js'
import type { ChatMessage } from '../src/types/messages.js'
import { toolCall } from './support/mockProvider.js'

const SESSION = 'aaaaaaaa1111'
let home = '', project = '', scratch = ''

/** Noise does not compress, so the PNG is as large as a real screenshot. */
function png(width: number, height: number, seed = 1): string {
  const data = new Uint8Array(width * height * 3)
  for (let i = 0, v = seed; i < data.length; i += 1) { v ^= v << 13; v ^= v >>> 17; v ^= v << 5; data[i] = v & 255 }
  return Buffer.from(encodePng({ width, height, data, channels: 3, depth: 8 })).toString('base64')
}
const image = (data: string): MCPContent => ({ type: 'image', data, mimeType: 'image/png' })
const capture = (data: string): string => JSON.stringify({
  _multimodal: true, content: [{ type: 'text', text: 'Screen capture: 20x20' }, { type: 'image_url', image_url: { url: `data:image/png;base64,${data}` } }], text_summary: 'Screen capture: 20x20',
})
const toolMessage = (content: string, id: string): ChatMessage => ({ role: 'tool', content, name: 'computer_use', tool_call_id: id })

beforeAll(async () => {
  const base = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-image-results-')))
  home = join(base, 'home'); project = join(base, 'project')
  await mkdir(home); await mkdir(project)
  scratch = sessionScratch(home, SESSION)!
})
afterAll(() => rm(join(home, '..'), { recursive: true, force: true }))

test('a large MCP image reaches the model as an image, with no base64 in the text', async () => {
  const data = png(500, 620)
  expect(data.length).toBeGreaterThan(900_000)
  const rendered = await renderMcpResult({ content: [{ type: 'text', text: 'Home screen' }, image(data)], structuredContent: { screenshot: data } }, scratch)
  const shot = screenshotParts(rendered)
  expect(shot?.images).toHaveLength(1)
  expect(imageSize(Buffer.from(shot!.images[0]!.data, 'base64'))).toMatchObject({ width: 500, height: 620 })
  expect(shot?.text).toContain('Home screen'); expect(shot?.text).toContain('attached image 1')
  expect(shot!.text.length).toBeLessThan(1_000)
})

test('results without images are unchanged, and unreadable images become a short note', async () => {
  const plain = { content: [{ type: 'text' as const, text: 'ok' }], structuredContent: { a: '' } }
  expect(await renderMcpResult(plain)).toBe(JSON.stringify(plain))
  const broken = Buffer.from('<svg/>'.repeat(5_000)).toString('base64')
  const note = await renderMcpResult({ content: [image(broken)] })
  expect(note).toContain('image not shown'); expect(note.length).toBeLessThan(300); expect(screenshotParts(note)).toBeUndefined()
  const failed = mcpErrorText({ isError: true, content: [{ type: 'text', text: 'denied' }, image(broken)] })
  expect(failed).toContain('denied'); expect(failed.length).toBeLessThan(200)
  const many = await renderMcpResult({ content: Array.from({ length: 10 }, (_, i) => image(png(4, 4, i + 1))) })
  expect(screenshotParts(many)?.images).toHaveLength(8); expect(many).toContain('only the first 8 images')
})

test('only the text of an image result is shortened', async () => {
  const rendered = await renderMcpResult({ content: [{ type: 'text', text: 'x'.repeat(50_000) }, image(png(20, 20))] })
  const short = withResultText(rendered, text => text.slice(0, 100))
  expect(screenshotParts(short)?.text).toHaveLength(100)
  expect(screenshotParts(short)?.images).toEqual(screenshotParts(rendered)!.images)
})

test('recent images stay until the budget is exceeded, and omitted ones reopen with ViewImage', async () => {
  const messages: ChatMessage[] = []
  for (let i = 0; i < 8; i += 1) {
    messages.push(toolMessage(withSavedImages(capture(png(20, 20, i + 1)), scratch), `call-${i}`))
    expect(supersedeScreenshotToolResults(messages, 8)).toBe(0)
  }
  messages.push(toolMessage(withSavedImages(capture(png(20, 20, 99)), scratch), 'call-8'))
  expect(supersedeScreenshotToolResults(messages, 8)).toBe(5)
  const kept = messages.filter(m => screenshotParts(m.content))
  expect(kept).toHaveLength(4); expect(screenshotParts(messages.at(-1)!.content)).toBeDefined()

  const [path] = savedImagePaths(messages[0]!.content)
  if (process.platform !== 'win32') expect((await stat(path!)).mode & 0o777).toBe(0o600)
  const registry = new ToolRegistry()
  registerViewImageTool(registry, new WorkspacePathResolver(project, undefined, [], activeScratch(home)))
  const view = (id: string) => runWithActiveSession({ id }, () => registry.execute(toolCall('ViewImage', { images: [{ path: path! }] }), { metadata: {} }))
  expect(screenshotParts(await view(SESSION))?.images[0]?.data).toBe(png(20, 20, 1))
  await expect(view('bbbbbbbb2222')).rejects.toThrow('escapes workspace root')
  expect(await readdir(project)).toEqual([])
})

test('the newest result stays whole even when it alone exceeds the budget', () => {
  const six = JSON.stringify({ _multimodal: true, content: Array.from({ length: 6 }, () => ({ type: 'image_url', image_url: { url: `data:image/png;base64,${png(4, 4)}` } })), text_summary: 'six' })
  const messages = [toolMessage(capture(png(4, 4)), 'a'), toolMessage(six, 'b')]
  expect(supersedeScreenshotToolResults(messages, 1)).toBe(1)
  expect(screenshotParts(messages[1]!.content)?.images).toHaveLength(6)
})

test('the budget follows the context window', () => {
  expect([undefined, 0, 8_000, 32_000, 128_000, 200_000, 1_000_000].map(imageBudget)).toEqual([8, 8, 1, 1, 6, 10, 12])
})

test('every way an image leaves the conversation keeps its path, and other text survives', async () => {
  const rendered = await renderMcpResult({ content: [{ type: 'text', text: 'Battery 80%' }, image(png(30, 30))] }, scratch), paths = savedImagePaths(rendered)
  expect(paths).toHaveLength(1)
  const marker = omittedScreenshotMarker(rendered)
  expect(marker).toContain('Battery 80%'); expect(savedImagePaths(marker)).toEqual(paths)
  expect(savedImagePaths(pruneToolResult(rendered, { maxChars: 500 }).content)).toEqual(paths)
  for (const content of [rendered, marker]) {
    const shed = shedToolResults([{ role: 'tool', content, tool_call_id: 'a' }], { budgetTokens: 0, keepRecent: 0, count: m => JSON.stringify(m).length })
    expect(shed.messages[0]!.content).toContain(paths[0]!)
  }
})
