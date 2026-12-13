// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { GENERATE_IMAGE_DEFINITION, generateImageTool } from '../src/tools/imageGen.js'
import { WorkspacePathError } from '../src/tools/pathSafety.js'
import { withTempDir } from './support/tempWorkspace.js'

const PNG_BYTES = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]
const PNG_BASE64 = Buffer.from(PNG_BYTES).toString('base64')

const imageRes = (text: string, n = 1) => new Response(JSON.stringify({
  id: 'resp-tool-1',
  choices: [{ message: { role: 'assistant', content: text, images: Array.from({ length: n }, () => ({ image_url: { url: `data:image/png;base64,${PNG_BASE64}` } })) } }],
  usage: { prompt_tokens: 5, completion_tokens: 100 },
}))

const opts = (workspaceRoot: string, handler: (url: string, init?: RequestInit) => Response) => ({
  resolveApiKey: () => 'sk-test', workspaceRoot,
  fetch: async (input: RequestInfo | URL, init?: RequestInit) => handler(String(input), init),
})

test('generate_image saves images inside the workspace and reports usage', () =>
  withTempDir(async root => {
    const calls: { url?: string; init?: RequestInit }[] = []
    const res = await generateImageTool({ prompt: 'a cat in space', model: 'openai/gpt-image-2' }, opts(root, (url, init) => {
      calls.push({ ...(init === undefined ? {} : { init }), url })
      return imageRes('here is your cat')
    }))
    expect(calls[0]?.url).toBe('https://openrouter.ai/api/v1/chat/completions')
    expect(res).toMatchObject({ model: 'openrouter/openai/gpt-image-2', text: 'here is your cat', stop_reason: 'stop', response_id: 'resp-tool-1' })
    expect(res.usage).toMatchObject({ input_tokens: 5, total_tokens: 105 })
    const saved = res.saved as { bytes: number; media_type: string; path: string }[]
    expect(saved).toHaveLength(1)
    expect(saved[0]).toMatchObject({ media_type: 'image/png', bytes: PNG_BYTES.length })
    expect(saved[0]?.path.startsWith('images/openai-gpt-image-2-')).toBe(true)
  }, 'xerxes-image-gen-test-'))

test('generate_image honors explicit output paths and multiple images', () =>
  withTempDir(async root => {
    const res = await generateImageTool({ prompt: 'two variants', output_path: 'assets/cover.png' }, opts(root, () => imageRes('', 2)))
    expect(res.saved).toEqual([
      { bytes: PNG_BYTES.length, media_type: 'image/png', path: 'assets/cover-1.png' },
      { bytes: PNG_BYTES.length, media_type: 'image/png', path: 'assets/cover-2.png' },
    ])
  }, 'xerxes-image-gen-test-'))

test('generate_image rejects workspace escapes and missing credentials', () =>
  withTempDir(async root => {
    await expect(generateImageTool({ prompt: 'x', output_path: '../outside.png' }, opts(root, () => imageRes('')))).rejects.toBeInstanceOf(WorkspacePathError)
    await expect(generateImageTool({ prompt: 'x' }, { ...opts(root, () => imageRes('')), resolveApiKey: () => '' })).rejects.toThrow(/no image API key configured/)
  }, 'xerxes-image-gen-test-'))

test('generate_image surfaces provider failures as typed errors', () =>
  withTempDir(async root => {
    await expect(generateImageTool({ prompt: 'x' }, opts(root, () => new Response('{"error":{"message":"quota"}}', { status: 402 })))).rejects.toThrow(/402/)
    await expect(generateImageTool({ prompt: 'x' }, opts(root, () => imageRes('text only, no images', 0)))).rejects.toThrow(/produced no images/)
  }, 'xerxes-image-gen-test-'))

test('the tool definition is well-formed for the registry', () => {
  expect(GENERATE_IMAGE_DEFINITION.function.name).toBe('generate_image')
  expect((GENERATE_IMAGE_DEFINITION.function.parameters as { required?: string[] }).required).toEqual(['prompt'])
})
