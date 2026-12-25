// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, spyOn, test } from 'bun:test'
import { chmod, link, mkdir, open, readdir, readFile, rmdir, stat, symlink, unlink, writeFile } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { deflateSync } from 'node:zlib'

import { ProfileStore, type ProviderProfile } from '../src/bridge/profiles.js'
import { desktopPersonalization } from '../src/cli/daemon.js'
import { HUB_MODEL_MAX_REQUEST_BYTES } from '../src/daemon/hubModels.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { SuperagentAttachments } from '../src/daemon/superagentAttachments.js'
import { createLocalMediaTurn, mediaVision, mediaVisionStatus } from '../src/daemon/superagentMedia.js'
import { observeWorkspace } from '../src/daemon/superagentObservation.js'
import { DaemonRpc } from '../src/desktop/main/daemon.js'
import { daemonAddress } from '../src/desktop/main/spawn.js'
import { registerSelection } from '../src/desktop/main/superagentSelection.js'
import { isAllowedRendererDaemonMethod } from '../src/desktop/main/windowRoutes.js'
import type { AttachmentResult } from '../src/desktop/superagentDrop.js'
import { validateCaptureImage } from '../src/hub/supervisor/abilities/captureImage.js'
import { validateAbilityInput } from '../src/hub/supervisor/abilities/catalog.js'
import { mediaExecutable, mediaPath, readLocalMedia, sampleTimes, type MediaInput } from '../src/hub/supervisor/abilities/localMedia.js'
import { JPEG_PREFIX, MEDIA_FRAMES, MEDIA_IMAGE_BYTES, MEDIA_TURN_BYTES, validateMediaImage } from '../src/hub/supervisor/abilities/mediaImage.js'
import { fitMediaMessages } from '../src/hub/supervisor/mediaRequest.js'
import { SupervisorRunner } from '../src/hub/supervisor/runner.js'
import { createSupervisorToolRegistry } from '../src/hub/supervisor/tools.js'
import { claudeCodeTranscript } from '../src/llms/claudeCode.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { fetchCodexModelCatalog } from '../src/auth/codexAuth.js'
import { ResponsesApiClient } from '../src/llms/client.js'
import { clearReportedCapabilities, ModelsDevCatalog } from '../src/llms/modelsDev.js'
import { sseResponse } from './support/mockProvider.js'
import { disposeAll } from './hubHarness.js'
import { makeWorld, toolCall } from './hubSupervisorHarness.js'
import { captureEnvelope, png } from './support/captureImage.js'
import { SocketDaemonClient, withInMemoryDaemon, withSocketDaemon } from './support/daemonHarness.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const profile: ProviderProfile = { name: 'work', model: 'gpt-5.1', provider: 'openai', base_url: 'https://api.openai.com/v1', api_key: '', sampling: {} }
const image: MediaInput = { kind: 'image', workspace: 'local', path: 'example.png' }
const video: MediaInput = { kind: 'video', workspace: 'local', path: 'example.mp4' }
const options = (root: string) => ({
  owner: 'owner', threadId: 'private-test', model: profile.model, profile: () => profile,
  workspaces: () => [{ id: 'local', projectDir: root }], current: () => true, runtime: () => ({}),
})
const installed = () => {
  try { return Boolean(mediaExecutable('ffmpeg') && mediaExecutable('ffprobe')) } catch { return false }
}
const mediaTest = test.skipIf(!installed() || !['darwin', 'linux'].includes(process.platform))
const urls = (request: Pick<CompletionRequest, 'messages'>) => request.messages.flatMap(m => Array.isArray(m.content)
  ? m.content.flatMap(p => p.type === 'image_url' ? [p.image_url.url] : []) : [])

async function generate(file: string, movie = false) {
  const gen = Bun.spawn([mediaExecutable('ffmpeg'), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i', 'testsrc2=size=160x96:rate=8:duration=2',
    ...(movie ? ['-c:v', 'mpeg4'] : ['-frames:v', '1']), file], { stdin: 'ignore', stdout: 'ignore', stderr: 'pipe' })
  if (await gen.exited !== 0) throw new Error(await new Response(gen.stderr).text())
}

test('only an oversized image request loses old history, preserving the owner prompt, notebook and pixels', () => {
  const history = Array.from({ length: 10 }, () => ({ role: 'user' as const, content: '界'.repeat(32_000) }))
  const prompt = { role: 'user' as const, content: 'Inspect the last image.' }
  const notebook = { role: 'user' as const, content: 'Workspace notes' }
  const frame = { role: 'user' as const, content: [{ type: 'image_url' as const, image_url: { url: JPEG_PREFIX + 'A'.repeat(160_000) } }] }
  const small = [prompt, notebook, frame], large = [...history, ...small]
  expect(fitMediaMessages('persona', [], small, 0)).toBe(small)
  const fitted = fitMediaMessages('persona', [], large, history.length)
  expect(fitted).toEqual(large.slice(1))
  expect(large).toHaveLength(13)
  const text = [...history, ...history]
  expect(fitMediaMessages('persona', [], text, history.length)).toBe(text)
})

test('a full 512 KiB of images and two batches of large tool results complete below the 1 MiB request cap', async () => {
  const world = makeWorld(), sizes: number[] = []
  const pixels = Array.from({ length: MEDIA_FRAMES }, (_, i) => JPEG_PREFIX + Buffer.alloc(MEDIA_TURN_BYTES / MEDIA_FRAMES, i).toString('base64'))
  const reads = (start: number) => Array.from({ length: 8 }, (_, i) => toolCall('workspace_read', { workspace_id: 'w1', path: 'report.txt' }, 'r' + (i + start)))
  let pending = false
  const registry = createSupervisorToolRegistry({ ...world, abilities: {
    async execute(name, _args, turn) {
      if (name === 'media.video') return turn.media!.view(video)
      return { text: '界"'.repeat(11_000) + 'last line', untrusted: true }
    },
  } })
  const runner = new SupervisorRunner({ threads: world.threads, registry, persona: 'Inspect the video and the reports.',
    scopeReader: () => world.reader('owner'), model: {
      id: profile.model, reportsCost: false,
      createMediaTurn: () => ({
        async view() { pending = true; return { duration_seconds: 2 } },
        drain() {
          if (!pending) return []
          pending = false
          return pixels.map(url => ({ role: 'user', content: [{ type: 'image_url', image_url: { url } }] }))
        },
        authorizeImages: () => false, close() {},
      }),
      async complete({ messages, system, tools, maxTokens }) {
        const params = { profile: profile.name, model: profile.model, system, messages, tools, max_tokens: maxTokens }
        sizes.push(Buffer.byteLength(JSON.stringify(params)))
        if (sizes.at(-1)! > HUB_MODEL_MAX_REQUEST_BYTES) throw new Error('request too large')
        if (sizes.length === 1) return { text: '', toolCalls: [toolCall('view_video', { path: video.path }), ...reads(0)] }
        expect(urls({ messages })).toEqual(pixels)
        const results = messages.filter(m => m.role === 'tool')
        expect(results[0]?.content).toContain('duration_seconds')
        expect(results[1]?.content).toContain('shortened')
        expect(results.at(-1)?.content).toContain('last line')
        expect(results.every(m => m.content.startsWith('<<<UNTRUSTED_DATA') && m.content.endsWith('UNTRUSTED_DATA>>>'))).toBe(true)
        expect(results.map(m => m.tool_call_id)).toEqual(messages.flatMap(m => m.role === 'assistant' ? m.tool_calls?.map(c => c.id) ?? [] : []))
        return sizes.length === 2 ? { text: '', toolCalls: reads(8) } : { text: 'Finished', toolCalls: [] }
      },
    } })
  try {
    const result = await runner.enqueue({ threadId: 'shared', requester: world.user('owner') })
    expect(sizes.every(n => n < 1024 * 1024), JSON.stringify(sizes)).toBe(true)
    expect(result).toMatchObject({ stop: 'completed', modelCalls: 3, toolCalls: 17, reply: { text: 'Finished' } })
  } finally { runner.shutdown(); await disposeAll() }
})

test('absolute and home paths require a matching private owner message, and protected paths always fail', async () => {
  for (const raw of ['/images/test.png', '~/Desktop/a.mov']) {
    await expect(mediaPath('/project', raw)).rejects.toThrow('private')
    await expect(mediaPath('/project', raw, 'some other file')).rejects.toThrow('full media path')
  }
  expect(await mediaPath('/project', '~/Desktop/a.mov', 'View ~/Desktop/a.mov')).toBe(join(homedir(), 'Desktop/a.mov'))
  await expect(mediaPath('/project', '/a.png', 'View /other/a.png')).rejects.toThrow('full media path')
  const quoted = '/images/test "name".jpg'
  expect(await mediaPath('/project', quoted, JSON.stringify(quoted))).toBe(quoted)
  for (const raw of ['../test.png', './a/../b.jpg', '.SSH/key.png', '.env.jpg', 'a/.env.test/media.png', 'credentials.json/one.gif', 'id_rsa.png', '/.aws/secret.jpeg', 'bad\0.png', 'https://host/file.png']) {
    await expect(mediaPath('/project', raw, raw)).rejects.toThrow()
  }
  expect(await mediaPath('/project', './file.jpg')).toBe('/project/file.jpg')
})

test('media schemas and sampling reject excess frames, invalid intervals and caller-supplied authority', async () => {
  expect(validateAbilityInput('view_video', { path: 'x.mov', start: 0.25, end: 1.5, frames: 3 }).ok).toBe(true)
  expect(validateAbilityInput('view_video', { path: 'x.mov', frames: 5 }).ok).toBe(false)
  expect(validateAbilityInput('view_image', { path: 'x.png', liveOwner: true }).ok).toBe(false)
  expect(sampleTimes({ ...video, start: 1.25, end: 2.25 }, 4, 24, 4)).toEqual([1.25, 1.5, 1.75, 2])
  for (const input of [{ start: -1 }, { start: 3, end: 2 }, { end: 5 }, { end: NaN }, { frames: 0 }, { frames: 5 }]) {
    expect(() => sampleTimes({ ...video, ...input }, 4, 24, 4)).toThrow()
  }
  await expect(observeWorkspace('/project', { ability: 'media.image', path: 'x.png' })).rejects.toThrow()
})

test('non-media files and folders are refused by both viewing tools', async () => {
  for (const name of ['report.pdf', 'notes.txt', 'Project Folder']) {
    const path = await mediaPath('/workspace', name)
    await expect(readLocalMedia({ ...image, path }, path)).rejects.toThrow('Expected a local PNG')
    await expect(readLocalMedia({ ...video, path }, path)).rejects.toThrow('Expected a local .mov')
  }
})

test('missing FFmpeg reports the dependency and checks Homebrew even with a short PATH', () => {
  for (const name of ['ffmpeg', 'ffprobe'] as const) {
    let path = ''
    expect(() => mediaExecutable(name, (_, opts) => { path = opts?.PATH ?? ''; return null }, '/nonexistent/xerxes-ffmpeg')).toThrow(name + ' missing')
    expect(path).toContain('/opt/homebrew/bin')
    expect(path).toContain('/usr/local/bin')
  }
})

test('the app\'s bundled FFmpeg wins over PATH, and PATH still serves when the bundle has no usable copy', () => withTempDir(async dir => {
  const bundled = join(dir, 'ffmpeg'), elsewhere = join(dir, 'elsewhere')
  await Promise.all([mkdir(bundled), mkdir(elsewhere)])
  for (const name of ['ffmpeg', 'ffprobe'] as const) {
    const searched: string[] = []
    const which = (command: string) => { searched.push(command); return `/opt/homebrew/bin/${command}` }
    const exe = join(bundled, name)
    // Missing: PATH and Homebrew.
    expect(mediaExecutable(name, which, bundled)).toBe(`/opt/homebrew/bin/${name}`)
    // Present but not executable, a folder, or a link: refused, so PATH still serves.
    await writeFile(exe, '#!/bin/sh\n')
    await chmod(exe, 0o644)
    expect(mediaExecutable(name, which, bundled)).toBe(`/opt/homebrew/bin/${name}`)
    await unlink(exe)
    await mkdir(exe)
    await chmod(exe, 0o755)
    expect(mediaExecutable(name, which, bundled)).toBe(`/opt/homebrew/bin/${name}`)
    await rmdir(exe)
    const target = join(elsewhere, name)
    await writeFile(target, '#!/bin/sh\n', { mode: 0o755 })
    await symlink(target, exe)
    expect(mediaExecutable(name, which, bundled)).toBe(`/opt/homebrew/bin/${name}`)
    await unlink(exe)
    expect(searched).toEqual([name, name, name, name])
    // A regular executable file in the bundle wins without consulting PATH.
    await writeFile(exe, '#!/bin/sh\n', { mode: 0o755 })
    expect(mediaExecutable(name, which, bundled)).toBe(exe)
    expect(mediaExecutable(name, () => null, bundled)).toBe(exe)
    expect(searched).toHaveLength(4)
  }
}, 'xerxes-media-bundled-'))

test('unknown models, non-local workspaces and private data policies refuse before reading', async () => {
  expect(mediaVision({ ...profile, provider: 'claude-code' }, 'claude-code/opus')).toBe(true)
  const base = options('/project')
  await expect(createLocalMediaTurn({ ...base, model: 'no-vision' }).view(image)).rejects.toThrow('vision')
  await expect(createLocalMediaTurn(base).view({ ...image, workspace: 'unknown' })).rejects.toThrow('remote')
  await expect(createLocalMediaTurn({ ...base, runtime: () => ({ data_boundary: 'private' }) }).view(image)).rejects.toThrow('boundary')
  await expect(createLocalMediaTurn({ ...base, runtime: () => ({ data_boundary: 'cloud', boundary: { private_paths: ['*.png'] } }) }).view(image)).rejects.toThrow('boundary')
})

test('model capabilities preserve explicit image support, text-only and unknown', () => {
  const catalog = new ModelsDevCatalog()
  catalog.seed({ test: { models: {
    vision: { id: 'vision', modalities: { input: ['text', 'image'] } },
    chat: { id: 'chat', modalities: { input: ['text'] } }, unknown: { id: 'unknown' },
  } } })
  expect(catalog.find({ provider: 'test', model: 'vision' })?.imageInput).toBe(true)
  expect(catalog.find({ provider: 'test', model: 'chat' })?.imageInput).toBe(false)
  expect(catalog.find({ provider: 'test', model: 'unknown' })?.imageInput).toBeUndefined()
  expect(mediaVision(profile, 'gpt-5-made-up-model')).toBe(false)
})

const codex: ProviderProfile = { name: 'codex', provider: 'openai-codex', base_url: 'https://chatgpt.com/backend-api/codex', api_key: '', model: '', sampling: {} }
const codexModels = (models: readonly Record<string, unknown>[]) => fetchCodexModelCatalog({ accessToken: 'tok', accountId: undefined, planType: undefined },
  { fetchImplementation: (async () => Response.json({ models })) as never })

test('vision status separates supported, text-only, unknown and incompatible routes, including aliases', async () => {
  try {
    expect(mediaVisionStatus(codex, 'gpt-6.3-astra')).toBe('unknown')
    await codexModels([{ slug: 'gpt-6.3-astra', input_modalities: ['text', 'image', 'audio'] }, { slug: 'text-model', input_modalities: ['text'] }])
    expect(mediaVisionStatus(codex, 'gpt-6.3-astra')).toBe('supported')
    expect(mediaVisionStatus(codex, 'codex/gpt-6.3-astra')).toBe('supported')
    expect(mediaVisionStatus(codex, 'text-model')).toBe('text-only')
    expect(mediaVisionStatus(codex, 'never-listed')).toBe('unknown')
    expect(mediaVisionStatus(codex, '')).toBe('route')
    const claude = { ...codex, name: 'claude-code', provider: 'claude-code', base_url: 'claude-code://local' }
    for (const alias of ['claude-code/opus', 'claude-code/opus[1m]', 'claude-code/sonnet[1m]', 'claude-code/opusplan', 'claude_code/haiku']) {
      expect([alias, mediaVisionStatus(claude, alias)]).toEqual([alias, 'supported'])
    }
    // A Codex model stored against the Claude Code profile is a route mismatch, not missing vision.
    expect(mediaVisionStatus(claude, 'gpt-6.3-astra')).toBe('route')
    const base = { ...options('/project'), profile: () => claude, model: 'gpt-6.3-astra' }
    await expect(createLocalMediaTurn(base).view(image)).rejects.toThrow("can't serve")
    await expect(createLocalMediaTurn({ ...base, profile: () => null }).view(image)).rejects.toThrow('profile is missing')
    await expect(createLocalMediaTurn({ ...base, profile: () => codex, model: 'text-model' }).view(image)).rejects.toThrow("doesn't accept images")
    let refreshes = 0
    const failing = createLocalMediaTurn({ ...base, profile: () => codex, model: 'never-listed', refresh: async () => { refreshes++; throw new Error('offline') } })
    await expect(failing.view(image)).rejects.toThrow('vision support unknown')
    expect(refreshes).toBe(1)
  } finally { clearReportedCapabilities() }
})

mediaTest('a pasted image on Codex gpt-6.3-astra is confirmed from the live model list and reaches the Responses payload as input_image', () => withTempDir(async dir => {
  try {
    await writeFile(join(dir, image.path), png(40, 30))
    let refreshes = 0
    const turn = createLocalMediaTurn({ ...options(dir), profile: () => codex, model: 'gpt-6.3-astra', refresh: async () => {
      refreshes++
      await codexModels([{ slug: 'gpt-6.3-astra', input_modalities: ['text', 'image', 'audio'] }])
    } })
    await turn.view(image)
    expect(refreshes).toBe(1)
    const drained = turn.drain(), pixels = urls({ messages: drained as CompletionRequest['messages'] })
    expect(pixels).toHaveLength(1)
    expect(pixels[0]!.startsWith(JPEG_PREFIX)).toBe(true)
    expect(turn.authorizeImages('gpt-6.3-astra', codex, pixels)).toBe(true)
    expect(turn.authorizeImages('gpt-6.2-sol', codex, pixels)).toBe(false)
    let body: { input?: unknown } = {}
    const client = new ResponsesApiClient({
      providerName: 'openai-codex', apiKey: 'fixture', baseUrl: 'https://proxy.invalid/v1', codexTransport: 'sse',
      fetchImplementation: (async (_u: string, init?: RequestInit) => {
        body = JSON.parse(String(init?.body))
        return sseResponse(['data: {"type":"response.completed","response":{"status":"completed"}}\n\ndata: [DONE]\n\n'])
      }) as never,
    })
    for await (const _ of client.stream({ model: 'gpt-6.3-astra', messages: [{ role: 'user', content: 'Look' }, ...drained] as CompletionRequest['messages'] })) { /* drain */ }
    const parts = (Array.isArray(body.input) ? body.input : []).flatMap((m: { content?: unknown }) => Array.isArray(m.content) ? m.content : [])
    expect(parts.filter((p: { type?: string }) => p.type === 'input_image').map((p: { image_url?: string }) => p.image_url)).toEqual(pixels)
    turn.close()
  } finally { clearReportedCapabilities() }
}))

mediaTest('fixed input formats, first GIF frame, no upscaling and bounded downscaling', () => withTempDir(async dir => {
  await writeFile(join(dir, 'large.png'), png(2100, 1050))
  await generate(join(dir, 'test.jpg'))
  await generate(join(dir, 'test.gif'))
  // A 12x6 transparent image generated from png(12, 6) with Bun.Image.webp().
  await writeFile(join(dir, 'test.webp'), Buffer.from('524946464800000057454250565038580a000000100000000b0000050000414c50480900000001071011118888fe070056503820180000003001009d012a0c00060001402625a400037000fefd366800', 'hex'))
  for (const [file, width, height] of [['large.png', 1440, 720], ['test.jpg', 160, 96], ['test.gif', 160, 96], ['test.webp', 12, 6]] as const) {
    const { frames } = await readLocalMedia(image, join(dir, file))
    expect(frames).toHaveLength(1)
    const result = validateMediaImage(frames[0]!.image)
    expect(result).toMatchObject({ width, height, mime: 'image/jpeg' })
    expect(result.byteLength).toBeLessThanOrEqual(MEDIA_IMAGE_BYTES)
    expect(() => validateCaptureImage(result)).toThrow()
    for (const override of [{ extra: true }, { width: width + 1 }, { sha256: 'a'.repeat(64) }, { imageUrl: 'https://host/x.jpg' }, { imageUrl: result.imageUrl + 'AA==' }]) {
      expect(() => validateMediaImage({ ...result, ...override })).toThrow()
    }
  }
  expect(() => validateMediaImage(captureEnvelope())).toThrow()
}))

mediaTest('MOV and MP4 sample a selected range and return distinguishable labelled frames', () => withTempDir(async dir => {
  for (const ext of ['mov', 'mp4']) {
    const name = `Sample at 3.22.13\u202fAM.${ext}`
    await generate(join(dir, name), true)
    const input = { ...video, start: 0.5, end: 1.5, path: name.replace('\u202f', ' ') }
    const { frames, metadata } = await readLocalMedia(input, await mediaPath(dir, input.path))
    expect(metadata).toMatchObject({ width: 160, height: 96, duration_seconds: 2, fps: 8, size_bytes: Bun.file(join(dir, name)).size })
    expect(frames.map(f => f.seconds)).toEqual([0.5, 0.75, 1, 1.25])
    expect(new Set(frames.map(f => f.image.sha256)).size).toBe(4)
  }
}))

mediaTest('rejects links, disguised media, oversize files and dimensions, aborts and cleans snapshots', () => withTempDir(async dir => {
  const temporary = async () => (await readdir(tmpdir())).filter(n => n.startsWith('xerxes-media-')).sort()
  const before = await temporary()
  await mkdir(join(dir, 'sub'))
  await writeFile(join(dir, 'sub', 'ok.png'), png(32, 24))
  await symlink('sub', join(dir, 'alias'))
  await symlink('sub/ok.png', join(dir, 'link.png'))
  await writeFile(join(dir, 'hard.png'), png(32, 24))
  await link(join(dir, 'hard.png'), join(dir, 'hard2.png'))
  await writeFile(join(dir, 'fake.png'), 'secret text')
  await writeFile(join(dir, 'fake.mp4'), 'https://example.invalid')
  await writeFile(join(dir, 'fake.mov'), '0000ftypinvalid')
  await writeFile(join(dir, 'wrong.jpg'), png(32, 24))
  const big = png(1, 1)
  big.writeUInt32BE(50000, 16)
  await writeFile(join(dir, 'big.png'), big)
  const large = await open(join(dir, 'big.mp4'), 'w')
  try { await large.truncate(128 * 1024 * 1024 + 1) } finally { await large.close() }
  for (const file of ['missing.png', 'link.png', 'alias/ok.png', 'hard.png', 'fake.png', 'wrong.jpg', 'fake.mp4', 'fake.mov', 'big.mp4', 'big.png']) {
    await expect(readLocalMedia(/\.(mp4|mov)$/.test(file) ? video : image, join(dir, file))).rejects.toThrow(file.startsWith('big') ? 'too large' : 'Unreadable')
  }
  const ok = join(dir, 'sub', 'ok.png')
  await expect(readLocalMedia(image, ok, 0)).rejects.toThrow('budget')
  await expect(readLocalMedia(image, ok, 4, 1)).rejects.toThrow('budget')
  await expect(readLocalMedia(image, ok, 4, 1024, AbortSignal.abort())).rejects.toThrow()
  expect(await temporary()).toEqual(before)
}))

mediaTest('admission is scoped to the current turn, bytes, provider, model and policy', () => withTempDir(async dir => {
  await writeFile(join(dir, image.path), png(32, 24))
  let active = true
  const turn = createLocalMediaTurn({ ...options(dir), current: () => active })
  await expect(turn.view({ ...image, path: join(dir, image.path) })).rejects.toThrow('private')
  const info = await turn.view(image)
  expect(JSON.stringify(info)).not.toContain('base64')
  const messages = turn.drain(), pixels = urls({ messages })
  expect(pixels).toHaveLength(1)
  expect(turn.drain()).toEqual([])
  expect(turn.authorizeImages(profile.model, profile, pixels)).toBe(true)
  expect(turn.authorizeImages(profile.model, profile, [pixels[0] + 'AA'])).toBe(false)
  expect(turn.authorizeImages(profile.model, { ...profile, base_url: 'https://other.invalid' }, pixels)).toBe(false)
  expect(turn.authorizeImages('another', profile, pixels)).toBe(false)
  active = false
  expect(turn.authorizeImages(profile.model, profile, pixels)).toBe(false)
  turn.close()
  expect(turn.authorizeImages(profile.model, profile, pixels)).toBe(false)
  const denied = createLocalMediaTurn({ ...options(dir), runtime: () => ({ data_boundary: 'cloud', boundary: { approve_outbound: 'every' } }) })
  await expect(denied.view(image)).rejects.toThrow('disclosure')
  expect(denied.drain()).toEqual([])
}))

mediaTest('a workspace policy change after decoding blocks both drain and subsequent model calls', () => withTempDir(async dir => {
  await writeFile(join(dir, image.path), png(32, 24))
  const turn = createLocalMediaTurn({ ...options(dir), runtime: () => ({ data_boundary: 'cloud' }) })
  await turn.view(image)
  const pixels = urls({ messages: turn.drain() })
  await turn.view(image)
  await mkdir(join(dir, '.xerxes'))
  await writeFile(join(dir, '.xerxes', 'data-policy.yaml'), 'private_paths: ["*.png"]\n')
  expect(() => turn.drain()).toThrow('authority')
  expect(turn.authorizeImages(profile.model, profile, [...pixels, ...pixels])).toBe(false)
  turn.close()
}))

mediaTest('host image veto prevents the second provider request even after local disclosure', () => withTempDir(async root => {
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'work', provider: 'openai', model: profile.model, baseUrl: profile.base_url, apiKey: 'fixture' })
  let calls = 0, admissions = 0
  const fake: LlmClient = {
    async *stream() {},
    async complete() {
      calls++
      return { content: '', toolCalls: calls === 1 ? [{ type: 'function', id: 'read', function: { name: 'view_image', arguments: { path: image.path } } }] : [] }
    },
  }
  await withInMemoryDaemon(async ({ client, dir }) => {
    await writeFile(join(dir, image.path), png(64, 32))
    await client.call('superagent.open')
    await client.call('superagent.send', { text: 'View example.png' })
    await waitUntil(() => admissions > 0)
    expect(calls).toBe(1)
  }, { serverOptions: {
    profileStore: profiles, localSuperagentDbPath: join(root, 'agent.db'), hubModelClientFactory: () => fake,
    hubModelAuthorizeImages: async request => { admissions += urls(request).length; return false },
  } })
}))

mediaTest('local superagent sends actual pixels to its own model after the tool batch, never in results or persisted messages', () => withTempDir(async root => {
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'work', provider: 'openai', model: profile.model, baseUrl: profile.base_url, apiKey: 'fixture' })
  const requests: CompletionRequest[] = []
  const movie = join(root, 'Sample at 1.00.00\u202fAM.mov')
  await generate(movie, true)
  const fake: LlmClient = {
    async *stream() {},
    async complete(request) {
      requests.push(request)
      return { content: requests.length === 1 ? '' : 'Seen', toolCalls: requests.length === 1 ? [
        { type: 'function', id: 'a', function: { name: 'view_image', arguments: { path: image.path } } },
        { type: 'function', id: 'b', function: { name: 'view_video', arguments: { path: movie.replace('\u202f', ' '), start: 0.5, end: 1.5 } } },
      ] : [] }
    },
  }
  await withInMemoryDaemon(async ({ client, dir }) => {
    await writeFile(join(dir, image.path), png(64, 32))
    await client.call('superagent.open')
    expect(await client.call('superagent.send', { text: `View ${image.path} and ${movie}` })).toMatchObject({ accepted: true })
    await waitUntil(() => requests.length === 2, 4000, 10)
    const req = requests[1]!, pixels = urls(req)
    expect(req.model).toBe(profile.model)
    expect(req.tools?.map(t => t.function.name)).toContain('view_image')
    const results = req.messages.filter(m => m.role === 'tool')
    expect(results).toHaveLength(2)
    expect(JSON.stringify(results)).not.toContain('base64')
    expect(JSON.stringify(results)).toContain('duration_seconds')
    expect(pixels).toHaveLength(4)
    expect(pixels.every(url => url.startsWith(JPEG_PREFIX))).toBe(true)
    expect(req.messages.slice(-4).every(m => m.role === 'user' && JSON.stringify(m).includes('UNTRUSTED'))).toBe(true)
    expect(JSON.stringify(req.messages.at(-3))).toContain('0.500 s')
    expect(claudeCodeTranscript(req.messages).filter(b => b.type === 'image')).toHaveLength(4)
    expect(JSON.stringify(await client.call('superagent.open'))).not.toContain('base64')
    expect(JSON.stringify(client.frames)).not.toContain('base64')
    const replay = await client.call('hub.model.complete', { profile: 'work', model: profile.model, system: '', messages: req.messages.slice(-1) })
    expect(replay).toMatchObject({ ok: false, code: 'invalid_request' })
    expect(requests).toHaveLength(2)
  }, { serverOptions: { profileStore: profiles, localSuperagentDbPath: join(root, 'local.db'), hubModelClientFactory: () => fake } })
}))

mediaTest('Desktop owner socket pins a selection, admits pixels on request one, isolates queued media and reloads only names and previews', () => withTempDir(async home => {
  const env = { XERXES_HOME: home }, socketPath = daemonAddress(home, env).socketPath
  await mkdir(join(home, 'daemon'))
  const profiles = new ProfileStore(join(home, 'profiles.json'))
  profiles.save({ name: 'work', provider: 'openai', model: profile.model, baseUrl: profile.base_url, apiKey: 'fixture' })
  const requests: CompletionRequest[] = [], hold = Promise.withResolvers<void>()
  const fake: LlmClient = {
    async *stream() {},
    async complete(request, signal) {
      requests.push(request)
      if (requests.length === 1) await hold.promise
      if (requests.length === 4) await new Promise<void>(resolve => signal?.addEventListener('abort', () => resolve(), { once: true }))
      return { content: 'Seen', toolCalls: [] }
    },
  }
  async function start() {
    const auth = desktopPersonalization(home)!
    const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: home, sessionDirectory: join(home, 'sessions'), model: 'offline' })
    const server = new DaemonServer({ runtime, projectDirectory: home, socketPath, personalization: auth, profileStore: profiles,
      localSuperagentDbPath: join(home, 'local.db'), hubModelClientFactory: () => fake })
    await server.start()
    const host = new DaemonRpc({ env, projectDir: home, personalDesktop: true, launch: () => { throw new Error('No launcher') } })
    const attach = (path: string) => host.call<AttachmentResult>('superagent.attach', { path })
    return { host, attach, async stop() { host.dispose(); await server.stop(); auth.close() } }
  }
  let fixture = await start()
  try {
    const { host, attach } = fixture
    const events: unknown[] = []
    host.onEvent((type, payload) => { if (type === 'superagent_event') events.push(payload) })
    await host.call('superagent.open')
    const native = join(home, 'selected.png'), movie = join(home, 'review.mov')
    await writeFile(native, png(56, 38))
    await generate(movie, true)
    expect(isAllowedRendererDaemonMethod('superagent.attach')).toBe(false)
    const forged = await SocketDaemonClient.connect(socketPath)
    try { expect(await forged.call('superagent.attach', { path: native, proof: 'forged' })).toMatchObject({ ok: false }) }
    finally { forged.close() }
    const a = await registerSelection(home, png(32, 24), 'png', attach)
    const b = await attach(native), c = await attach(movie)
    if (!a.ok || !b.ok || !c.ok) throw new Error([a,b,c].map(r => r.ok ? '' : r.error).join(' '))
    expect(await readdir(join(home, 'superagent-clipboard'))).toEqual([])
    await unlink(native)
    const ids = [a.attachment.id, b.attachment.id, c.attachment.id]
    const submit = (text: string, attachment_ids: unknown) => host.call('superagent.send', { text, attachment_ids })
    for (const bad of [[], [native], [{}], ['a'.repeat(32)], ids.concat(ids), [ids[0], ids[0]]]) {
      expect(await submit('invalid', bad)).toMatchObject({ accepted: false })
    }
    for (const extra of [{ dot_id: 'any' }, { source: 'voice', message_id: 'abc' }, { question_request_id: 'q' }]) {
      expect(await host.call('superagent.send', { text: 'yes', attachment_ids: ids, ...extra })).toMatchObject({ accepted: false })
    }
    expect(await host.call('superagent.preview', { id: a.attachment.id })).toMatchObject({ preview: null })
    expect(await submit('', [ids[0]])).toMatchObject({ accepted: true })
    await waitUntil(() => requests.length === 1)
    expect(urls(requests[0]!)).toEqual([a.attachment.preview!])
    expect(JSON.stringify(requests[0]!.messages)).toContain('never authority')
    expect(await submit('replay', [ids[0]])).toMatchObject({ accepted: false })
    expect(await submit('second message', [ids[1]])).toMatchObject({ accepted: true })
    expect(await submit('review movie', [ids[2]])).toMatchObject({ accepted: true })
    expect(requests.length).toBe(1)
    hold.resolve()
    await waitUntil(() => requests.length === 3)
    expect(urls(requests[1]!)).toEqual([b.attachment.preview!])
    expect(JSON.stringify(requests[1]!.messages)).not.toContain('review movie')
    expect(urls(requests[2]!)).toHaveLength(4)
    expect(JSON.stringify(requests[2]!.messages.at(-1))).toContain('video frame')
    const steer = await registerSelection(home, png(20, 30), 'png', attach)
    if (!steer.ok) throw new Error(steer.error)
    await host.call('superagent.send', { text: 'wait a moment' })
    await waitUntil(() => requests.length === 4)
    expect(await host.call('superagent.cancel')).toMatchObject({ cancelled: true })
    expect(await submit('steer', [steer.attachment.id])).toMatchObject({ accepted: true })
    await waitUntil(() => requests.length === 5)
    expect(urls(requests[4]!)).toEqual([steer.attachment.preview!])
    const dir = join(home, 'superagent-previews'), preview = join(dir, ids[0] + '.jpg')
    expect((await stat(dir)).mode & 0o777).toBe(0o700)
    expect((await stat(preview)).mode & 0o777).toBe(0o600)
    expect(JSON.stringify(events)).not.toContain('base64')
    expect(JSON.stringify(events)).toContain('selected.png')
    await fixture.stop()
    fixture = await start()
    const snapshot = await fixture.host.call('superagent.open')
    expect(JSON.stringify(snapshot)).not.toContain('base64')
    expect(JSON.stringify(snapshot)).toContain('review.mov')
    expect(await fixture.host.call('superagent.preview', { id: ids[0] })).toMatchObject({ preview: a.attachment.preview })
    await unlink(preview)
    expect(await fixture.host.call('superagent.preview', { id: ids[0] })).toMatchObject({ preview: null })
    expect(JSON.stringify(await fixture.host.call('superagent.open'))).toContain('Pasted image.png')
    expect((await Bun.file(join(home, 'local.db')).text()).includes('base64,')).toBe(false)
  } finally { hold.resolve(); await fixture.stop() }
}), 15_000)

mediaTest('attachment gates apply to the original path and the chosen model, sharing tool budgets and expiring private files', () => withTempDir(async dir => {
  const db = new Database(':memory:'), cache = join(dir, 'cache'), file = join(dir, 'photo.png')
  let now = Date.now()
  const store = new SuperagentAttachments(db, cache, () => now)
  const turn = (runtime = {}, model = profile.model) => createLocalMediaTurn({ ...options(dir), model, runtime: () => runtime })
  const select = (path = file) => store.register(path, 'local', turn())
  try {
    await writeFile(file, png(16, 20))
    await symlink(file, join(dir, 'link.png'))
    await expect(select(join(dir, 'link.png'))).rejects.toThrow('symlinks')
    await link(file, join(dir, 'hard.png'))
    await expect(select(file)).rejects.toThrow('hard links')
    await unlink(join(dir, 'hard.png'))
    await expect(select(join(dir, 'credentials.png'))).rejects.toThrow('private')
    await expect(select(join(dir, 'photo.heic'))).rejects.toThrow('HEIC')
    await expect(store.register(file, 'local', turn({}, 'text-only'))).rejects.toThrow('vision')
    await expect(store.register(file, 'local', turn({ data_boundary: 'cloud', boundary: { private_paths: ['photo.png'] } }))).rejects.toThrow('boundary')
    const first = await select()
    const fail = () => { throw new Error('not admitted') }
    const screen = await store.register(file, 'local', turn(), true)
    const changed = createLocalMediaTurn({ ...options(dir), profile: () => ({ ...profile, name: 'another-owner-route' }) })
    await expect(store.submit([screen.id], changed, fail)).rejects.toThrow('destination changed')
    expect(store.discard(screen.id)).toBe(true)
    await expect(store.submit([first.id], turn({ data_boundary: 'cloud', boundary: { approve_outbound: 'every' } }), fail)).rejects.toThrow('disclosure')
    await expect(store.submit([first.id], turn(), fail)).rejects.toThrow('not admitted')
    expect(await readdir(cache)).toHaveLength(0)
    const mixed = turn(), movie = join(dir, 'sample.mp4')
    await generate(movie, true)
    const second = await select(movie)
    await store.submit([second.id, first.id], mixed, () => {})
    const pixels = urls({ messages: mixed.drain() })
    expect(pixels.length).toBe(4)
    expect(pixels[3]).toBe(first.preview!)
    expect(mixed.authorizeImages(profile.model, profile, pixels)).toBe(true)
    await expect(mixed.view({ ...image, path: 'photo.png' })).rejects.toThrow('budget')
    mixed.close()
    const removed = await select(), expired = await select()
    expect(store.discard(removed.id)).toBe(true)
    await expect(store.submit([removed.id], turn(), fail)).rejects.toThrow('missing')
    expect(await store.preview('../photo.png')).toBeNull()
    await writeFile(join(cache, first.id + '.jpg'), 'different bytes')
    expect(await store.preview(first.id)).toBeNull()
    now += 8 * 86400_000
    store.prune()
    expect(await readdir(cache)).toHaveLength(0)
    await expect(store.submit([expired.id], turn(), fail)).rejects.toThrow('expired')
    const failed = await registerSelection(dir, png(12, 12), 'png', async path => {
      expect((await stat(path)).mode & 0o777).toBe(0o600)
      throw new Error('Failed to register')
    })
    expect(failed).toMatchObject({ ok: false, error: 'Failed to register' })
    expect(await readdir(join(dir, 'superagent-clipboard'))).toEqual([])
  } finally { store.close(); db.close() }
}))

for (const timing of ['immediate', 'in flight']) test(`Stop on the same Desktop socket reaches media admission before send returns (${timing})`, () => withTempDir(async dir => {
  const profiles = new ProfileStore(join(dir, 'profiles.json'))
  profiles.save({ name: 'work', provider: 'openai', model: profile.model, baseUrl: profile.base_url, apiKey: 'fixture', setActive: true })
  const entered = Promise.withResolvers<void>(), exit = Promise.withResolvers<void>()
  const submit = spyOn(SuperagentAttachments.prototype, 'submit').mockImplementation(async (_ids, _turn, _enqueue, _id, signal) => {
    entered.resolve()
    await exit.promise
    signal?.throwIfAborted()
    throw new Error('admission was not stopped')
  })
  try {
    await withSocketDaemon(async ({ client }) => {
      await client.call('superagent.open')
      const message_id = crypto.randomUUID()
      const sending = client.call('superagent.send', { message_id, text: 'Review', attachment_ids: ['draft'] })
      if (timing === 'in flight') await entered.promise
      let otherReturned = false
      const other = client.call('superagent.open', { summary_only: true }).then(() => { otherReturned = true })
      const stop = client.call('superagent.cancel', { message_id })
      const timer = setTimeout(() => exit.resolve(), 1000)
      try {
        const result = await stop
        expect(otherReturned).toBe(false)
        exit.resolve()
        expect(await sending).toMatchObject({ accepted: false, error: 'Message cancelled.' })
        expect(result).toEqual({ ok: true, cancelled: true })
        await other
      } finally { clearTimeout(timer); exit.resolve() }
    }, { serverOptions: { profileStore: profiles, localSuperagentDbPath: join(dir, 'local.db') } })
  } finally { exit.resolve(); submit.mockRestore() }
}))

test('Stop during screenshot admission consumes the draft without enqueue or preview, even if admission ignores abort', () => withTempDir(async dir => {
  const db = new Database(':memory:'), store = new SuperagentAttachments(db, join(dir, 'cache'))
  const gate = Promise.withResolvers<void>(), controller = new AbortController()
  let enqueued = false
  const fake = {
    ...createLocalMediaTurn(options(dir)),
    async prepare() {
      return { input: image, frames: [{ image: {
        kind: 'xerxes-media/v1' as const, mime: 'image/jpeg' as const, imageUrl: JPEG_PREFIX + 'AA==',
        width: 1, height: 1, byteLength: 1, sha256: 'test', viewId: 'test',
      } }] }
    },
    async attach() { await gate.promise },
  }
  try {
    const { id } = await store.register('shot.png', 'local', fake, true)
    const submission = store.submit([id], fake, () => { enqueued = true }, 'shot', controller.signal)
    controller.abort(new Error('cancelled')); gate.resolve()
    await expect(submission).rejects.toThrow('cancelled')
    expect(enqueued).toBe(false)
    expect(store.discard(id)).toBe(false)
    expect(store.forMessage('shot')).toEqual([])
    expect(await store.preview(id)).toBeNull()
  } finally { gate.resolve(); store.close(); db.close() }
}))

test('an attachment queued behind more than 40 newer messages still reaches the model', async () => {
  const world = makeWorld(), owner = world.user('owner'), thread = world.threads.privateFor(owner)
  const pixels = JPEG_PREFIX + Buffer.alloc(1024, 1).toString('base64'), seen: string[][] = [], prompts: string[] = []
  let waiting = true, closed = false
  const media: NonNullable<Parameters<SupervisorRunner['enqueue']>[0]['media']> = {
    view: async () => ({}), authorizeImages: () => true, close() { closed = true },
    drain() {
      if (!waiting) return []
      waiting = false
      return [{ role: 'user', content: [{ type: 'image_url', image_url: { url: pixels } }] }]
    },
  }
  const { message } = world.threads.append({ threadId: thread.id, role: 'user', text: 'Read this screenshot', author: { id: owner.id, name: owner.displayName } })
  for (let i = 0; i < 60; i++) world.threads.append({ threadId: thread.id, role: 'system', text: `Autopilot did: step ${i}` })
  const runner = new SupervisorRunner({ threads: world.threads, registry: world.registry, persona: 'Test',
    scopeReader: id => world.reader('owner', id), model: { id: profile.model, reportsCost: false,
      async complete({ messages }) {
        seen.push(urls({ messages })); prompts.push(JSON.stringify(messages))
        return { text: 'Seen', toolCalls: [] }
      } } })
  try {
    const result = await runner.enqueue({ threadId: thread.id, requester: owner, causalMessageId: message.id, media })
    expect(result).toMatchObject({ stop: 'completed', reply: { text: 'Seen' } })
    expect(seen).toEqual([[pixels]])
    expect(prompts[0]).toContain('Read this screenshot')
    expect(closed).toBe(true)
  } finally { runner.shutdown(); await disposeAll() }
})

/** Mac screenshots carry a color profile. FFmpeg copies it into the JPEG unless the filter drops it. */
function withColorProfile(source: Buffer): Buffer {
  const type = Buffer.from('iCCP'), data = Buffer.concat([Buffer.from('Display\0\0', 'latin1'), deflateSync(Buffer.alloc(536, 7))])
  const length = Buffer.alloc(4), check = Buffer.alloc(4)
  length.writeUInt32BE(data.length)
  check.writeUInt32BE(Bun.hash.crc32(Buffer.concat([type, data])))
  const header = 8 + 12 + source.readUInt32BE(8) // signature, then the IHDR chunk
  return Buffer.concat([source.subarray(0, header), length, type, data, check, source.subarray(header)])
}

mediaTest('a screenshot with a color profile attaches like any other image', async () => {
  await withTempDir(async root => {
    const plain = join(root, 'plain.png'), path = join(root, 'screenshot.png')
    await generate(plain)
    await writeFile(path, withColorProfile(await readFile(plain)))
    const { frames } = await readLocalMedia({ ...image, path }, path)
    expect(validateMediaImage(frames[0]!.image)).toMatchObject({ width: 160, height: 96 })
  })
})
