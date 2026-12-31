// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { chmod, cp, mkdir, mkdtemp, readdir, readFile, rm, stat, truncate, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { gzipSync } from 'node:zlib'
import { renderToStaticMarkup } from 'react-dom/server'

import { FALLBACK_VOICE_OPT_OUT, type Runner } from '../scripts/phononToolchain.js'
import { buildTinyAsrHelper, TINYASR_HELPER, TINYASR_NOTICE, tinyAsrProblems, vendoredProblems } from '../scripts/tinyAsrToolchain.js'
import { LiveSpeech, openPipe, SpeechPhrases } from '../src/desktop/main/liveSpeech.js'
import type { SpeechPipe } from '../src/desktop/main/localSpeech.js'
import { BUILT_IN_ASR, BUILT_IN_ASR_FILES, SILERO_VAD, SpeechModelStore, TINYASR_PACKS, tinyAsrPack, TINYLID, type SpeechModelFile } from '../src/desktop/main/speechModel.js'
import { TinyAsr } from '../src/desktop/main/tinyAsr.js'
import { desktopDictation } from '../src/desktop/main/voice.js'
import { preferencesKey, readVoicePreferences } from '../src/desktop/renderer/voiceInput.js'
import { SpeechModelRow, VoiceSettings } from '../src/desktop/renderer/VoiceSettings.js'

const packageDir = join(import.meta.dir, '..'), signal = new AbortController().signal, pcm = new Uint8Array([1, 0, 2, 0])
const folders: string[] = []
afterEach(async () => { for (const f of folders.splice(0)) await rm(f, { recursive: true, force: true }) })
const temp = async (): Promise<string> => { const f = await mkdtemp(join(tmpdir(), 'xerxes-tinyasr-')); folders.push(f); return f }

const packed = (name: string, text: string, change: Partial<SpeechModelFile> = {}) => {
  const body = new Uint8Array(gzipSync(text)), url = `https://models.invalid/${name}.gz`
  return { body, file: { name, url, size: body.length, unpacked: text.length, sha256: createHash('sha256').update(body).digest('hex'), ...change } }
}
async function store(entries: ReturnType<typeof packed>[]) {
  const directory = await temp(), urls: string[] = []
  const models = new SpeechModelStore({
    directory, files: entries.map(e => e.file), freeBytes: async () => 1e12,
    fetch: async url => { urls.push(url); return new Response(entries.find(e => e.file.url === url)!.body) },
  })
  const settled = async () => { for (let i = 0; i < 200; i++) { const s = await models.state(); if (s.phase !== 'downloading') return s; await Bun.sleep(5) } throw new Error('download never settled') }
  return { directory, urls, models, settled }
}

test('every dictation language in Settings has a pinned pack', () => {
  const html = renderToStaticMarkup(<VoiceSettings />)
  const tags = [...html.matchAll(/<option value="([a-z]{2}-[A-Z]{2})"/gu)].map(m => m[1]!)
  expect(tags.length).toBeGreaterThan(15)
  for (const tag of tags) expect(TINYASR_PACKS[tinyAsrPack(tag).pack]).toBeDefined()
  expect(tinyAsrPack('fa-IR')).toEqual({ pack: 'fa', language: 'fa' })
  expect(tinyAsrPack('en-GB')).toEqual({ pack: 'en-ru-uk', language: 'en' })
  expect(tinyAsrPack('es-MX')).toEqual({ pack: 'en-es-it-pt', language: 'es' })
  expect(tinyAsrPack('zh-CN').language).toBe('zh-Hans')
  expect(tinyAsrPack('zh-Hant-HK').language).toBe('zh-Hant')
  for (const tag of ['cy-GB', 'constructor', '']) expect(() => tinyAsrPack(tag)).toThrow('Choose another')
  expect(BUILT_IN_ASR_FILES.map(file => file.name)).toEqual(['en-ru-uk.tzf', 'fa.tzf', 'silero_vad.onnx', 'tinylid.bin'])
  for (const file of [SILERO_VAD, TINYLID, ...Object.values(TINYASR_PACKS)]) {
    expect(file.url).toMatch(/^https:\/\/huggingface\.co\/TelegramMessenger\/TinyASR\/resolve\/[a-f0-9]{40}\/models\/[a-z_-]+\.(?:tzf|onnx|bin)\.gz$/u)
    expect(file.sha256).toMatch(/^[a-f0-9]{64}$/u)
    expect(file.unpacked).toBeGreaterThan(file.size)
  }
})

test('several files download, unpack and are removed together', async () => {
  const pack = packed('pack.tzf', 'language model'), vad = packed('vad.onnx', 'speech detector')
  const s = await store([pack, vad]), total = pack.file.size + vad.file.size
  expect(await s.models.state()).toEqual({ phase: 'missing', total })
  expect(s.urls).toEqual([])
  s.models.start()
  expect(await s.settled()).toEqual({ phase: 'ready', total })
  expect(await Promise.all(s.models.paths.map(p => readFile(p, 'utf8')))).toEqual(['language model', 'speech detector'])
  expect((await readdir(s.directory)).sort()).toEqual(['pack.tzf', 'vad.onnx'])
  // Only what is missing downloads again.
  await rm(s.models.paths[1]!)
  expect(await s.models.ready()).toBe(false)
  s.models.start(); await s.settled()
  expect(s.urls).toEqual([pack.file.url, vad.file.url, vad.file.url])
  await s.models.remove()
  expect(await readdir(s.directory)).toEqual([])
})

test('a corrupt or unexpectedly sized pack is never kept', async () => {
  for (const change of [{ sha256: '0'.repeat(64) }, { unpacked: 3 }]) {
    const s = await store([packed('pack.tzf', 'language model', change)])
    s.models.start()
    expect(await s.settled()).toMatchObject({ phase: 'error', message: expect.stringContaining('does not match') })
    expect(await readdir(s.directory)).toEqual([])
  }
})

function engine(directory: string, system = ['en-US']) {
  const launches: unknown[][] = [], writes: number[] = [], state = { cancelled: 0, hang: false, failure: '' }
  const launch = (...args: unknown[]): SpeechPipe => {
    launches.push(args)
    let stop!: (error: Error) => void
    const done = new Promise<string>((_, reject) => { stop = reject })
    return {
      done,
      write: async bytes => { writes.push((bytes as Uint8Array).length); return state.hang ? done : 'live' },
      finish: async () => { if (state.failure) throw new Error(state.failure); return 'final' },
      cancel: () => { state.cancelled++; stop(new Error('stopped')) },
    }
  }
  return { launches, writes, state, tiny: new TinyAsr({ helper: '/app/xerxes-tinyasr', builtIn: '/app/asr', directory, systemLanguages: () => system, launch, fetch: async () => { throw new Error('must not download') } }) }
}
/** A file of the right size stands in for a finished download. */
async function standIn(path: string, size: number): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  await writeFile(path, '', { mode: 0o600 }); await truncate(path, size)
}
const installed = (tiny: TinyAsr, language: string): Promise<void> =>
  standIn(tiny.model(language)!.paths[0]!, TINYASR_PACKS[tinyAsrPack(language).pack].unpacked!)
/** The languages the last recording listened for, with their files. */
const heard = (launches: unknown[][]): string[] => (launches.at(-1)![1] as string[]).slice(3)

test('English and Persian need no download, other languages share one per pack', async () => {
  const directory = await temp(), { tiny, launches } = engine(directory)
  for (const language of ['', 'en-US', 'en-GB', 'fa-IR', 'ru-RU']) {
    expect(tiny.model(language)).toBeNull()
    expect(await tiny.state(language)).toEqual({ phase: 'built-in', total: 0 })
    await tiny.check(language)
  }
  expect(tiny.model('de-DE')).toBe(tiny.model('fr-FR'))
  expect(await tiny.state('de-DE')).toEqual({ phase: 'missing', total: TINYASR_PACKS['fr-de'].size })
  expect(() => tiny.model('../../etc')).toThrow('Invalid dictation language')
  await expect(tiny.check('de-DE')).rejects.toThrow('Download the speech model for this language')
  await installed(tiny, 'de-DE')
  await tiny.check('fr-FR')
  tiny.open('fr-FR')
  expect(heard(launches)).toEqual(['fr=' + join(directory, 'tinyasr/fr-de/fr-de.tzf')])
  tiny.open('en-US')
  expect(launches.at(-1)).toEqual(['/app/xerxes-tinyasr', ['stream', '/app/asr/silero_vad.onnx', '/app/asr/tinylid.bin', 'en=/app/asr/en-ru-uk.tzf'], 'Built-In ASR', { MallocSpaceEfficient: '1' }])
})

test('automatic listens only for languages the owner has', async () => {
  const english = 'en=/app/asr/en-ru-uk.tzf', persian = 'fa=/app/asr/fa.tzf', directory = await temp()
  const plain = engine(directory)
  plain.tiny.open('')
  expect(heard(plain.launches)).toEqual([english, persian])
  // Unsupported and missing languages are left out; a second spelling of one language is not a second choice.
  const own = engine(directory, ['cy-GB', 'de-DE', 'fa-IR', 'ru-RU', 'en-GB', 'en-US'])
  own.tiny.open('')
  expect(heard(own.launches)).toEqual([persian, 'ru=/app/asr/en-ru-uk.tzf', english])
  await installed(own.tiny, 'de-DE')
  own.tiny.open('')
  const pack = join(directory, 'tinyasr/fr-de/fr-de.tzf')
  expect(heard(own.launches)).toEqual(['de=' + pack, persian, 'ru=/app/asr/en-ru-uk.tzf', english, 'fr=' + pack])
})

test('a recording in a missing language names it instead of writing nonsense', async () => {
  const { tiny, state } = engine(await temp())
  state.failure = 'language:de'
  await expect(tiny.transcribe('', pcm, signal)).rejects.toThrow('This sounds like German. Choose that language')
  state.failure = 'The recording is incomplete.'
  await expect(tiny.transcribe('', pcm, signal)).rejects.toThrow('The recording is incomplete.')
})

test('a corrected language replaces everything written so far', () => {
  const phrases = new SpeechPhrases()
  phrases.push('{"text":" Dean","final":true}\n{"text":" asli","final":false}\n')
  expect(phrases.preview()).toBe('Dean asli')
  phrases.push('{"text":"","final":false,"restart":true}\n{"text":" دین","final":true}\n')
  expect(phrases.preview()).toBe('دین')
  expect(phrases.final()).toBe('دین')
})

test('Built-In ASR is the default on a Mac, and an old Apple Speech default moves to it once', () => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'localStorage'), agent = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  let saved: object = {}
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => JSON.stringify(saved) } })
  const read = (value: object) => { saved = value; const { engine, language, wake, defaultsVersion } = readVoicePreferences(); return { engine, language, wake, defaultsVersion } }
  try {
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { platform: 'MacIntel', userAgent: 'Macintosh' } })
    const builtIn = { engine: 'tinyasr', language: '', wake: true, defaultsVersion: 3 } as const
    expect(read({})).toEqual(builtIn)
    expect(read({ engine: 'unknown' })).toEqual(builtIn)
    expect(read({ engine: 'apple', language: 'en-US', defaultsVersion: 2 })).toEqual(builtIn)
    // Other choices stay, including hands-free switches turned off in the previous version.
    expect(read({ engine: 'apple', wake: false, defaultsVersion: 2 })).toEqual({ ...builtIn, wake: false })
    expect(read({ engine: 'apple', language: 'de-DE', defaultsVersion: 2 })).toMatchObject({ engine: 'apple', language: 'de-DE' })
    expect(read({ engine: 'apple', language: 'en-US', defaultsVersion: 3 })).toMatchObject({ engine: 'apple', language: 'en-US' })
    for (const engine of ['parakeet', 'provider', 'off']) expect(read({ engine, defaultsVersion: 2 })).toMatchObject({ engine })
    Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { platform: 'Win32', userAgent: 'Windows' } })
    expect(read({})).toMatchObject({ engine: 'provider' })
  } finally {
    if (prior) Object.defineProperty(globalThis, 'localStorage', prior); else Reflect.deleteProperty(globalThis, 'localStorage')
    if (agent) Object.defineProperty(globalThis, 'navigator', agent); else Reflect.deleteProperty(globalThis, 'navigator')
  }
})

test('Built-In ASR never falls through to Apple Speech or the configured provider', async () => {
  const env = { XERXES_DICTATION_API_KEY: 'test-only', XERXES_DICTATION_BASE_URL: 'https://transcriber.invalid/v1' }
  const apple = async () => { throw new Error('Apple must not run') }
  const request = { engine: 'tinyasr', language: 'de-DE', mediaType: 'audio/pcm', bytes: new Uint8Array(70_000) }
  const run = (action: 'check' | 'transcribe', tiny: TinyAsr | null, s = signal, row: object = request) => desktopDictation(action, row, s, env, '/fixed', apple, null, tiny)
  await expect(run('check', null)).rejects.toThrow('does not include Built-In ASR')
  const e = engine(await temp())
  await expect(run('check', e.tiny)).rejects.toThrow('Download the speech model')
  await expect(run('transcribe', e.tiny)).rejects.toThrow('Download the speech model')
  await installed(e.tiny, 'de-DE')
  expect(await run('check', e.tiny)).toBe(true)
  expect(await run('transcribe', e.tiny)).toBe('final')
  expect(e.writes).toEqual([32_000, 32_000, 6_000])
  expect(e.launches.at(-1)![1]).toContain('transcribe')
  await expect(run('transcribe', e.tiny, signal, { ...request, bytes: new Uint8Array(3) })).rejects.toThrow('Invalid microphone')
  e.state.hang = true
  const stop = new AbortController(), stopped = run('transcribe', e.tiny, stop.signal)
  setTimeout(() => stop.abort(), 10)
  await expect(stopped).rejects.toThrow('stopped')
  expect(e.state.cancelled).toBeGreaterThan(0)

  const live = new LiveSpeech(() => { throw new Error('Apple must not run') })
  await expect(live.handle('stream-start', { id: 'a', engine: 'tinyasr', language: 'en-US' }, '/fixed')).rejects.toThrow('unavailable')
  const asked: string[] = [], open = (language: string) => { asked.push(language); return e.tiny.open(language) }
  e.state.hang = false
  await live.handle('stream-start', { id: 'a', engine: 'tinyasr', language: 'fa-IR' }, '/fixed', { tinyasr: open })
  expect(await live.handle('stream-audio', { id: 'a', bytes: pcm }, '/fixed')).toBe('live')
  expect(await live.handle('stream-finish', { id: 'a' }, '/fixed')).toBe('final')
  expect(asked).toEqual(['fa-IR'])
})

test('the helper gets audio on a pipe and none of the app environment', async () => {
  process.env.XERXES_TINYASR_TEST_SECRET = 'secret'
  try {
    const script = 'let n = 0; for await (const c of process.stdin) n += c.length; console.log(JSON.stringify({ text: " " + n + (process.env.XERXES_TINYASR_TEST_SECRET ?? " clean"), final: true }))'
    const pipe = openPipe(process.execPath, ['-e', script], 'TinyASR', {})
    await pipe.write(pcm)
    expect(await pipe.finish()).toBe('4 clean')
    const broken = openPipe(process.execPath, ['-e', 'process.stdin.resume(); process.stdin.on("end", () => process.exit(1))'], 'TinyASR', {})
    await broken.write(pcm)
    await expect(broken.finish()).rejects.toThrow('TinyASR stopped before finishing')
  } finally { delete process.env.XERXES_TINYASR_TEST_SECRET }
})

test('settings show Built-In ASR first, with nothing to download for the automatic choice', () => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  let language = ''
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: (k: string) => k === preferencesKey ? JSON.stringify({ engine: 'tinyasr', language, defaultsVersion: 3 }) : null } })
  try {
    const html = renderToStaticMarkup(<VoiceSettings />)
    expect(html).toContain('<select id="voice-engine"><option value="tinyasr" selected="">On this device · Built-In ASR</option>')
    expect(html).toContain('<option value="" selected="">Automatic</option>')
    expect(html).toContain('Hears whether you speak English, Persian')
    expect(html).not.toContain('TinyASR')
    language = 'fa-IR'
    const chosen = renderToStaticMarkup(<VoiceSettings />)
    expect(chosen).toContain('<option value="fa-IR" selected="">Persian</option>')
    expect(chosen).not.toContain('Hears whether you speak')
  } finally { if (prior) Object.defineProperty(globalThis, 'localStorage', prior); else Reflect.deleteProperty(globalThis, 'localStorage') }
  const included = renderToStaticMarkup(<SpeechModelRow state={{ phase: 'built-in', total: 0 }} onAction={() => {}} />)
  expect(included).toContain('Included with the app. Works offline.')
  expect(included).not.toContain('<button')
})

/** A Mach-O header for this CPU, padded past the size check. */
function fakeHelper(): Uint8Array {
  const bytes = new Uint8Array(300 * 1024), view = new DataView(bytes.buffer)
  view.setUint32(0, 0xfeedfacf, true); view.setUint32(4, process.arch === 'arm64' ? 0x0100000c : 0x01000007, true)
  return bytes
}

test('the build ships the unmodified engine, both languages and the notice, or stops', async () => {
  expect(await vendoredProblems(packageDir)).toEqual([])
  const pkg = await temp(), out = await temp(), target = await temp(), cargo = join(await temp(), 'cargo')
  await cp(join(packageDir, 'native/tinyasr'), join(pkg, 'native/tinyasr'), { recursive: true })
  await cp(join(packageDir, 'assets/notices', TINYASR_NOTICE), join(pkg, 'assets/notices', TINYASR_NOTICE), { recursive: true })
  await writeFile(cargo, ''); await chmod(cargo, 0o755)
  const modelCache = await temp(), offline = async () => { throw new Error('offline') }
  const run: Runner = async argv => {
    if (argv[1] === 'build') {
      expect(argv).toContain('--locked')
      await mkdir(join(target, 'release'), { recursive: true })
      await writeFile(join(target, 'release', TINYASR_HELPER), fakeHelper(), { mode: 0o755 })
    }
    return { exitCode: 0, stdout: 'cargo 1.90.0', stderr: '' }
  }
  const options = { packageDir: pkg, outputDirectory: out, targetDir: target, env: { CARGO: cargo, PATH: '' }, home: pkg, run, platform: 'darwin', log: () => {}, modelCache, fetch: offline }
  await expect(buildTinyAsrHelper(options)).rejects.toThrow('models could not be downloaded. offline')
  expect(await readdir(out)).toEqual([])
  for (const file of BUILT_IN_ASR_FILES) await standIn(join(modelCache, file.name), file.unpacked!)
  expect(await buildTinyAsrHelper(options)).toBe(true)
  expect((await stat(join(out, BUILT_IN_ASR, 'fa.tzf'))).mode & 0o777).toBe(0o644)
  expect((await readdir(join(out, BUILT_IN_ASR))).sort()).toEqual(['en-ru-uk.tzf', 'fa.tzf', 'silero_vad.onnx', 'tinylid.bin'])
  expect(await tinyAsrProblems(out, { platform: 'darwin' })).toEqual([])
  await truncate(join(out, BUILT_IN_ASR, 'fa.tzf'), 5)
  await rm(join(out, BUILT_IN_ASR, 'tinylid.bin'))
  expect((await tinyAsrProblems(out, { platform: 'darwin' })).join('\n')).toMatch(/fa\.tzf in .* is incomplete[^]*tinylid\.bin in .* is missing/u)
  await rm(join(out, TINYASR_NOTICE))
  expect((await tinyAsrProblems(out, { platform: 'darwin' })).join('\n')).toContain('notice')

  await writeFile(join(pkg, 'native/tinyasr/vendor/tinyasr/src/lib.rs'), 'changed')
  await expect(buildTinyAsrHelper(options)).rejects.toThrow('src/lib.rs differs from upstream')
  expect(await buildTinyAsrHelper({ ...options, env: { ...options.env, [FALLBACK_VOICE_OPT_OUT]: '1' } })).toBe(false)
  await expect(stat(join(out, TINYASR_HELPER))).rejects.toThrow()
})
