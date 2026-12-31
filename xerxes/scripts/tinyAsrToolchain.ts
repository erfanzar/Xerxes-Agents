// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Compile and check the Built-In ASR dictation helper (TinyASR) and add the English and Persian models that ship
 * with it. It shares Phonon's Cargo lookup and its opt-out: a build without Cargo or the models is an error unless
 * `XERXES_ALLOW_FALLBACK_VOICE=1`, and such a build has no Built-In ASR option.
 */

import { chmod, cp, mkdir, readFile, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { BUILT_IN_ASR, BUILT_IN_ASR_FILES, SpeechModelStore, type SpeechModelOptions } from '../src/desktop/main/speechModel.js'

import { machOExecutableProblems } from './machO.js'
import { defaultRunner, FALLBACK_VOICE_OPT_OUT, findCargo, helperCompileEnv, missingCargoMessage, type PhononBuildOptions } from './phononToolchain.js'

export const TINYASR_HELPER = 'xerxes-tinyasr'
export const TINYASR_NOTICE = 'TinyASR-LICENSE.txt'
const VENDORED = 'native/tinyasr/vendor/tinyasr'

/** The vendored engine must be exactly the upstream files its checksum list names. */
export async function vendoredProblems(packageDir: string): Promise<string[]> {
  const root = join(packageDir, VENDORED), problems: string[] = []
  const list = await readFile(join(root, 'SHA256SUMS'), 'utf8').catch(() => '')
  const rows = list.trim().split('\n').filter(Boolean)
  if (!rows.length) return [`${VENDORED}/SHA256SUMS is missing or empty.`]
  for (const row of rows) {
    const [sum, file] = row.split(/\s+/u)
    const bytes = await readFile(join(root, file!)).catch(() => null)
    if (!bytes) problems.push(`${VENDORED}/${file} is missing.`)
    else if (new Bun.CryptoHasher('sha256').update(bytes).digest('hex') !== sum) problems.push(`${VENDORED}/${file} differs from upstream.`)
  }
  return problems
}

export interface TinyAsrBuildOptions extends PhononBuildOptions {
  /** Verified models are kept here between builds. */
  readonly modelCache: string
  readonly fetch?: SpeechModelOptions['fetch']
}

/** Copies the built-in models from the cache, downloading and verifying what is missing there. */
async function addBuiltInModels({ modelCache, outputDirectory, fetch, log = line => console.warn(line) }: TinyAsrBuildOptions): Promise<void> {
  const store = new SpeechModelStore({ directory: modelCache, files: BUILT_IN_ASR_FILES, ...(fetch ? { fetch } : {}) })
  let state = await store.state()
  if (state.phase !== 'ready') {
    log(`Built-In ASR: downloading ${Math.round(state.total / 1e6)} MB of English and Persian models to ${modelCache}`)
    store.start()
    while ((state = await store.state()).phase === 'downloading') await Bun.sleep(100)
  }
  if (state.phase !== 'ready') throw new Error(`The Built-In ASR models could not be downloaded. ${state.phase === 'error' ? state.message : ''}`.trim())
  const folder = join(outputDirectory, BUILT_IN_ASR)
  await mkdir(folder, { recursive: true })
  await Promise.all(store.paths.map(async (path, index) => {
    const target = join(folder, BUILT_IN_ASR_FILES[index]!.name)
    await cp(path, target)
    await chmod(target, 0o644) // Downloads are private to their owner; every user of the Mac needs these.
  }))
}

/** The helper, its models and the notice that must travel with them. Returns problems, empty when valid. */
export async function tinyAsrProblems(directory: string, options: { arch?: string; platform?: string } = {}): Promise<string[]> {
  const problems = await machOExecutableProblems(join(directory, TINYASR_HELPER), 'TinyASR helper', {
    arch: options.arch ?? process.arch, ...(options.platform === undefined ? {} : { platform: options.platform }), minBytes: 256 * 1024,
  })
  for (const { name, unpacked } of BUILT_IN_ASR_FILES) {
    const size = await stat(join(directory, BUILT_IN_ASR, name)).then(s => s.size, () => -1)
    if (size !== unpacked) problems.push(`The built-in speech model ${name} in ${directory} is ${size < 0 ? 'missing' : 'incomplete'}.`)
  }
  const notice = await readFile(join(directory, TINYASR_NOTICE), 'utf8').catch(() => '')
  for (const text of ['TelegramMessenger/TinyASR', 'Apache License', 'Silero Team', 'OpenAI', 'CC BY 3.0']) {
    if (!notice.includes(text)) problems.push(`The TinyASR notice in ${directory} is missing or does not include "${text}".`)
  }
  return problems
}

/** Returns false only for a deliberate build without Cargo. */
export async function buildTinyAsrHelper(options: TinyAsrBuildOptions): Promise<boolean> {
  const { packageDir, outputDirectory, targetDir, arch, platform } = options
  const env = options.env ?? process.env, run = options.run ?? defaultRunner, log = options.log ?? (line => console.warn(line))
  const helper = join(outputDirectory, TINYASR_HELPER), notice = join(outputDirectory, TINYASR_NOTICE)
  await mkdir(outputDirectory, { recursive: true })
  const clean = async (): Promise<void> => { for (const path of [helper, notice, join(outputDirectory, BUILT_IN_ASR)]) await rm(path, { recursive: true, force: true }) }
  await clean()
  const fail = (message: string): false => {
    if (env[FALLBACK_VOICE_OPT_OUT] !== '1') throw new Error(message)
    log(`${FALLBACK_VOICE_OPT_OUT}=1: building without Built-In ASR dictation.\n${message}`)
    return false
  }
  const vendored = await vendoredProblems(packageDir)
  if (vendored.length) return fail(`The TinyASR source is incomplete:\n${vendored.join('\n')}`)
  const lookup = await findCargo({ env, run, ...(options.home === undefined ? {} : { home: options.home }), ...(options.uid === undefined ? {} : { uid: options.uid }) })
  if (!lookup.ok) return fail(missingCargoMessage(lookup))
  const manifest = join(packageDir, 'native/tinyasr/Cargo.toml')
  const compiled = await run([lookup.cargo, 'build', '--locked', '--release', '--manifest-path', manifest, '--target-dir', targetDir], await helperCompileEnv(lookup.env, options), true)
  if (compiled.exitCode !== 0) return fail(`TinyASR helper compilation failed (cargo exited ${compiled.exitCode}). See the Cargo output above.`)
  try { await addBuiltInModels(options) } catch (error) { await clean(); return fail(error instanceof Error ? error.message : String(error)) }
  await cp(join(targetDir, 'release', TINYASR_HELPER), helper)
  await cp(join(packageDir, 'assets/notices', TINYASR_NOTICE), notice)
  const problems = await tinyAsrProblems(outputDirectory, { ...(arch === undefined ? {} : { arch }), ...(platform === undefined ? {} : { platform }) })
  if (problems.length) {
    await clean()
    return fail(problems.join('\n'))
  }
  return true
}
