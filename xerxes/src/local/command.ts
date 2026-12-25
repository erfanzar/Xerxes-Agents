// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { huggingFaceUrl } from '../llms/modelCards.js'
import {
  catalogWithConfig, formatGiB, launchCtxSize, memoryBudget, OS_RESERVE_BYTES, parseCtxSize, parseEngine, parseLocalConfig, selectModel,
  type Catalog, type CatalogEntry, type LocalConfig, type LocalEngineName, type ModelSource,
} from './catalog.js'
import { DownloadError, ensureModelFile, useExistingModelFile, verifyModelFile, type DownloadProgress, type FetchPort } from './download.js'
import { checkLlamaCpp, checkMlxLm, parseLlamaCppVersion, parseMlxLmVersion, type VersionCheck } from './engineVersion.js'
import type { GgufAttention } from './ggufMetadata.js'
import type { HardwareProfile } from './hardware.js'
import { LMS_INSTALL_HELP, type LmStudioEngine, type LmStudioModel } from './lmstudio.js'
import { windowFor, type LoadedWindows } from './loadedWindow.js'
import { fitWindow, modelMemory } from './memoryFit.js'
import { BINARY_INSTALL_HELP, MLX_INSTALL_HELP, ServerError, type LocalServer, type ServerStatus } from './server.js'

export const LOCAL_PROFILE_NAME = 'bonsai-local'
export const NO_ENGINE_HELP =
  'No local engine was found. Install one, in the order Xerxes prefers them: llama.cpp (`brew install llama.cpp`, ' +
  'v0.7.0 or newer for Ternary local-model 2 27B, build b11556 or newer for 2.5), mlx-lm on Apple silicon (`uv tool install mlx-lm`, 0.32.2 or newer), ' +
  'or LM Studio (https://lmstudio.ai). Then run `xerxes local setup` again.'

export const LOCAL_USAGE = [
  'Usage: xerxes local <command> [options]', '',
  "Run a local-model on this machine with llama.cpp's llama-server, mlx-lm's mlx_lm.server or LM Studio. Nothing runs until you ask.", '',
  'Commands:',
  `  setup   Probe hardware, pick a model, download/verify (llama-server/mlx) or load (lmstudio --parallel 1), start engine, save "${LOCAL_PROFILE_NAME}" profile.`,
  '            --engine <name>      llama-server | mlx | lmstudio (default: first installed; mlx on Apple silicon)',
  '            --model <id>         bonsai-9b | ternary-bonsai-2-27b | ternary-bonsai-2.5-27b (default: largest that fits; 2.5 among the 27Bs)',
  '            --model-file <path>  llama-server: use an existing .gguf instead of downloading',
  '            --model-key <key>    lmstudio: load this LM Studio model key (see `lms ls`)',
  '            --ctx-size <n>       context window to load (default: sized from total memory)',
  '            --yes                continue past memory or engine-version warnings',
  '            --json               print one JSON object',
  '  start   Start the engine with an already-downloaded model (same options as setup).',
  '  stop    Stop what Xerxes started (llama-server, mlx_lm.server, or the LM Studio load/server).',
  '  status  Show whether the engine is running and healthy (exit 0 running, 1 not). --json',
  '  doctor  Report hardware, chosen model, engine binary/version, model and server health. --json', '',
  "Ternary local-model 2.5 27B (the default 27B) downloads from Prism's Hugging Face repo at a pinned commit (Q2_0 GGUF for llama.cpp >= b11556).",
  'Ternary local-model 2 27B also has a pinned Q2_0 GGUF (llama.cpp >= v0.7.0/b11555) and the 2-bit MLX pack (mlx-lm >= 0.32.2), which mlx and LM Studio set up.',
  'Other models need ~/.xerxes/daemon/config.json: { "runtime": { "local": { "models": { "bonsai-9b": { "url": "https://…", "sha256": "…" } } } } }',
  'Settings under runtime.local: engine, llama_server_path, mlx_server_path, lms_path, models_dir, port (default 11581), ctx_size (up to 262144 for both Ternary 27Bs).', '',
].join('\n')

export interface SaveLocalProfileInput {
  readonly name: string; readonly baseUrl: string; readonly model: string; readonly provider: string
  readonly dataTrust: 'local'; readonly promptProfile: 'lean'; readonly contextLimit: number
}
export interface LocalCommandPorts {
  readonly hardware: () => Promise<HardwareProfile>; readonly fetch: FetchPort
  readonly server: LocalServer; readonly mlx?: LocalServer; readonly lmstudio?: LmStudioEngine
  readonly catalog?: (config: LocalConfig) => Catalog; readonly loadedWindow?: (baseUrl: string) => Promise<LoadedWindows>
  readonly memoryFit?: {
    freeBytes(hw: HardwareProfile): Promise<number | undefined>; attention(modelPath: string): Promise<GgufAttention>
    weightsBytes(modelPath: string): number; mlxAttention?(modelDir: string): Promise<GgufAttention>
    runningServers?(): Promise<readonly string[]>
  }
  saveProfile(input: SaveLocalProfileInput): Promise<void>; stdout(text: string): void; stderr(text: string): void
  readonly config: Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly confirm?: (message: string) => Promise<boolean>; readonly signal?: AbortSignal
  /** Xerxes's own llama.cpp, for a machine without one or with one too old for the model. */
  readonly engineInstaller?: {
    available(hw: HardwareProfile): boolean
    install(hw: HardwareProfile, onProgress: (progress: DownloadProgress) => void, signal?: AbortSignal): Promise<string>
  }
  /** Free bytes on the volume that holds a folder; undefined when it cannot be read. */
  readonly diskFreeBytes?: (directory: string) => Promise<number | undefined>
}

interface ParsedArgs {
  readonly sub?: string; readonly engine?: LocalEngineName; readonly model?: string; readonly modelFile?: string
  readonly modelKey?: string; readonly ctxSize?: number; readonly yes: boolean; readonly json: boolean; readonly help: boolean; readonly error?: string
}
interface LmTarget { readonly modelKey: string; readonly entry?: CatalogEntry; readonly contextLength?: number }
type Chosen = { readonly ok: true; readonly entry: CatalogEntry; readonly warning?: string } | { readonly ok: false; readonly code: string; readonly message: string }
type ManagedKind = 'llama-server' | 'mlx'

class CommandFailure extends Error {
  constructor(readonly code: string, message: string, readonly exit = 1) { super(message) }
}

const ENGINE_LABELS: Readonly<Record<LocalEngineName, string>> = { 'llama-server': 'llama-server', mlx: 'mlx_lm.server', lmstudio: 'LM Studio' }
const mlxDir = (entry: CatalogEntry, cfg: LocalConfig): string => join(cfg.modelsDir, entry.mlx!.dirName)
const startLmArgs = (t: LmTarget, cfg: LocalConfig, onProgress: (text: string) => void) => ({
  modelKey: t.modelKey, identifier: t.modelKey, ...(t.contextLength === undefined ? {} : { contextLength: t.contextLength }),
  ...(cfg.portExplicit ? { port: cfg.port } : {}), onProgress,
})
const STRING_FLAGS: Readonly<Record<string, readonly ['model' | 'modelFile' | 'modelKey', string, boolean]>> = {
  '--model': ['model', '--model needs a model id', false],
  '--model-file': ['modelFile', '--model-file needs a path', false],
  '--model-key': ['modelKey', '--model-key needs an LM Studio model key', true],
}

function parseArgs(argv: readonly string[]): ParsedArgs {
  const opts: { sub?: string; engine?: LocalEngineName; model?: string; modelFile?: string; modelKey?: string; ctxSize?: number } = {}
  let yes = false, json = false, help = false
  const err = (error: string): ParsedArgs => ({ yes, json, help, error })
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] ?? '', eq = arg.startsWith('--') ? arg.indexOf('=') : -1
    const flag = eq > 0 ? arg.slice(0, eq) : arg, inline = eq > 0 ? arg.slice(eq + 1) : undefined
    const val = (): string | undefined => {
      if (inline !== undefined) return inline
      const next = argv[i + 1]
      if (next === undefined || next.startsWith('--')) return undefined
      i += 1; return next
    }
    if (flag === '--yes' || flag === '-y') { yes = true; continue }
    if (flag === '--json') { json = true; continue }
    if (flag === '--help' || flag === '-h') { help = true; continue }
    const spec = STRING_FLAGS[flag]
    if (spec !== undefined) { const raw = val(), v = spec[2] ? raw?.trim() : raw; if (!v) return err(spec[1]); opts[spec[0]] = v; continue }
    if (flag === '--engine') { try { opts.engine = parseEngine(val(), '--engine'); continue } catch { return err('--engine must be llama-server, mlx or lmstudio') } }
    if (flag === '--ctx-size') { try { opts.ctxSize = parseCtxSize(val(), '--ctx-size'); continue } catch (e) { return err(e instanceof Error ? e.message : '--ctx-size needs a number') } }
    if (arg.startsWith('-')) return err(`Unknown option: ${arg}`)
    if (opts.sub !== undefined) return err(`Unexpected argument: ${arg}`)
    opts.sub = arg
  }
  return { yes, json, help, ...opts }
}

const describeError = (e: unknown): { code: string; message: string } =>
  e instanceof DownloadError || e instanceof ServerError ? { code: e.code, message: e.message }
    : e instanceof ValidationError ? { code: 'INVALID_CONFIG', message: e.message } : { code: 'ERROR', message: errorMessage(e) }

const hardwareJson = (hw: HardwareProfile): Record<string, unknown> => ({
  platform: hw.platform, arch: hw.arch, total_mem_bytes: hw.totalMemBytes, apple_silicon: hw.appleSilicon,
  gpu: { vendor: hw.gpu.vendor, ...(hw.gpu.name === undefined ? {} : { name: hw.gpu.name }), ...(hw.gpu.vramBytes === undefined ? {} : { vram_bytes: hw.gpu.vramBytes }) },
})
const hardwareLine = (hw: HardwareProfile): string =>
  `${hw.platform}/${hw.arch}, ${formatGiB(hw.totalMemBytes)} RAM, ` +
  (hw.gpu.vendor === 'none' ? 'no GPU detected' : `${hw.gpu.vendor} GPU${hw.gpu.name ? ` ${hw.gpu.name}` : ''}${hw.gpu.vramBytes === undefined ? '' : ` (${formatGiB(hw.gpu.vramBytes)} VRAM)`}`)

const statusJson = (s: ServerStatus): Record<string, unknown> => ({
  running: s.running, healthy: s.healthy, stale: s.stale,
  ...(s.pid === undefined ? {} : { pid: s.pid }), ...(s.port === undefined ? {} : { port: s.port }),
  ...(s.model === undefined ? {} : { model: s.model }), ...(s.startedAt === undefined ? {} : { started_at: s.startedAt }),
  ...(s.logPath === undefined ? {} : { log_path: s.logPath }), ...(s.contextLength === undefined ? {} : { context_length: s.contextLength }),
})

function statusLine(s: ServerStatus, engine: LocalEngineName = 'llama-server'): string {
  if (s.running) {
    const where = engine === 'lmstudio' ? `LM Studio, port ${s.port}` : `pid ${s.pid}, port ${s.port}`
    return `running (${where}, ${s.healthy ? 'healthy' : 'not healthy yet'}) model ${s.model}${s.contextLength === undefined ? '' : `, ${s.contextLength}-token window`}`
  }
  return !s.stale ? 'not running' : engine === 'lmstudio' ? 'not running (the model Xerxes loaded in LM Studio is gone)' : 'not running (a stale server record was found)'
}

const lmStudioMissingModel = (key: string, library: readonly LmStudioModel[]): string =>
  `LM Studio has no model with key "${key}". Download it in LM Studio, or pass --model-key with a key from \`lms ls\`` +
  (library.length === 0 ? '.' : `: ${library.map(m => m.modelKey).join(', ')}.`)

function chooseEntry(modelId: string | undefined, catalog: readonly CatalogEntry[], hw: HardwareProfile, allowOversize: boolean): Chosen {
  if (modelId === undefined) {
    const sel = selectModel(hw, catalog)
    return sel.ok ? { ok: true, entry: sel.entry } : { ok: false, code: 'INSUFFICIENT_MEMORY', message: sel.reason }
  }
  const entry = catalog.find(c => c.id === modelId)
  if (entry === undefined) return { ok: false, code: 'UNKNOWN_MODEL', message: `Unknown model "${modelId}". Known models: ${catalog.map(c => c.id).join(', ')}.` }
  const { budgetBytes } = memoryBudget(hw)
  if (budgetBytes < entry.minMemoryBytes) {
    const msg = `${entry.id} needs ${formatGiB(entry.minMemoryBytes)} but this machine has ${formatGiB(budgetBytes)} usable.`
    return allowOversize ? { ok: true, entry, warning: `${msg} Continuing because of --yes.` } : { ok: false, code: 'INSUFFICIENT_MEMORY', message: `${msg} Pass --yes to try anyway, or pick a smaller model.` }
  }
  return { ok: true, entry }
}

const noSourceGuidance = (entry: CatalogEntry): string =>
  `No download source is known for ${entry.id}: its maker has published no GGUF build with a checksum. Add one to ~/.xerxes/daemon/config.json:\n` +
  `  { "runtime": { "local": { "models": { "${entry.id}": { "url": "https://…", "sha256": "<64 hex>" } } } } }\n` +
  `or pass an existing file with \`xerxes local setup --model-file /path/to/model.gguf\`.`

const thisComputer = (hw: HardwareProfile): string => hw.platform === 'darwin' ? 'This Mac' : 'This computer'
const gigabytes = (bytes: number): string => `${(bytes / 1e9).toFixed(1).replace(/\.0$/, '')} GB`
/** Room left on the disk after a download, so filling it with a model does not leave the machine without any. */
const DISK_MARGIN_BYTES = 2e9

/** Why no model can be set up here, in words for someone who has never heard of one. */
function memoryReason(hw: HardwareProfile, catalog: readonly CatalogEntry[]): string {
  const smallest = catalog.filter(entry => entry.source !== undefined).sort((a, b) => a.minMemoryBytes - b.minMemoryBytes)[0]
  if (smallest === undefined) return 'No local model can be downloaded for this computer yet.'
  const { basis } = memoryBudget(hw), need = Math.round((smallest.minMemoryBytes + (basis === 'unified-memory' ? OS_RESERVE_BYTES : 0)) / 1024 ** 3)
  const have = Math.round((basis === 'vram' ? hw.gpu.vramBytes ?? 0 : hw.totalMemBytes) / 1024 ** 3)
  return `The local model needs ${need} GB of memory. ${thisComputer(hw)} has ${have} GB.`
}

const diskReason = (hw: HardwareProfile, needed: number, free: number): string =>
  `The local model needs ${gigabytes(needed + DISK_MARGIN_BYTES)} of free disk space. ${thisComputer(hw)} has ${gigabytes(free)} free.`

function tryCommand<T>(fn: () => T): { value?: T; error?: string } {
  try { return { value: fn() } }
  catch (e) { if (e instanceof CommandFailure) return { error: e.message }; throw e }
}

export async function runLocalCommand(argv: string[], ports: LocalCommandPorts): Promise<number> {
  const args = parseArgs(argv), env = ports.env ?? process.env
  const progress = (text: string): void => ports.stderr(text + '\n')
  const emit = (payload: Record<string, unknown>, human: string, code = 0): number => {
    ports.stdout(args.json ? JSON.stringify({ ok: true, ...payload }) + '\n' : human.endsWith('\n') ? human : human + '\n')
    return code
  }
  const fail = (code: string, message: string, exit: number, extra: Record<string, unknown> = {}): number => {
    if (args.json) ports.stdout(JSON.stringify({ ok: false, error: { code, message }, ...extra }) + '\n')
    ports.stderr(message + '\n'); return exit
  }
  const saveLocal = (baseUrl: string, model: string, contextLimit: number) =>
    ports.saveProfile({ name: LOCAL_PROFILE_NAME, baseUrl, model, provider: 'custom', dataTrust: 'local', promptProfile: 'lean', contextLimit })
  const requirePort = <T>(v: T | undefined, name: string): T => {
    if (v === undefined) throw new CommandFailure('UNSUPPORTED', `The ${name} engine is not available in this host.`)
    return v
  }
  const probeHw = async (): Promise<HardwareProfile> => { progress('Probing hardware…'); const hw = await ports.hardware(); progress(hardwareLine(hw)); return hw }

  if (args.error !== undefined) return fail('USAGE', `${args.error}\n\n${LOCAL_USAGE}`, 2)
  if (args.help || args.sub === undefined || args.sub === 'help') { ports.stdout(LOCAL_USAGE); return 0 }

  try {
    const configured = parseLocalConfig(ports.config, env)
    const cfg: LocalConfig = args.ctxSize === undefined ? configured : { ...configured, ctxSize: args.ctxSize }
    const catalog = ports.catalog?.(cfg) ?? catalogWithConfig(cfg), chosen = args.engine ?? cfg.engine

    if (args.sub === 'setup' || args.sub === 'start' || args.sub === 'doctor') {
      const engine = chosen ?? await defaultEngine(args)
      if (engine !== 'lmstudio' && args.modelKey !== undefined) return fail('USAGE', `--model-key applies to --engine lmstudio; ${ENGINE_LABELS[engine]} takes --model.`, 2)
      if (engine !== 'llama-server' && args.modelFile !== undefined) {
        return fail('USAGE', `--model-file applies to llama-server; ${ENGINE_LABELS[engine]} ${engine === 'lmstudio' ? 'loads from its own library (use --model-key)' : 'downloads its model folder'}.`, 2)
      }
      if (chosen === undefined) progress(`Engine: ${ENGINE_LABELS[engine]} (set --engine or runtime.local.engine to choose another)`)
      const table: Record<LocalEngineName, Record<'setup' | 'start' | 'doctor', () => Promise<number>>> = {
        'llama-server': { setup: () => setupManaged('llama-server', ports.server, args, cfg, catalog, chosen === undefined), start: () => startManaged('llama-server', ports.server, args, cfg, catalog), doctor: () => doctorLlama(args, cfg, catalog) },
        mlx: { setup: () => setupManaged('mlx', requirePort(ports.mlx, 'mlx'), args, cfg, catalog, false), start: () => startManaged('mlx', requirePort(ports.mlx, 'mlx'), args, cfg, catalog), doctor: () => doctorMlx(args, cfg, catalog, requirePort(ports.mlx, 'mlx')) },
        lmstudio: { setup: () => setupLmStudio(args, cfg, catalog, requirePort(ports.lmstudio, 'LM Studio')), start: () => startLmStudio(args, cfg, catalog, requirePort(ports.lmstudio, 'LM Studio')), doctor: () => doctorLmStudio(args, cfg, catalog, requirePort(ports.lmstudio, 'LM Studio')) },
      }
      return await table[engine][args.sub]()
    }
    if (args.sub === 'stop') {
      const rec = await recordedEngine(chosen)
      return rec.engine === 'lmstudio' ? await stopLmStudio(requirePort(ports.lmstudio, 'LM Studio')) : await stopManaged(rec.engine === 'mlx' ? requirePort(ports.mlx, 'mlx') : ports.server)
    }
    if (args.sub === 'status') {
      const rec = await recordedEngine(chosen)
      return emit({ ...statusJson(rec.status), ...(rec.engine === 'llama-server' ? {} : { engine: rec.engine }) }, statusLine(rec.status, rec.engine), rec.status.running ? 0 : 1)
    }
    return fail('USAGE', `Unknown command "${args.sub}".\n\n${LOCAL_USAGE}`, 2)
  } catch (error) {
    if (error instanceof CommandFailure) return fail(error.code, error.message, error.exit)
    const d = describeError(error)
    return fail(d.code, d.message, d.code === 'INVALID_CONFIG' ? 2 : 1)
  }

  async function defaultEngine(parsed: ParsedArgs): Promise<LocalEngineName> {
    if (parsed.modelKey !== undefined) return 'lmstudio'
    if (parsed.modelFile !== undefined || (await ports.server.findBinary()) !== undefined) return 'llama-server'
    if (ports.mlx !== undefined && (await ports.hardware()).appleSilicon && (await ports.mlx.findBinary()) !== undefined) return 'mlx'
    if (ports.lmstudio !== undefined && (await ports.lmstudio.findBinary()) !== undefined) return 'lmstudio'
    return 'llama-server'
  }

  async function recordedEngine(explicit: LocalEngineName | undefined): Promise<{ engine: LocalEngineName; status: ServerStatus }> {
    if (explicit === 'lmstudio') return { engine: 'lmstudio', status: await requirePort(ports.lmstudio, 'LM Studio').status() }
    if (explicit === 'mlx') return { engine: 'mlx', status: await requirePort(ports.mlx, 'mlx').status() }
    const llama = await ports.server.status()
    if (explicit === 'llama-server' || llama.running || llama.stale) return { engine: 'llama-server', status: llama }
    if (ports.mlx !== undefined) { const s = await ports.mlx.status(); if (s.running || s.stale) return { engine: 'mlx', status: s } }
    if (ports.lmstudio !== undefined) { const s = await ports.lmstudio.status(); if (s.running || s.stale) return { engine: 'lmstudio', status: s } }
    return { engine: 'llama-server', status: llama }
  }

  function requireVersion(label: string, result: VersionCheck, need: string, upgrade: string, parsed: ParsedArgs): void {
    if (result.ok) { progress(`${label} ${result.found}: new enough (this model needs ${need}).`); return }
    const problem = result.reason === 'too-old' ? `${label} ${result.found} is older than this model needs (${need}).` : `Could not read ${label}'s version; this model needs ${need}.`
    if (parsed.yes) { progress(`${problem} Continuing because of --yes.`); return }
    throw new CommandFailure(result.reason === 'too-old' ? 'ENGINE_TOO_OLD' : 'ENGINE_VERSION_UNKNOWN', `${problem} ${upgrade} If this build does run the model (Prism's own builds report other numbers), pass --yes.`)
  }

  async function checkEngineVersion(engine: ManagedKind, entry: CatalogEntry, server: LocalServer, parsed: ParsedArgs): Promise<void> {
    if (engine === 'llama-server' && entry.minLlamaCpp !== undefined) {
      const min = entry.minLlamaCpp, text = await server.version()
      requireVersion('llama-server', text === undefined ? { ok: false, reason: 'unknown' } : checkLlamaCpp(parseLlamaCppVersion(text), min),
        `llama.cpp build b${min.build} (release v${min.version}) or newer; older builds load it and write gibberish`,
        'Update llama.cpp (`brew upgrade llama.cpp`, or a release from https://github.com/ggml-org/llama.cpp/releases).', parsed)
    } else if (engine === 'mlx' && entry.mlx?.minMlxLm !== undefined) {
      const text = await server.version()
      requireVersion('mlx-lm', checkMlxLm(text === undefined ? undefined : parseMlxLmVersion(text), entry.mlx.minMlxLm),
        `mlx-lm ${entry.mlx.minMlxLm} or newer`, 'Update it with `uv tool upgrade mlx-lm` (or `pip install -U mlx-lm`).', parsed)
    }
  }

  /** The user's own llama-server is used when it can run the model; a path set in the config is never replaced. */
  async function installEngineIfNeeded(entry: CatalogEntry, server: LocalServer, cfg: LocalConfig, hw: HardwareProfile): Promise<void> {
    const installer = ports.engineInstaller
    if (!installer?.available(hw) || cfg.llamaServerPath !== undefined) return
    if ((await server.findBinary()) !== undefined) {
      if (entry.minLlamaCpp === undefined) return
      const text = await server.version()
      if (text !== undefined && checkLlamaCpp(parseLlamaCppVersion(text), entry.minLlamaCpp).ok) return
    }
    let last = -1
    progress('Downloading the local engine (llama.cpp)…')
    await installer.install(hw, ({ receivedBytes, totalBytes }) => {
      const percent = totalBytes ? Math.floor((receivedBytes / totalBytes) * 10) * 10 : -1
      if (percent > last) { last = percent; progress(`Downloading the local engine: ${percent}% (${gigabytes(receivedBytes)} / ${gigabytes(totalBytes!)})`) }
    }, ports.signal)
    progress('Local engine installed (sha256 ok).')
  }

  async function engineWindow(engine: ManagedKind, entry: CatalogEntry, cfg: LocalConfig, hw: HardwareProfile, modelPath: string): Promise<number> {
    const fixed = launchCtxSize(entry, cfg), fit = ports.memoryFit
    const readShape = engine === 'llama-server' ? (fit ? () => fit.attention(modelPath) : undefined) : (fit?.mlxAttention ? () => fit.mlxAttention!(modelPath) : undefined)
    if (cfg.ctxSize !== undefined || fit === undefined || readShape === undefined) return fixed
    let shape: GgufAttention
    try { shape = await readShape() } catch (e) { progress(`Using the ${fixed}-token window: ${errorMessage(e)}`); return fixed }
    const free = await fit.freeBytes(hw), memory = modelMemory(hw)
    const weightsBytes = engine === 'llama-server' ? fit.weightsBytes(modelPath) : entry.mlx!.files.reduce((s, f) => s + f.bytes, 0)
    const res = fitWindow({
      budgetBytes: memory.budgetBytes, ...(free === undefined ? {} : { freeBytes: free }),
      weightsBytes, kvBytesPerToken: shape.kvBytesPerToken, maxWindow: entry.nativeContext ?? shape.contextLength ?? fixed,
      mappedWeights: engine === 'llama-server' && memory.pool === 'memory',
    })
    const sized = `sized for ${formatGiB(memory.poolBytes)} of ${memory.pool} (${Math.round(shape.kvBytesPerToken / 1024)} KiB of cache per token)`
    if (free === undefined) progress(`Window: ${res.ctxSize} tokens, ${sized}; free memory could not be measured. Set runtime.local.ctx_size to choose another.`)
    else if (res.fits && res.ctxSize === res.target) progress(`Window: ${res.ctxSize} tokens, ${sized}. Set runtime.local.ctx_size to choose another.`)
    else {
      const others = (await fit.runningServers?.().catch(() => []) ?? []).join(', ')
      const using = others === '' ? '' : ` Other model servers are running: ${others}.`
      progress(res.fits
        ? `Window: ${res.ctxSize} tokens, not ${res.target}, because only ${formatGiB(free)} is free.${using} Free memory and restart the local model for the full window.`
        : `Only ${formatGiB(free)} is free, so the window is the ${res.ctxSize}-token minimum and ${memory.pool === 'GPU memory' ? 'the model may not load' : 'other apps may slow down while it runs'}.${using} Close other apps, or set runtime.local.ctx_size.`)
    }
    return res.ctxSize
  }

  async function confirmDownload(prompt: string, parsed: ParsedArgs): Promise<void> {
    if (ports.confirm !== undefined && !parsed.yes && !(await ports.confirm(prompt))) throw new CommandFailure('CANCELLED', 'Setup cancelled; nothing was downloaded.')
  }

  function downloadFile(destDir: string, fileName: string, source: ModelSource, label: string, minBytes = 0) {
    let lastStep = -1
    return ensureModelFile({
      destDir, fileName, source, fetch: ports.fetch, ...(ports.signal === undefined ? {} : { signal: ports.signal }),
      onProgress: ({ receivedBytes, totalBytes }) => {
        if (totalBytes === undefined || totalBytes < minBytes) return
        // The app draws a bar and works out the time left, so it is told every percent; a terminal gets a line every 5.
        const size = args.json ? 1 : 5, step = Math.floor((receivedBytes / totalBytes) * (100 / size))
        if (step !== lastStep) { lastStep = step; progress(`Downloading ${label}: ${step * size}% (${formatGiB(receivedBytes)} / ${formatGiB(totalBytes)})`) }
      },
    })
  }

  async function verifyMlxBuild(entry: CatalogEntry, cfg: LocalConfig) {
    const build = entry.mlx!, dir = mlxDir(entry, cfg)
    const items = await Promise.all(build.files.map(async file => {
      const source: ModelSource = { url: huggingFaceUrl(build, file.path), sha256: file.sha256, bytes: file.bytes }
      return { file, path: join(dir, file.path), source, check: await verifyModelFile(join(dir, file.path), source) }
    }))
    return { build, dir, items }
  }

  function selectBuildEntry(parsed: ParsedArgs, catalog: readonly CatalogEntry[], hw: HardwareProfile, kind: 'mlx' | 'lmstudio'): CatalogEntry {
    if (parsed.model !== undefined) {
      const named = catalog.find(c => c.id === parsed.model)
      if (named !== undefined && named[kind] === undefined) {
        throw new CommandFailure(kind === 'mlx' ? 'NO_MLX_BUILD' : 'NO_LMSTUDIO_BUILD',
          kind === 'mlx' ? `${named.id} has no MLX build in the catalog. Use --engine llama-server or lmstudio.` : `${named.id} has no LM Studio model key in the catalog. Pass --model-key with its key from \`lms ls\`.`)
      }
    }
    const chosen = chooseEntry(parsed.model, catalog.flatMap(e => e[kind] === undefined ? [] : [{ ...e, minMemoryBytes: e[kind]!.minMemoryBytes }]), hw, parsed.yes)
    if (!chosen.ok) throw new CommandFailure(chosen.code, kind === 'lmstudio' ? `${chosen.message} A smaller LM Studio model can be loaded with --model-key <key from \`lms ls\`>.` : chosen.message)
    if (chosen.warning !== undefined) progress(chosen.warning)
    return chosen.entry
  }

  function mlxEntry(parsed: ParsedArgs, catalog: readonly CatalogEntry[], hw: HardwareProfile): CatalogEntry {
    if (!hw.appleSilicon && !parsed.yes) throw new CommandFailure('UNSUPPORTED', 'mlx_lm.server runs on Apple silicon only. Use --engine llama-server on this machine.')
    return selectBuildEntry(parsed, catalog, hw, 'mlx')
  }

  async function probedWindow(baseUrl: string, model: string): Promise<number | undefined> {
    if (ports.loadedWindow === undefined) return undefined
    const res = await ports.loadedWindow(baseUrl), win = windowFor(res, model)
    if (win === undefined) progress(`Could not read the loaded window from the server (${res.ok ? `${model} is not loaded` : res.reason}); recording the launch setting.`)
    return win
  }

  async function setupManaged(engine: ManagedKind, server: LocalServer, parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], auto: boolean): Promise<number> {
    const hw = await probeHw()
    let entry: CatalogEntry
    if (engine === 'llama-server') {
      const chosen = chooseEntry(parsed.model, catalog, hw, parsed.yes)
      if (!chosen.ok) return fail(chosen.code, chosen.message, 1, { hardware: hardwareJson(hw) })
      if (chosen.warning !== undefined) progress(chosen.warning)
      entry = chosen.entry
    } else entry = mlxEntry(parsed, catalog, hw)
    progress(`Model: ${entry.id}${engine === 'mlx' ? ' (MLX)' : ''}`)
    if (engine === 'llama-server') await installEngineIfNeeded(entry, server, cfg, hw)
    if ((await server.findBinary()) === undefined) throw new CommandFailure('BINARY_NOT_FOUND', engine === 'mlx' ? MLX_INSTALL_HELP : auto ? NO_ENGINE_HELP : BINARY_INSTALL_HELP)
    await checkEngineVersion(engine, entry, server, parsed)

    let modelPath: string, downloaded = false
    if (engine === 'llama-server') {
      if (parsed.modelFile !== undefined) modelPath = (await useExistingModelFile(parsed.modelFile)).path
      else {
        const source = entry.source
        if (source === undefined) return fail('NO_SOURCE', noSourceGuidance(entry), 1, { model: entry.id })
        if (!(await verifyModelFile(join(cfg.modelsDir, entry.fileName), source)).verified) {
          const free = source.bytes === undefined ? undefined : await ports.diskFreeBytes?.(cfg.modelsDir)
          if (free !== undefined && free < source.bytes! + DISK_MARGIN_BYTES) return fail('INSUFFICIENT_DISK', diskReason(hw, source.bytes!, free), 1, { model: entry.id })
          await confirmDownload(`Download ${entry.id} (${source.bytes === undefined ? 'a large file' : formatGiB(source.bytes)}) from ${new URL(source.url).host}?`, parsed)
        }
        const file = await downloadFile(cfg.modelsDir, entry.fileName, source, entry.id)
        modelPath = file.path; downloaded = !file.reused
        progress(file.reused ? 'Model already downloaded and verified.' : 'Download verified (sha256 ok).')
      }
    } else {
      const { build, dir, items } = await verifyMlxBuild(entry, cfg), missing = items.filter(i => !i.check.verified)
      if (missing.length === 0) progress('Model already downloaded and verified.')
      else {
        await confirmDownload(`Download ${entry.id}'s MLX build (${formatGiB(missing.reduce((s, i) => s + i.file.bytes, 0))}) from huggingface.co (${build.repo})?`, parsed)
        for (const item of missing) await downloadFile(dir, item.file.path, item.source, item.file.path, 100 * 1024 * 1024)
        progress(`Download verified (sha256 ok for ${missing.length} file${missing.length === 1 ? '' : 's'}).`); downloaded = true
      }
      modelPath = dir
    }

    const current = await server.status()
    let started = false, port = cfg.port, ctxSize = launchCtxSize(entry, cfg)
    if (current.running) {
      if (current.model !== modelPath) return fail('ALREADY_RUNNING', `${engine === 'mlx' ? 'mlx_lm.server' : 'A local server'} is already running with another model (${current.model}). Run \`xerxes local stop\` first.`, 1)
      port = current.port ?? cfg.port; progress(`${engine === 'mlx' ? 'mlx_lm.server' : 'Server'} already running on port ${port}.`)
    } else {
      ctxSize = await engineWindow(engine, entry, cfg, hw, modelPath)
      progress(`Starting ${ENGINE_LABELS[engine]} (loading the model can take a while)…`)
      port = (await startOnFreePort(server, cfg, { modelPath, ctxSize })).port ?? cfg.port; started = true
    }

    const baseUrl = `http://127.0.0.1:${port}/v1`, contextLimit = engine === 'llama-server' ? (await probedWindow(baseUrl, entry.id)) ?? ctxSize : ctxSize
    const profileModel = engine === 'llama-server' ? entry.id : modelPath
    await saveLocal(baseUrl, profileModel, contextLimit)
    return emit(
      { engine, model: profileModel, ...(engine === 'llama-server' ? { model_path: modelPath } : { model_id: entry.id }), port, base_url: baseUrl, profile: LOCAL_PROFILE_NAME, context_length: contextLimit, downloaded, started },
      `Local engine ready: ${entry.id} ${engine === 'llama-server' ? `at ${baseUrl}` : `in mlx_lm.server at ${baseUrl}`} (${contextLimit}-token window)\nSaved provider profile "${LOCAL_PROFILE_NAME}" (data trust: local, prompt profile: lean).`,
    )
  }

  /** Another program on the usual port is no reason to fail: the next free one works as well, unless the port was set by hand. */
  async function startOnFreePort(server: LocalServer, cfg: LocalConfig, opts: { readonly modelPath: string; readonly ctxSize: number }): Promise<ServerStatus> {
    for (let port = cfg.port; ; port++) {
      try { return await server.start({ ...opts, port }) }
      catch (error) {
        if (!(error instanceof ServerError) || error.code !== 'PORT_IN_USE' || cfg.portExplicit || port >= cfg.port + 20) throw error
        progress(`Port ${port} is used by another program. Trying ${port + 1}.`)
      }
    }
  }

  async function startManaged(engine: ManagedKind, server: LocalServer, parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[]): Promise<number> {
    const current = await server.status(), ef = engine === 'llama-server' ? {} : { engine }
    if (current.running) return emit({ already_running: true, ...ef, ...statusJson(current) }, `Already running: ${statusLine(current, engine)}`)
    const hw = await ports.hardware()
    let entry: CatalogEntry, modelPath: string
    if (engine === 'llama-server') {
      const chosen = chooseEntry(parsed.model, catalog, hw, parsed.yes)
      if (!chosen.ok) throw new CommandFailure(chosen.code, chosen.message)
      if (chosen.warning !== undefined) progress(chosen.warning)
      entry = chosen.entry
      if (parsed.modelFile !== undefined) modelPath = (await useExistingModelFile(parsed.modelFile)).path
      else {
        modelPath = join(cfg.modelsDir, entry.fileName)
        if (entry.source !== undefined) {
          const c = await verifyModelFile(modelPath, entry.source)
          if (!c.present) throw new CommandFailure('MODEL_MISSING', `${entry.id} is not downloaded (${modelPath}). Run \`xerxes local setup\` first.`)
          if (!c.verified) throw new CommandFailure('MODEL_NOT_VERIFIED', `${modelPath} does not match the configured sha256. Delete it and run \`xerxes local setup\` again.`)
        } else {
          if ((await useExistingModelFile(modelPath).catch(() => undefined)) === undefined) throw new CommandFailure('MODEL_MISSING', `No model file at ${modelPath}. ${noSourceGuidance(entry)}`)
          progress(`Using ${modelPath} without a configured sha256, so it is not verified.`)
        }
      }
    } else {
      entry = mlxEntry(parsed, catalog, hw)
      const { dir, items } = await verifyMlxBuild(entry, cfg)
      for (const i of items) {
        if (!i.check.present) throw new CommandFailure('MODEL_MISSING', `${entry.id}'s MLX build is not downloaded (${i.path} is missing). Run \`xerxes local setup --engine mlx\` first.`)
        if (!i.check.verified) throw new CommandFailure('MODEL_NOT_VERIFIED', `${i.path} does not match its pinned sha256. Delete it and run \`xerxes local setup --engine mlx\` again.`)
      }
      modelPath = dir
    }
    await checkEngineVersion(engine, entry, server, parsed)
    progress(`Starting ${ENGINE_LABELS[engine]}…`)
    const ctxSize = await engineWindow(engine, entry, cfg, hw, modelPath), result = await startOnFreePort(server, cfg, { modelPath, ctxSize })
    // The port can differ from the one setup found free, so the saved profile follows it.
    if (engine === 'llama-server' && !cfg.portExplicit && result.port !== undefined) {
      const baseUrl = `http://127.0.0.1:${result.port}/v1`
      await saveLocal(baseUrl, entry.id, (await probedWindow(baseUrl, entry.id)) ?? ctxSize)
    }
    return emit({ already_running: false, ...ef, model_id: entry.id, ...statusJson(result) }, `Started: ${statusLine(result, engine)}`)
  }

  async function stopManaged(server: LocalServer): Promise<number> {
    const label = ENGINE_LABELS[server.engine], ef = server.engine === 'llama-server' ? {} : { engine: server.engine }, r = await server.stop()
    if (r.stopped) return emit({ stopped: true, ...ef, pid: r.pid, forced: r.forced }, `Stopped local ${label} (pid ${r.pid}).`)
    const text = r.reason === 'not-running' ? 'No local server is running.' : r.reason === 'stale' ? 'The recorded local server was already gone; cleaned up its record.' : `Pid ${r.pid} is no longer the Xerxes ${label}, so it was NOT signalled; its record was removed.`
    return emit({ stopped: false, ...ef, reason: r.reason, ...(r.pid === undefined ? {} : { pid: r.pid }) }, text)
  }

  function lmStudioTarget(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], hw: HardwareProfile): LmTarget {
    if (parsed.modelKey !== undefined) {
      const entry = parsed.model === undefined ? catalog.find(c => c.lmstudio?.modelKey === parsed.modelKey) : catalog.find(c => c.id === parsed.model)
      if (parsed.model !== undefined && entry === undefined) throw new CommandFailure('UNKNOWN_MODEL', `Unknown model "${parsed.model}". Known models: ${catalog.map(c => c.id).join(', ')}.`)
      const contextLength = entry === undefined ? cfg.ctxSize : launchCtxSize(entry, cfg)
      return { modelKey: parsed.modelKey, ...(entry === undefined ? {} : { entry }), ...(contextLength === undefined ? {} : { contextLength }) }
    }
    const entry = selectBuildEntry(parsed, catalog, hw, 'lmstudio'), modelKey = entry.lmstudio?.modelKey
    if (modelKey === undefined) throw new CommandFailure('NO_LMSTUDIO_BUILD', `${entry.id} has no LM Studio model key.`)
    return { modelKey, entry, contextLength: launchCtxSize(entry, cfg) }
  }

  async function prepareLmStudio(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], lm: LmStudioEngine): Promise<LmTarget> {
    const target = lmStudioTarget(parsed, cfg, catalog, await probeHw())
    if ((await lm.findBinary()) === undefined) throw new CommandFailure('BINARY_NOT_FOUND', LMS_INSTALL_HELP)
    const library = await lm.listModels(), found = library.find(m => m.modelKey === target.modelKey)
    if (found === undefined) throw new CommandFailure('MODEL_MISSING', lmStudioMissingModel(target.modelKey, library))
    if (target.contextLength !== undefined && found.maxContextLength !== undefined && target.contextLength > found.maxContextLength) {
      throw new CommandFailure('INVALID_CONFIG', `The ${target.contextLength}-token window exceeds ${target.modelKey}'s ${found.maxContextLength}-token maximum.`, 2)
    }
    progress(`Model: ${target.modelKey}${target.entry === undefined ? '' : ` (${target.entry.label})`}`)
    return target
  }

  async function setupLmStudio(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], lm: LmStudioEngine): Promise<number> {
    const target = await prepareLmStudio(parsed, cfg, catalog, lm), current = await lm.status()
    let result: ServerStatus, started = false
    if (current.running) {
      if (current.model !== target.modelKey || (target.contextLength !== undefined && current.contextLength !== target.contextLength)) {
        return fail('ALREADY_RUNNING', `Xerxes already has ${current.model} loaded in LM Studio${current.contextLength === undefined ? '' : ` with a ${current.contextLength}-token window`}. Run \`xerxes local stop --engine lmstudio\` first.`, 1)
      }
      progress(`${target.modelKey} is already loaded in LM Studio on port ${current.port}.`); result = current
    } else { result = await lm.start(startLmArgs(target, cfg, progress)); started = true }
    if (result.port === undefined || result.contextLength === undefined) throw new CommandFailure('LOAD_FAILED', 'LM Studio did not report the port and window of the loaded model.')
    const baseUrl = `http://127.0.0.1:${result.port}/v1`
    await saveLocal(baseUrl, target.modelKey, result.contextLength)
    return emit(
      { engine: 'lmstudio', model: target.modelKey, ...(target.entry === undefined ? {} : { model_id: target.entry.id }), port: result.port, base_url: baseUrl, profile: LOCAL_PROFILE_NAME, context_length: result.contextLength, started },
      `Local engine ready: ${target.modelKey} in LM Studio at ${baseUrl} (${result.contextLength}-token window, one slot)\nSaved provider profile "${LOCAL_PROFILE_NAME}" (data trust: local, prompt profile: lean).`,
    )
  }

  async function startLmStudio(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], lm: LmStudioEngine): Promise<number> {
    const current = await lm.status()
    if (current.running) return emit({ already_running: true, engine: 'lmstudio', ...statusJson(current) }, `Already running: ${statusLine(current, 'lmstudio')}`)
    const target = await prepareLmStudio(parsed, cfg, catalog, lm), result = await lm.start(startLmArgs(target, cfg, progress))
    return emit({ already_running: false, engine: 'lmstudio', ...(target.entry === undefined ? {} : { model_id: target.entry.id }), ...statusJson(result) }, `Started: ${statusLine(result, 'lmstudio')}`)
  }

  async function stopLmStudio(lm: LmStudioEngine): Promise<number> {
    const r = await lm.stop()
    if (r.stopped) {
      return emit({ stopped: true, engine: 'lmstudio', model: r.model, unloaded: r.unloaded, server_stopped: r.serverStopped },
        r.unloaded ? `Unloaded ${r.model} from LM Studio${r.serverStopped ? " and stopped LM Studio's server" : ''}.` : `${r.model} was already loaded before Xerxes used it, so it stays loaded; Xerxes' record was removed.`)
    }
    return emit({ stopped: false, engine: 'lmstudio', reason: r.reason }, r.reason === 'not-running' ? 'Xerxes has no model loaded in LM Studio.' : 'The model Xerxes loaded in LM Studio was already gone; cleaned up its record.')
  }

  function emitDoctor(engine: LocalEngineName, hw: HardwareProfile, ready: boolean, server: ServerStatus, extra: Record<string, unknown>, lines: readonly string[]): number {
    return emit({ engine, ready, hardware: hardwareJson(hw), ...extra, server: statusJson(server) }, lines.join('\n'), ready ? 0 : 1)
  }

  async function doctorLmStudio(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], lm: LmStudioEngine): Promise<number> {
    const hw = await ports.hardware(), picked = tryCommand(() => lmStudioTarget(parsed, cfg, catalog, hw)), target = picked.value
    const binary = await lm.findBinary(), library = binary ? await lm.listModels() : undefined, info = binary ? await lm.serverInfo() : undefined, server = await lm.status()
    const found = target === undefined ? undefined : library?.find(m => m.modelKey === target.modelKey), ready = target !== undefined && binary !== undefined && found !== undefined
    return emitDoctor('lmstudio', hw, ready, server, {
      selection: target === undefined ? { ok: false, reason: picked.error ?? 'no model' } : { ok: true, model_key: target.modelKey, ...(target.entry === undefined ? {} : { model: target.entry.id }), ...(target.contextLength === undefined ? {} : { context_length: target.contextLength }) },
      lms: { found: binary !== undefined, ...(binary === undefined ? {} : { path: binary }) },
      lmstudio_server: info === undefined ? null : { running: info.running, ...(info.port === undefined ? {} : { port: info.port }) },
      model: target === undefined ? { key: null, present: false } : { key: target.modelKey, present: found !== undefined, ...(found?.maxContextLength === undefined ? {} : { max_context_length: found.maxContextLength }) },
    }, [
      `Hardware:     ${hardwareLine(hw)}`,
      `Model choice: ${target === undefined ? `none (${picked.error ?? 'no model'})` : `${target.modelKey}${target.contextLength === undefined ? '' : `, ${target.contextLength}-token window`}`}`,
      `lms:          ${binary ?? `NOT FOUND (${LMS_INSTALL_HELP})`}`,
      `LM Studio:    ${info === undefined ? 'n/a' : info.running ? `server running on port ${info.port ?? '?'}` : 'server not running'}`,
      `Model:        ${target === undefined ? 'n/a' : found !== undefined ? `in LM Studio's library (${target.modelKey})` : `missing from LM Studio's library (${target.modelKey})`}`,
      `Xerxes load:  ${statusLine(server, 'lmstudio')}`, ready ? 'Ready: run `xerxes local setup --engine lmstudio`.' : 'Not ready yet.',
    ])
  }

  async function doctorMlx(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[], server: LocalServer): Promise<number> {
    const hw = await ports.hardware(), picked = tryCommand(() => mlxEntry(parsed, catalog, hw)), entry = picked.value
    const binary = await server.findBinary(), vText = binary === undefined ? undefined : await server.version()
    const version = vText === undefined ? undefined : parseMlxLmVersion(vText), vc = entry?.mlx === undefined ? undefined : checkMlxLm(version, entry.mlx.minMlxLm)
    const built = entry?.mlx === undefined ? undefined : await verifyMlxBuild(entry, cfg)
    const verified = built ? built.items.filter(i => i.check.verified).length : 0, total = built ? built.items.length : 0, status = await server.status()
    const ready = entry !== undefined && binary !== undefined && vc?.ok === true && verified === total
    return emitDoctor('mlx', hw, ready, status, {
      selection: entry === undefined ? { ok: false, reason: picked.error ?? 'no model' } : { ok: true, model: entry.id },
      mlx_server: { found: binary !== undefined, ...(binary === undefined ? {} : { path: binary }), ...(version === undefined ? {} : { mlx_lm_version: version }), ...(vc === undefined || binary === undefined ? {} : { new_enough: vc.ok }) },
      model: entry === undefined ? { id: null, present: false } : { id: entry.id, label: entry.label, path: mlxDir(entry, cfg), files_verified: verified, files_total: total, ...(entry.mlx === undefined ? {} : { bytes: entry.mlx.files.reduce((s, f) => s + f.bytes, 0) }) },
    }, [
      `Hardware:      ${hardwareLine(hw)}`,
      `Model choice:  ${entry === undefined ? `none (${picked.error ?? 'no model'})` : `${entry.id} (MLX)`}`,
      `mlx_lm.server: ${binary === undefined ? `NOT FOUND (${MLX_INSTALL_HELP})` : `${binary}${version === undefined ? ' (version unreadable)' : ` (mlx-lm ${version}${vc?.ok === false ? `, needs ${entry?.mlx?.minMlxLm} or newer` : ''})`}`}`,
      `Model files:   ${entry === undefined ? 'n/a' : `${verified} of ${total} verified (${mlxDir(entry, cfg)})`}`,
      `Server:        ${statusLine(status, 'mlx')}`, ready ? 'Ready: run `xerxes local start --engine mlx`.' : 'Not ready yet: run `xerxes local setup --engine mlx`.',
    ])
  }

  async function doctorLlama(parsed: ParsedArgs, cfg: LocalConfig, catalog: readonly CatalogEntry[]): Promise<number> {
    const hw = await ports.hardware(), sel = selectModel(hw, catalog), binary = await ports.server.findBinary()
    const vText = binary === undefined ? undefined : await ports.server.version(), version = vText === undefined ? undefined : parseLlamaCppVersion(vText), server = await ports.server.status()
    const entry = parsed.model === undefined ? (sel.ok ? sel.entry : undefined) : catalog.find(c => c.id === parsed.model)
    const vc = entry?.minLlamaCpp === undefined || version === undefined ? undefined : checkLlamaCpp(version, entry.minLlamaCpp)
    let model: Record<string, unknown> = { id: null, present: false, verified: null, source_configured: false }, modelReady = false
    if (entry !== undefined) {
      const path = join(cfg.modelsDir, entry.fileName)
      if (entry.source === undefined) {
        modelReady = await useExistingModelFile(path).then(() => true, () => false)
        model = { id: entry.id, label: entry.label, path, present: modelReady, verified: null, source_configured: false }
      } else {
        const c = await verifyModelFile(path, entry.source); modelReady = c.verified
        model = { id: entry.id, label: entry.label, path, present: c.present, verified: c.verified, source_configured: true, ...(entry.source.bytes === undefined ? {} : { bytes: entry.source.bytes }) }
      }
    }
    // A model nobody has published a file for, and that is not here either, is no choice at all.
    const obtainable = entry !== undefined && (entry.source !== undefined || modelReady)
    const needed = !modelReady ? entry?.source?.bytes : undefined, free = needed === undefined ? undefined : await ports.diskFreeBytes?.(cfg.modelsDir)
    const installable = cfg.llamaServerPath === undefined && ports.engineInstaller?.available(hw) === true
    const ready = sel.ok && binary !== undefined && modelReady && (entry?.minLlamaCpp === undefined || vc?.ok === true)
    return emitDoctor('llama-server', hw, ready, server, {
      selection: sel.ok ? { ok: true, model: sel.entry.id, budget_bytes: sel.budgetBytes, basis: sel.basis } : { ok: false, reason: sel.reason, budget_bytes: sel.budgetBytes, basis: sel.basis },
      ...(obtainable ? {} : { unavailable: memoryReason(hw, catalog) }),
      ...(free === undefined || needed === undefined ? {} : { disk: { free_bytes: free, needed_bytes: needed, ...(free < needed + DISK_MARGIN_BYTES ? { reason: diskReason(hw, needed, free) } : {}) } }),
      llama_server: { found: binary !== undefined, installable, ...(binary === undefined ? {} : { path: binary }), ...(version?.build === undefined ? {} : { build: version.build }), ...(version?.version === undefined ? {} : { version: version.version }), ...(vc === undefined ? {} : { new_enough: vc.ok }) },
      model,
    }, [
      `Hardware:     ${hardwareLine(hw)}`, `Model choice: ${sel.ok ? sel.entry.id : `none (${sel.reason})`}`,
      `llama-server: ${binary === undefined ? 'NOT FOUND (see `xerxes local setup` for install options)' : `${binary}${version === undefined ? ' (version unreadable)' : ` (${version.version === undefined ? '' : `v${version.version}, `}build ${version.build ?? '?'})`}${vc?.ok === false ? `, older than ${entry?.id} needs (b${entry?.minLlamaCpp?.build})` : ''}`}`,
      `Model file:   ${entry === undefined ? 'n/a' : modelReady ? `ok (${String(model.path)})` : model.present === true ? `present but not verified (${String(model.path)})` : `missing (${String(model.path)})`}`,
      `Server:       ${statusLine(server)}`, ready ? 'Ready: run `xerxes local start`.' : 'Not ready yet: run `xerxes local setup`.',
    ])
  }
}
