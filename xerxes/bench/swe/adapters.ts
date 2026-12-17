// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Harness adapters. Each adapter turns one run context into an argv-only command (no shell) and
 * parses that harness's stdout into a HarnessTrace. Every adapter points its model traffic at the
 * metering proxy (`ctx.proxyBaseUrl`) with a dummy key; the proxy swaps in the real key, so real
 * credentials never enter a harness process or its config files.
 *
 * Confidence:
 * - xerxes: CONFIRMED against `xerxes headless` (board #74/#161, harnessHeadless.test.ts).
 * - pi: flags and JSON event names follow pi's docs (cli.md, json.md, models.md); the absolute
 *   `@<path>` prompt file and the anthropic baseUrl suffix are UNCONFIRMED until the smoke gate passes.
 * - hermes: CONFIRMED against Hermes Agent v1.0.6 (`hermes chat --oneshot --format stream-json`), run
 *   under macOS sandbox-exec so it can never read or write the account's real ~/.hermes (fail closed).
 */

import { existsSync, realpathSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { userInfo } from 'node:os'
import { delimiter, dirname, join, resolve, sep } from 'node:path'

import { parseHermesStream } from './hermesStream.js'

import { ZERO_USAGE, addUsage, isRecord, nonNegativeNumber, optionalString, type CommandResult, type CommandSpec, type HarnessTrace, type ToolCallTrace, type TokenUsage } from './types.js'

export type ProviderApi = 'openai' | 'anthropic'

/** Dummy credential handed to harnesses; the proxy replaces it with the real upstream key. */
export const PROXY_DUMMY_KEY = 'bench-proxy-key'

export interface AdapterRunContext {
  readonly runId: string
  /** The task repository the harness edits (its cwd). */
  readonly workspaceDir: string
  /** Fresh private HOME / config dir for this run only. */
  readonly homeDir: string
  /** Absolute path of the rendered prompt, kept OUTSIDE the workspace so it never shows up in the diff. */
  readonly promptFile: string
  readonly promptText: string
  /** `http://127.0.0.1:<port>/r/<runId>` */
  readonly proxyBaseUrl: string
  readonly provider: ProviderApi
  readonly model: string
  readonly maxCalls: number
  readonly timeoutMs: number
  /** Model context window in tokens, from `--context-window`. Undefined means the harness keeps its default. */
  readonly contextWindow?: number
}

export interface HarnessAdapter {
  readonly id: string
  readonly confirmed: boolean
  readonly notes: readonly string[]
  prepare(ctx: AdapterRunContext): Promise<CommandSpec>
  parse(result: CommandResult): HarnessTrace
}

/** Allow-listed child environment: no provider keys or GIT_* variables leak from the parent. */
export function baseChildEnv(homeDir: string, extra: Readonly<Record<string, string>> = {}): Record<string, string> {
  const bunDir = dirname(process.execPath)
  const path = [bunDir, process.env.PATH ?? '/usr/local/bin:/usr/bin:/bin'].join(delimiter)
  return {
    PATH: path,
    HOME: homeDir,
    TMPDIR: process.env.TMPDIR ?? '/tmp',
    LANG: process.env.LANG ?? 'C.UTF-8',
    TERM: 'dumb',
    NO_COLOR: '1',
    CI: '1',
    ...extra,
  }
}

const jsonLines = (stdout: string): Record<string, unknown>[] => {
  const out: Record<string, unknown>[] = []
  for (const line of stdout.split('\n')) {
    const trimmed = line.replace(/\r$/, '').trim()
    if (!trimmed.startsWith('{')) continue
    try { const value: unknown = JSON.parse(trimmed); if (isRecord(value)) out.push(value) } catch { /* ignore non-JSON lines */ }
  }
  return out
}

const providerBaseUrl = (ctx: AdapterRunContext): string => ctx.provider === 'openai' ? `${ctx.proxyBaseUrl}/v1` : ctx.proxyBaseUrl

// ---------------------------------------------------------------- xerxes

/**
 * `headless`: `xerxes headless` JSONL (round budget with wrap-up, verify-on-stop).
 * `oneshot`: fallback for builds without `headless` (e.g. a baseline at the pre-goal HEAD):
 * `xerxes --output-format stream-json --no-save -- <prompt>`, cwd = workspace, no round budget in
 * the harness; the proxy's per-run call cap is the only limit.
 */
export type XerxesEntry = 'headless' | 'oneshot'

export interface XerxesAdapterOptions {
  /** Arm id (default `xerxes`), so several xerxes builds can run side by side. */
  readonly id?: string
  /** Path to xerxes/src/cli.ts (default: this repo's). */
  readonly cliPath?: string
  readonly entry?: XerxesEntry
  readonly bunExecutable?: string
  readonly approvals?: 'accept-all' | 'deny'
  readonly agent?: string
}

/** A cli.ts source that registers the `headless` subcommand can use the headless entry. */
export const xerxesEntryFor = (cliSource: string): XerxesEntry => /['"]headless['"]/.test(cliSource) ? 'headless' : 'oneshot'

export function createXerxesAdapter(options: XerxesAdapterOptions = {}): HarnessAdapter {
  return (options.entry ?? 'headless') === 'oneshot' ? createXerxesOneShotAdapter(options) : createXerxesHeadlessAdapter(options)
}

const writeXerxesConfig = async (ctx: AdapterRunContext, extra: Readonly<Record<string, string>> = {}): Promise<void> => {
  const configDir = join(ctx.homeDir, 'daemon')
  await mkdir(configDir, { recursive: true })
  await writeFile(join(configDir, 'config.json'), `${JSON.stringify({
    runtime: { provider: ctx.provider, model: ctx.model, base_url: providerBaseUrl(ctx), api_key: PROXY_DUMMY_KEY, ...extra },
  }, null, 2)}\n`, 'utf8')
  if (ctx.contextWindow !== undefined) await writeXerxesContextWindow(ctx, ctx.contextWindow)
}

/**
 * Xerxes reads a model's context window from the active provider profile in `$XERXES_HOME/profiles.json`
 * (`model_overrides[<model>].context_limit`, see src/bridge/profiles.ts resolvedProfileContextLimit).
 * `runtime.*` in config.json still wins for the route (src/daemon/runtimeConnection.ts), so this profile
 * only supplies the window; it names the same proxy URL and dummy key anyway.
 */
export const XERXES_BENCH_PROFILE = 'bench'
const writeXerxesContextWindow = async (ctx: AdapterRunContext, contextWindow: number): Promise<void> => {
  await writeFile(join(ctx.homeDir, 'profiles.json'), `${JSON.stringify({
    active: XERXES_BENCH_PROFILE,
    profiles: {
      [XERXES_BENCH_PROFILE]: {
        name: XERXES_BENCH_PROFILE, provider: ctx.provider, base_url: providerBaseUrl(ctx), api_key: PROXY_DUMMY_KEY, model: ctx.model,
        sampling: {}, model_overrides: { [ctx.model]: { context_limit: contextWindow } },
      },
    },
  }, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 })
}

function createXerxesOneShotAdapter(options: XerxesAdapterOptions): HarnessAdapter {
  const cliPath = options.cliPath ?? resolve(import.meta.dir, '../../src/cli.ts')
  const bun = options.bunExecutable ?? process.execPath
  return {
    id: options.id ?? 'xerxes',
    confirmed: true,
    notes: [
      `xerxes one-shot stream-json fallback (${cliPath}): no harness round budget, wrap-up or verify-on-stop; the proxy call cap ends the run with a provider error.`,
    ],
    async prepare(ctx) {
      // One-shot has no --approvals flag; accept-all in config matches headless `--approvals accept-all`.
      await writeXerxesConfig(ctx, { permission_mode: options.approvals ?? 'accept-all' })
      return {
        argv: [bun, cliPath, '--output-format', 'stream-json', '--no-save', ...(options.agent === undefined ? [] : ['--agent', options.agent]), '--', ctx.promptText],
        cwd: ctx.workspaceDir,
        env: baseChildEnv(ctx.homeDir, { XERXES_HOME: ctx.homeDir }),
        timeoutMs: ctx.timeoutMs,
      }
    },
    parse(result) {
      const toolCalls: ToolCallTrace[] = []
      let usage: TokenUsage | undefined
      let text = ''
      let finalText: string | undefined
      let isError = false
      let stopReason: string | undefined
      for (const record of jsonLines(result.stdout)) {
        if (record.type === 'text' && typeof record.text === 'string') { text += record.text; finalText = text }
        else if (record.type === 'tool_start') text = ''
        else if (record.type === 'tool_end' && isRecord(record.result)) {
          text = ''
          toolCalls.push({
            name: optionalString(record.result.name) ?? 'unknown',
            ok: record.result.permitted === true && !/^Tool execution failed/.test(String(record.result.result ?? '')),
            ...(typeof record.result.durationMs === 'number' ? { durationMs: record.result.durationMs } : {}),
          })
        } else if (record.type === 'result') {
          isError = record.is_error === true
          stopReason = optionalString(record.stop_reason)
          const u = isRecord(record.usage) && isRecord(record.usage.cumulative) ? record.usage.cumulative : undefined
          if (u !== undefined) {
            usage = {
              inputTokens: nonNegativeNumber(u.inputTokens), outputTokens: nonNegativeNumber(u.outputTokens),
              cacheReadTokens: nonNegativeNumber(u.cacheReadTokens), cacheWriteTokens: nonNegativeNumber(u.cacheCreationTokens),
            }
          }
        }
      }
      const outcome = result.timedOut ? 'timeout' : result.exitCode === 130 ? 'interrupted' : isError || result.exitCode !== 0 ? 'error' : stopReason ?? 'completed'
      return { toolCalls, outcome, ...(usage === undefined ? {} : { usage }), ...(finalText === undefined ? {} : { finalText }) }
    },
  }
}

function createXerxesHeadlessAdapter(options: XerxesAdapterOptions): HarnessAdapter {
  const cliPath = options.cliPath ?? resolve(import.meta.dir, '../../src/cli.ts')
  const bun = options.bunExecutable ?? process.execPath
  return {
    id: options.id ?? 'xerxes',
    confirmed: true,
    notes: ['xerxes headless JSONL (board #74). Model/base URL via a fresh $XERXES_HOME/daemon/config.json.'],
    async prepare(ctx) {
      await writeXerxesConfig(ctx)
      return {
        argv: [
          bun, cliPath, 'headless',
          '--prompt-file', ctx.promptFile,
          '--cwd', ctx.workspaceDir,
          '--max-rounds', String(ctx.maxCalls),
          '--approvals', options.approvals ?? 'accept-all',
          '--no-save',
          ...(options.agent === undefined ? [] : ['--agent', options.agent]),
        ],
        cwd: ctx.workspaceDir,
        env: baseChildEnv(ctx.homeDir, { XERXES_HOME: ctx.homeDir }),
        timeoutMs: ctx.timeoutMs,
      }
    },
    parse(result) {
      const toolCalls: ToolCallTrace[] = []
      let usage: TokenUsage = ZERO_USAGE
      let modelCalls = 0
      let finalText: string | undefined
      let outcome: string | undefined
      let rounds: number | undefined
      for (const record of jsonLines(result.stdout)) {
        switch (record.type) {
          case 'tool_end':
            toolCalls.push({
              name: optionalString(record.tool) ?? 'unknown',
              ok: record.ok === true,
              ...(typeof record.duration_ms === 'number' ? { durationMs: record.duration_ms } : {}),
            })
            break
          case 'usage':
            modelCalls += 1
            usage = addUsage(usage, {
              inputTokens: nonNegativeNumber(record.input_tokens),
              outputTokens: nonNegativeNumber(record.output_tokens),
              cacheReadTokens: nonNegativeNumber(record.cache_read_tokens),
              cacheWriteTokens: nonNegativeNumber(record.cache_creation_tokens),
            })
            break
          case 'assistant_text': {
            const text = optionalString(record.text)
            if (text !== undefined) finalText = text
            break
          }
          case 'result':
            outcome = optionalString(record.outcome)
            if (typeof record.rounds === 'number') rounds = record.rounds
            break
          default:
            break
        }
      }
      return {
        toolCalls, modelCalls, usage,
        outcome: outcome ?? (result.timedOut ? 'timeout' : result.exitCode === 0 ? 'completed' : 'error'),
        ...(rounds === undefined ? {} : { rounds }),
        ...(finalText === undefined ? {} : { finalText }),
      }
    },
  }
}

// ---------------------------------------------------------------- pi

export interface PiAdapterOptions {
  readonly executable?: string
}

export function createPiAdapter(options: PiAdapterOptions = {}): HarnessAdapter {
  return {
    id: 'pi',
    confirmed: false,
    notes: [
      'pi --mode json --no-session @<prompt> with cwd = workspace; a private --agent-dir holds models.json pointing provider "bench" at the proxy.',
      'UNCONFIRMED: absolute @path prompt files; anthropic baseUrl without /v1. The smoke gate decides.',
      'Usage is summed from message_end (assistant), never from message_update.',
    ],
    async prepare(ctx) {
      const agentDir = join(ctx.homeDir, 'pi-agent')
      await mkdir(agentDir, { recursive: true })
      await writeFile(join(agentDir, 'models.json'), `${JSON.stringify({
        providers: {
          bench: {
            baseUrl: providerBaseUrl(ctx),
            api: ctx.provider === 'anthropic' ? 'anthropic-messages' : 'openai-completions',
            apiKey: PROXY_DUMMY_KEY,
            models: [{ id: ctx.model }],
          },
        },
      }, null, 2)}\n`, 'utf8')
      return {
        argv: [options.executable ?? 'pi', '--agent-dir', agentDir, '--provider', 'bench', '--model', ctx.model, '--mode', 'json', '--no-session', `@${ctx.promptFile}`],
        cwd: ctx.workspaceDir,
        env: baseChildEnv(ctx.homeDir, { PI_CODING_AGENT_DIR: agentDir }),
        timeoutMs: ctx.timeoutMs,
      }
    },
    parse(result) {
      const toolCalls: ToolCallTrace[] = []
      let usage: TokenUsage = ZERO_USAGE
      let modelCalls = 0
      let cost = 0
      let finalText: string | undefined
      let aborted = false
      for (const record of jsonLines(result.stdout)) {
        if (record.type === 'message_end' && isRecord(record.message) && record.message.role === 'assistant') {
          modelCalls += 1
          const u = isRecord(record.message.usage) ? record.message.usage : {}
          usage = addUsage(usage, {
            inputTokens: nonNegativeNumber(u.input),
            outputTokens: nonNegativeNumber(u.output),
            cacheReadTokens: nonNegativeNumber(u.cacheRead),
            cacheWriteTokens: nonNegativeNumber(u.cacheWrite),
          })
          if (isRecord(u.cost)) cost += nonNegativeNumber(u.cost.total)
          const content = record.message.content
          if (Array.isArray(content)) {
            const text = content.filter(isRecord).filter(b => b.type === 'text' && typeof b.text === 'string').map(b => b.text as string).join('')
            if (text) finalText = text
          }
        } else if (record.type === 'tool_execution_end') {
          toolCalls.push({
            name: optionalString(record.toolName) ?? 'unknown',
            ok: record.isError !== true,
            ...(typeof record.durationMs === 'number' ? { durationMs: record.durationMs } : {}),
          })
        } else if (record.type === 'agent_settled' && record.aborted === true) {
          aborted = true
        }
      }
      return {
        toolCalls, modelCalls, usage, costUsd: cost,
        outcome: result.timedOut ? 'timeout' : aborted ? 'aborted' : result.exitCode === 0 ? 'completed' : 'error',
        ...(finalText === undefined ? {} : { finalText }),
      }
    },
  }
}

// ---------------------------------------------------------------- hermes

export interface HermesAdapterOptions {
  /** hermes launcher (default: $HERMES_BIN, else <account home>/.local/bin/hermes, the installer's shim). */
  readonly executable?: string
  /** The OS account's home whose `.hermes` is walled off (default: the password-database home, never $HOME). */
  readonly accountHome?: string
  /** sandbox-exec path (default /usr/bin/sandbox-exec). Tests point it at a stub. */
  readonly sandboxExec?: string
  /**
   * Test-only legacy escape hatch: a raw argv template ({prompt}, {prompt_file}, {model}, {base_url}).
   * It is NOT sandboxed and NOT confirmed, and no CLI path can select it (adapterById never passes one).
   */
  readonly argvTemplate?: readonly string[]
}

/** Seconds an auto-started sessions-only gateway waits idle before exiting (Hermes default is 600). */
export const HERMES_GATEWAY_IDLE_EXIT_SECONDS = 5

/** The account's real home from the password database, so a repointed $HOME cannot hide it. */
const accountHomeDir = (): string => { try { return userInfo().homedir } catch { return process.env.HOME ?? '' } }

/** realpath of the nearest existing ancestor plus the missing tail, so /var vs /private/var spellings compare equal. */
const realOrSelf = (path: string): string => {
  const absolute = resolve(path)
  let head = absolute
  const tail: string[] = []
  for (;;) {
    try { return join(realpathSync(head), ...tail) } catch { /* not on disk yet: climb */ }
    const parent = dirname(head)
    if (parent === head) return absolute
    tail.unshift(head.slice(parent.length).replace(/^[\\/]+/, ''))
    head = parent
  }
}

/**
 * SBPL profile: allow everything except any file access to, or unix-socket connect into, the account's
 * real Hermes home (credentials, messaging gateway socket, cron). Both the spelled and resolved paths are
 * listed. The sandbox is inherited by every child, including the setsid gateway Hermes auto-starts.
 */
export function hermesSandboxProfile(realHermesHome: string): string {
  const paths = [...new Set([resolve(realHermesHome), realOrSelf(realHermesHome)])]
  const quoted = paths.map(p => `(subpath ${JSON.stringify(p)})`).join(' ')
  return [
    '(version 1)',
    '(allow default)',
    `(deny file-read* file-write* ${quoted})`,
    `(deny network-outbound ${paths.map(p => `(remote unix-socket (subpath ${JSON.stringify(p)}))`).join(' ')})`,
  ].join('')
}

/** config.yaml for the private HERMES_HOME. Keys verified against Hermes v1.0.6 source and a live probe. */
export function hermesConfigYaml(ctx: AdapterRunContext, baseUrl: string): string {
  return [
    '# Written by xerxes-bench for one run. Private HERMES_HOME; never the account ~/.hermes.',
    'model:',
    // model.context_length only applies when default + base_url match the runtime route (agent_init.py
    // _scope_context_length_to_default_runtime), so both repeat the -m / --base-url values exactly.
    `  default: ${JSON.stringify(ctx.model)}`,
    '  provider: custom',
    `  base_url: ${JSON.stringify(baseUrl)}`,
    ...(ctx.contextWindow === undefined ? [] : [`  context_length: ${ctx.contextWindow}`]),
    'gateway:',
    // The one-shot run auto-starts a detached sessions-only gateway (no platforms, no cron) in this home;
    // it would otherwise linger 600 s after the run.
    `  unmanaged_idle_exit_seconds: ${HERMES_GATEWAY_IDLE_EXIT_SECONDS}`,
    'auxiliary:',
    '  title_generation:',
    // Bookkeeping only: skips the background session-title model call so the proxy ledger counts agent calls.
    '    model_upgrade_enabled: false',
    '',
  ].join('\n')
}

export function createHermesAdapter(options: HermesAdapterOptions = {}): HarnessAdapter {
  const accountHome = options.accountHome ?? accountHomeDir()
  const realHermesHome = join(accountHome, '.hermes')
  const executable = options.executable ?? process.env.HERMES_BIN ?? join(accountHome, '.local', 'bin', 'hermes')
  const sandboxExec = options.sandboxExec ?? '/usr/bin/sandbox-exec'
  const template = options.argvTemplate
  return {
    id: 'hermes',
    confirmed: template === undefined,
    notes: [
      `hermes chat --query-file <prompt> --oneshot --format stream-json --provider custom --base-url <proxy>/v1 --api-key <dummy> -m <model> --max-turns <maxCalls> --yolo (${executable}).`,
      `Runs under ${sandboxExec}, which denies all access to ${realHermesHome}; HOME and HERMES_HOME are the run's private home.`,
      'Default toolsets, prompt and skills as shipped. Sampling Hermes sends by default on a custom endpoint: reasoning_effort "medium", stream with include_usage; no temperature/top_p/max_tokens.',
      '--max-turns hit: Hermes makes one extra non-streamed summary call and exits 1; parsed as outcome "partial".',
    ],
    async prepare(ctx) {
      if (ctx.provider !== 'openai') throw new Error('hermes adapter only supports --provider openai (OpenAI-compatible endpoint)')
      const privateHome = realOrSelf(ctx.homeDir)
      const walled = realOrSelf(realHermesHome)
      if (privateHome === realOrSelf(accountHome) || privateHome === walled || privateHome.startsWith(`${walled}${sep}`)) {
        throw new Error(`hermes isolation: private home ${ctx.homeDir} must not be the account home or inside ${realHermesHome}`)
      }
      const hermesDir = join(ctx.homeDir, '.hermes')
      await mkdir(hermesDir, { recursive: true })
      const baseUrl = providerBaseUrl(ctx)
      await writeFile(join(hermesDir, 'config.yaml'), hermesConfigYaml(ctx, baseUrl), { encoding: 'utf8', mode: 0o600 })
      const env = baseChildEnv(ctx.homeDir, { HERMES_HOME: hermesDir, OPENAI_BASE_URL: baseUrl, OPENAI_API_KEY: PROXY_DUMMY_KEY })
      if (template !== undefined) {
        const fill = (part: string): string => part
          .replaceAll('{prompt}', ctx.promptText).replaceAll('{prompt_file}', ctx.promptFile)
          .replaceAll('{model}', ctx.model).replaceAll('{base_url}', baseUrl)
        return { argv: template.map(fill), cwd: ctx.workspaceDir, env, timeoutMs: ctx.timeoutMs }
      }
      // Fail closed: without the OS sandbox there is no proof Hermes stays out of the account home.
      if (process.platform !== 'darwin' || !existsSync(sandboxExec)) {
        throw new Error(`hermes isolation: ${sandboxExec} is required (macOS) to wall off ${realHermesHome}; refusing to run unsandboxed`)
      }
      return {
        argv: [
          sandboxExec, '-p', hermesSandboxProfile(realHermesHome),
          executable, 'chat',
          '--query-file', ctx.promptFile,
          '--oneshot', '--format', 'stream-json',
          '--provider', 'custom', '--base-url', baseUrl, '--api-key', PROXY_DUMMY_KEY,
          '-m', ctx.model,
          '--max-turns', String(ctx.maxCalls),
          '--yolo',
        ],
        cwd: ctx.workspaceDir,
        env,
        timeoutMs: ctx.timeoutMs,
      }
    },
    parse(result) {
      return parseHermesStream(result)
    },
  }
}

export interface XerxesArmSpec { readonly id: string; readonly cliPath: string; readonly entry?: XerxesEntry }

/**
 * `<id>=<path to cli.ts>[#headless|#oneshot]`, e.g. `xerxes-head=/tmp/base/xerxes/src/cli.ts`.
 * Undefined for plain arm names (xerxes, pi, hermes).
 */
export function parseXerxesArmSpec(spec: string): XerxesArmSpec | undefined {
  const eq = spec.indexOf('=')
  if (eq < 0) return undefined
  const id = spec.slice(0, eq).trim()
  let path = spec.slice(eq + 1).trim()
  let entry: XerxesEntry | undefined
  const hash = /#(headless|oneshot)$/.exec(path)
  if (hash !== null) { entry = hash[1] as XerxesEntry; path = path.slice(0, hash.index) }
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(id)) throw new Error(`arm id must match [A-Za-z0-9][A-Za-z0-9._-]*: ${id}`)
  if (!path) throw new Error(`arm ${id} needs a path to cli.ts after "="`)
  return { id, cliPath: resolve(path), ...(entry === undefined ? {} : { entry }) }
}

/** Resolve an arm spec; for `id=path` without an explicit entry, the entry is detected from cli.ts. */
export async function resolveArm(spec: string, readText: (path: string) => Promise<string> = p => Bun.file(p).text()): Promise<HarnessAdapter> {
  const parsed = parseXerxesArmSpec(spec)
  if (parsed === undefined) return adapterById(spec.trim())
  const entry = parsed.entry ?? xerxesEntryFor(await readText(parsed.cliPath))
  return createXerxesAdapter({ id: parsed.id, cliPath: parsed.cliPath, entry })
}

export function adapterById(id: string, overrides: { readonly hermesExecutable?: string; readonly piExecutable?: string } = {}): HarnessAdapter {
  switch (id) {
    case 'xerxes': return createXerxesAdapter()
    case 'pi': return createPiAdapter(overrides.piExecutable === undefined ? {} : { executable: overrides.piExecutable })
    case 'hermes': return createHermesAdapter(overrides.hermesExecutable === undefined ? {} : { executable: overrides.hermesExecutable })
    default: throw new Error(`unknown arm "${id}" (expected xerxes, pi or hermes)`)
  }
}
