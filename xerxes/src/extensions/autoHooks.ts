// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Hooks Xerxes turns on by itself. No skill or program is named here; everything is read from what is installed:
 *
 * - what a skill declares: `hooks/hooks.json` or `hooks.json` in its folder, and `hooks:` in its `SKILL.md`
 *   (those run only in chats that use the skill);
 * - what a skill's installer wrote into the settings of any app in the user's home, when the command is in the
 *   folder of a skill that is still installed;
 * - the user's own hooks in Claude Code, whose format this is.
 *
 * Only folders of the user are read. A project's hooks still need the workspace to be trusted, because
 * opening a project must not run its commands.
 */

import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, join, resolve, sep } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { parseShellHookConfig } from './shellHooks.js'

type Environment = Readonly<Record<string, string | undefined>>

export interface HookEntry {
  /** Changes when the hook changes. */
  readonly id: string
  readonly event: string; readonly matcher: string; readonly command: string
  readonly timeoutSeconds?: number
  /** Why Xerxes cannot run it. */
  readonly problem?: string
  readonly hook: Readonly<Record<string, unknown>>
}
export type AutoHookState =
  | 'on' | 'off'
  /** It tells another program that this is a chat of a different app. */
  | 'other-app'
  /** A separate XERXES_HOME does not take over the user's global setup. */
  | 'offered'
  | 'unsupported'
export interface AutoHook extends HookEntry {
  readonly origin: 'skill' | 'claude-code'; readonly state: AutoHookState
  readonly key: string
  readonly skill?: string
  /** Runs only in chats that use the skill. */
  readonly whenUsed?: boolean
  /** Declared by the skill, so its command may refer to this folder. */
  readonly folder?: string
}
export interface AutoHookOptions {
  readonly home: string
  /** `~/.agents` and `~/.claude` are looked up here. */
  readonly sharedHome?: string
  readonly claudeSettings?: string
}
export interface AutoHooks { readonly hooks: readonly AutoHook[]; readonly sources: readonly string[]; readonly errors: readonly string[] }

/** `--agent claude`: the program is told which app the chat belongs to. */
const OTHER_APP = /\s--(?:agent|client)[=\s]+['"]?(?!xerxes\b)[a-z][\w-]*/i
const FRONTMATTER = /^---\s*\r?\n([\s\S]*?)\r?\n---/
const MAX_MANIFEST_CACHE = 1024
const MAX_MANIFEST_BYTES = 1024 * 1024
/** Where a skill declares hooks, inside its folder. */
const SKILL_HOOK_FILES = [join('hooks', 'hooks.json'), 'hooks.json']

export const claudeSettingsPath = (env: Environment): string => join(env.CLAUDE_CONFIG_DIR?.trim() || join(env.HOME?.trim() || homedir(), '.claude'), 'settings.json')
export const hooksOffPath = (home: string): string => join(home, 'hooks-off.json')

/** `XERXES_AUTO_HOOKS=0` leaves only the hooks in the user's own configuration. */
export function autoHookOptions(home: string, env: Environment = process.env): AutoHookOptions | undefined {
  if (/^(0|false|no|off)$/i.test(env.XERXES_AUTO_HOOKS?.trim() ?? '')) return undefined
  return env.XERXES_HOME?.trim() ? { home } : { home, sharedHome: env.HOME?.trim() || homedir(), claudeSettings: claudeSettingsPath(env) }
}

/** The same program in another folder is the same hook: `[ ! -f '/a/x' ] || '/a/x' hook` is `Stop x hook`. */
export function hookKey(event: string, command: string): string {
  const run = command.trim().replace(/^\[ ! -\w (?:'[^']*'|"[^"]*"|\S+) \] \|\| /, '')
  const [, single, double, plain, rest = ''] = /^(?:'([^']*)'|"([^"]*)"|(\S+))([\s\S]*)$/.exec(run) ?? []
  const program = single ?? double ?? plain ?? run
  return `${event} ${program.replaceAll('\\', '/').split('/').at(-1) ?? ''}${rest.replace(/\s+/g, ' ')}`
}

/** The same for a skill's hook, whether the skill declares it or its installer copied it into an app. */
const skillHookKey = (event: string, command: string, folder: string): string =>
  `${basename(folder)}: ${hookKey(event, command.replaceAll(/\$\{(?:CLAUDE_PLUGIN_ROOT|CLAUDE_SKILL_DIR)\}/g, '').replaceAll(folder, ''))}`

/** The hooks in a document in Claude Code's format. */
export function hookEntries(document: Record<string, unknown>): HookEntry[] {
  const found: HookEntry[] = [], seen = new Set<string>()
  if (!isRecord(document.hooks)) return found
  for (const [event, groups] of Object.entries(document.hooks)) for (const group of Array.isArray(groups) ? groups : []) {
    if (!isRecord(group) || !Array.isArray(group.hooks)) continue
    const matcher = typeof group.matcher === 'string' ? group.matcher : ''
    for (const hook of group.hooks) {
      if (!isRecord(hook)) continue
      const id = createHash('sha256').update(JSON.stringify([event, matcher, hook])).digest('hex').slice(0, 16)
      if (seen.has(id)) continue
      seen.add(id)
      let problem = ''
      parseShellHookConfig({ [event]: [{ ...(matcher ? { matcher } : {}), hooks: [hook] }] }, 'hook', message => { problem ||= message.replace(/^.*?: /, '') })
      found.push({
        id, event, matcher, hook, command: typeof hook.command === 'string' ? hook.command : '',
        ...(typeof hook.timeout === 'number' ? { timeoutSeconds: hook.timeout } : {}), ...(problem ? { problem } : {}),
      })
    }
  }
  return found
}

function readObject(path: string): Record<string, unknown> | undefined {
  let content: string
  try { content = readFileSync(path, 'utf8') } catch (error) { if (isMissingFileError(error)) return undefined; throw new Error(`Could not read ${path}: ${errorMessage(error)}`) }
  let value: unknown
  try { value = JSON.parse(content) } catch (error) { throw new Error(`Could not read ${path}: ${errorMessage(error)}`) }
  if (!isRecord(value)) throw new Error(`${path} must contain a JSON object`)
  return value
}

/** The hooks the user turned off, by `hookKey`, so an update of the skill does not turn them on again. */
export function readHooksOff(home: string): string[] {
  const off = readObject(hooksOffPath(home))?.off
  return Array.isArray(off) ? off.filter((key): key is string => typeof key === 'string') : []
}

interface Manifest { readonly name?: string; readonly entries: readonly HookEntry[] }
const manifests = new Map<string, { readonly stamp: string; readonly value: Manifest }>()

/** Parsed once per version of the file. A missing file has no hooks. */
function manifest(path: string, parse: (content: string) => Record<string, unknown>): Manifest {
  let stamp: string
  try { const info = statSync(path); if (!info.isFile() || info.size > MAX_MANIFEST_BYTES) return { entries: [] }; stamp = `${info.ino}:${info.size}:${info.mtimeMs}` } catch { return { entries: [] } }
  const known = manifests.get(path)
  if (known?.stamp === stamp) return known.value
  const document = parse(readFileSync(path, 'utf8')), value = { ...(typeof document.name === 'string' ? { name: document.name } : {}), entries: hookEntries(document) }
  manifests.delete(path); manifests.set(path, { stamp, value })
  if (manifests.size > MAX_MANIFEST_CACHE) manifests.delete(manifests.keys().next().value!)
  return value
}

const parseJson = (content: string): Record<string, unknown> => { const value: unknown = JSON.parse(content); return isRecord(value) ? value : {} }
function parseFrontmatter(content: string): Record<string, unknown> {
  const block = FRONTMATTER.exec(content)?.[1]
  if (block === undefined || !/^hooks\s*:/m.test(block)) return {}
  const value: unknown = Bun.YAML.parse(block)
  return isRecord(value) ? value : {}
}

const names = (folder: string): string[] => { try { return readdirSync(folder) } catch { return [] } }
/**
 * Whether writing these files gives a skill hooks, or changes a skill that has them. Xerxes writes skills itself, from
 * what it saw in a chat, and what it saw must not become a command that runs by itself.
 */
export function touchesSkillHooks(folder: string, files: readonly string[]): boolean {
  const plain = (path: string): string => path.normalize('NFKC').toLowerCase().replaceAll('\\', '/').split('/').filter(part => part && part !== '.').join('/')
  if (files.some(file => plain(file) === 'hooks.json' || plain(file) === 'hooks/hooks.json')) return true
  if (SKILL_HOOK_FILES.some(file => existsSync(join(folder, file)))) return true
  try { return manifest(join(folder, 'SKILL.md'), parseFrontmatter).entries.length > 0 } catch { return true }
}

/** The folders Xerxes loads the user's skills from, the ones for Xerxes first. */
const skillFolders = (options: AutoHookOptions): string[] =>
  [join(options.home, 'skills'), ...(options.sharedHome === undefined ? [] : [join(options.sharedHome, '.agents', 'skills'), join(options.sharedHome, '.claude', 'skills')])]

/** The skill a command belongs to: `~/.<app>/…/skills/<name>/…`, so never one in a project. `installed` is false for one that was removed. */
function owner(command: string, userHome: string): { readonly skill: string; readonly folder: string; readonly installed: boolean } | undefined {
  const text = command.replaceAll(/\$\{?HOME\}?|(?<=^|[\s'"])~(?=\/)/g, () => userHome)
  const [, folder, skill] = /((?:[a-zA-Z]:)?[\\/][^'"]*?[\\/]skills[\\/]([^\\/'"]+))[\\/]/.exec(text) ?? []
  if (folder === undefined || skill === undefined || !resolve(folder).startsWith(`${userHome}${sep}.`)) return undefined
  return { skill, folder, installed: existsSync(join(folder, 'SKILL.md')) }
}

/** What a skill declares comes first, so a copy of it in an app's settings does not run a second time. */
export function readAutoHooks(options: AutoHookOptions): AutoHooks {
  const sources: string[] = [], errors: string[] = [], hooks: AutoHook[] = [], known = new Set<string>()
  const guarded = <T>(read: () => T, fallback: T, path?: string): T => { try { return read() } catch (error) { errors.push(path === undefined ? errorMessage(error) : `Could not read ${path}: ${errorMessage(error)}`); return fallback } }
  // When it is not known what was turned off, nothing is turned on.
  const off = guarded<ReadonlySet<string> | undefined>(() => new Set(readHooksOff(options.home)), undefined)
  /** Hooks of one file. Only hooks of earlier files count as the same, because one file may list a command for several tools. */
  const addFile = (path: string, rows: readonly (HookEntry & Pick<AutoHook, 'origin' | 'skill' | 'whenUsed' | 'folder'> & { readonly within?: string })[], offered = false): void => {
    const added = rows.flatMap(({ within, ...row }): AutoHook[] => {
      const key = within === undefined ? hookKey(row.event, row.command) : skillHookKey(row.event, row.command, within)
      if (row.command && known.has(key)) return []
      // Turning it on would make it run in every chat, not only in those that use the skill.
      if (row.whenUsed && !row.problem && OTHER_APP.test(row.command)) return [{ ...row, key, state: 'unsupported', problem: 'It would report this chat as another app\'s' }]
      return [{ ...row, key, state: row.problem ? 'unsupported' as const : OTHER_APP.test(row.command) ? 'other-app' as const : offered ? 'offered' as const : off === undefined || off.has(key) ? 'off' as const : 'on' as const }]
    })
    for (const row of added) known.add(row.key)
    if (added.length) sources.push(path)
    hooks.push(...added)
  }

  const skills = new Set<string>()
  for (const root of skillFolders(options)) for (const name of names(root)) {
    const folder = join(root, name), document = join(folder, 'SKILL.md')
    if (skills.has(name) || !existsSync(document)) continue
    skills.add(name)
    // Two skills can declare the same command, and each runs its own file.
    const declared = (entry: HookEntry) => ({ ...entry, id: createHash('sha256').update(`${name} ${entry.id}`).digest('hex').slice(0, 16), folder, within: folder })
    for (const path of SKILL_HOOK_FILES.map(file => join(folder, file))) {
      const { entries } = guarded(() => manifest(path, parseJson), { entries: [] }, path)
      addFile(path, entries.map(entry => ({ ...declared(entry), origin: 'skill', skill: name })))
    }
    const own = guarded<Manifest>(() => manifest(document, parseFrontmatter), { entries: [] }, document)
    addFile(document, own.entries.map(entry => ({ ...declared(entry), origin: 'skill', skill: own.name ?? name, whenUsed: true })))
  }

  const userHome = options.sharedHome === undefined ? undefined : resolve(options.sharedHome)
  const fromApp = (entries: readonly HookEntry[]) => entries.flatMap(entry => {
    const of = userHome === undefined ? undefined : owner(entry.command, userHome)
    if (of?.installed === false) return []
    return [{ ...entry, ...(of ? { origin: 'skill' as const, skill: of.skill, within: of.folder } : { origin: 'claude-code' as const }) }]
  })
  const claude = options.claudeSettings
  if (claude !== undefined) {
    const document = guarded(() => readObject(claude), undefined)
    addFile(claude, fromApp(document ? hookEntries(document) : []), userHome === undefined)
  }
  // Other apps have formats and approvals of their own, so only what clearly belongs to an installed skill is used.
  for (const name of userHome === undefined ? [] : names(userHome)) {
    if (!name.startsWith('.') || join(userHome!, name) === resolve(options.home)) continue
    for (const file of ['hooks.json', 'settings.json']) {
      const path = join(userHome!, name, file)
      if (path === claude) continue
      let entries: readonly HookEntry[]
      try { ({ entries } = manifest(path, parseJson)) } catch { continue }
      addFile(path, fromApp(entries).filter(row => row.origin === 'skill' && !row.problem && !OTHER_APP.test(row.command)))
    }
  }
  return { hooks, sources, errors }
}
