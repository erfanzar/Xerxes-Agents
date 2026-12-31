// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** What the Hooks page shows and changes. Hooks that run by themselves come from autoHooks.ts; `<XERXES_HOME>/hooks.json` holds the ones the user added. */

import { existsSync } from 'node:fs'
import { mkdir, readFile, rename, rm } from 'node:fs/promises'
import { join } from 'node:path'

import { isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { autoHookOptions, claudeSettingsPath, hookEntries, hookKey, hooksOffPath, readAutoHooks, readHooksOff, type AutoHook, type HookEntry } from './autoHooks.js'

export interface HookChoice extends Omit<HookEntry, 'hook'> {
  /** It runs in Xerxes. */
  readonly added: boolean
  /** Not set for hooks in `hooks.json`. */
  readonly origin?: AutoHook['origin']; readonly skill?: string; readonly state?: AutoHook['state']; readonly whenUsed?: boolean
}
export interface HookChoices { readonly source: string; readonly file: string; readonly hooks: readonly HookChoice[]; readonly saved: readonly HookChoice[] }
interface HookPaths { readonly home: string; readonly environment?: Readonly<Record<string, string | undefined>> }

const hooksFile = (home: string): string => join(home, 'hooks.json')

async function readObject(path: string): Promise<Record<string, unknown>> {
  let content: string
  try { content = await readFile(path, 'utf8') } catch (error) { if (isMissingFileError(error)) return {}; throw error }
  let value: unknown
  try { value = JSON.parse(content) } catch (error) { throw new Error(`Could not read ${path}: ${errorMessage(error)}`) }
  if (!isRecord(value)) throw new Error(`${path} must contain a JSON object`)
  return value
}

async function writeObject(path: string, home: string, value: Record<string, unknown>): Promise<void> {
  await mkdir(home, { recursive: true })
  const draft = `${path}.${crypto.randomUUID()}.tmp`
  try { await Bun.write(draft, `${JSON.stringify(value, null, 2)}\n`, { mode: 0o600 }); await rename(draft, path) } finally { await rm(draft, { force: true }) }
}

function found(paths: HookPaths): readonly AutoHook[] {
  const environment = paths.environment ?? process.env, automatic = autoHookOptions(paths.home, environment)
  // Without the automatic ones, what Claude Code has can still be added by hand.
  const { hooks, errors } = readAutoHooks({ home: paths.home, claudeSettings: claudeSettingsPath(environment), ...automatic })
  // One broken file must not hide the other hooks. The running configuration reports it.
  if (errors.length && !automatic) throw new Error(errors.join('\n'))
  // Added by hand, a hook of a skill would run in every chat, so those are left out here.
  return automatic ? hooks : hooks.filter(hook => !hook.whenUsed).map(hook => (hook.state === 'on' || hook.state === 'off' ? { ...hook, state: 'offered' } : hook))
}

const choice = ({ hook: _hook, key: _key, folder: _folder, ...rest }: HookEntry & Partial<AutoHook>, added: boolean): HookChoice => ({ ...rest, added })

export async function listHookChoices(paths: HookPaths): Promise<HookChoices> {
  const file = hooksFile(paths.home), saved = hookEntries(await readObject(file)), known = new Set(saved.map(entry => hookKey(entry.event, entry.command)))
  return {
    source: claudeSettingsPath(paths.environment ?? process.env), file,
    hooks: found(paths).map(hook => choice(hook, hook.state === 'on' || (hook.state !== 'unsupported' && known.has(hookKey(hook.event, hook.command))))),
    saved: saved.map(entry => choice(entry, true)),
  }
}

let writes: Promise<unknown> = Promise.resolve()
function inOrder(work: () => Promise<void>): Promise<void> {
  const next = writes.then(work)
  writes = next.catch(() => undefined)
  return next
}

async function changeSaved(paths: HookPaths, edit: (hooks: Record<string, unknown[]>) => void): Promise<void> {
  const file = hooksFile(paths.home), other = ['hooks.yaml', 'hooks.yml'].map(name => join(paths.home, name)).find(existsSync)
  if (other) throw new Error(`Your hooks are in ${other}. Change them there.`)
  const document = await readObject(file), hooks: Record<string, unknown[]> = {}
  for (const [event, groups] of Object.entries(isRecord(document.hooks) ? document.hooks : {})) hooks[event] = Array.isArray(groups) ? [...groups] : []
  edit(hooks)
  for (const event of Object.keys(hooks)) if (!hooks[event]!.length) delete hooks[event]
  await writeObject(file, paths.home, { ...document, hooks })
}

async function changeOff(paths: HookPaths, edit: (off: Set<string>) => void): Promise<void> {
  const off = new Set(readHooksOff(paths.home)), before = off.size
  edit(off)
  if (off.size !== before) await writeObject(hooksOffPath(paths.home), paths.home, { off: [...off].sort() })
}

/** Turn these hooks on. IDs come from `listHookChoices`, so a hook that changed since then is refused. */
export function addHooks(ids: readonly string[], paths: HookPaths): Promise<void> {
  return inOrder(async () => {
    const offered = found(paths), picked = ids.map(id => {
      const hook = offered.find(row => row.id === id)
      if (!hook) throw new Error('That hook is no longer there. Refresh the list.')
      if (hook.problem) throw new Error(hook.problem)
      return hook
    })
    const automatic = picked.filter(hook => hook.state === 'off'), copied = picked.filter(hook => hook.state === 'offered' || hook.state === 'other-app')
    if (automatic.length) await changeOff(paths, off => { for (const hook of automatic) off.delete(hook.key) })
    if (copied.length) await changeSaved(paths, hooks => {
      const known = new Set(hookEntries({ hooks }).map(entry => entry.id))
      for (const { event, matcher, command, hook, folder } of copied) {
        // In `hooks.json` there is no skill the command could refer to.
        const own = folder === undefined ? hook : { ...hook, command: command.replaceAll(/\$\{(?:CLAUDE_PLUGIN_ROOT|CLAUDE_SKILL_DIR)\}/g, () => folder) }
        const group = { ...(matcher ? { matcher } : {}), hooks: [own] }, id = hookEntries({ hooks: { [event]: [group] } })[0]?.id
        if (id === undefined || known.has(id)) continue
        known.add(id)
        hooks[event] = [...(hooks[event] ?? []), group]
      }
    })
  })
}

/** Turn a hook off. One the user added leaves `hooks.json`; one that runs by itself is remembered as off. */
export function removeHook(id: string, paths: HookPaths): Promise<void> {
  return inOrder(async () => {
    const offered = found(paths), saved = hookEntries(await readObject(hooksFile(paths.home))).find(entry => entry.id === id)
    const target = saved ?? offered.find(hook => hook.id === id && hook.state === 'on')
    if (!target) throw new Error('That hook is not in Xerxes any more. Refresh the list.')
    const same = hookKey(target.event, target.command), running = offered.filter(hook => hook.state === 'on' && (hook.id === id || (saved && hookKey(hook.event, hook.command) === same)))
    if (running.length) await changeOff(paths, off => { for (const hook of running) off.add(hook.key) })
    if (saved) await changeSaved(paths, hooks => {
      for (const [event, groups] of Object.entries(hooks)) {
        hooks[event] = groups.flatMap(group => {
          if (!isRecord(group) || !Array.isArray(group.hooks)) return [group]
          const kept = group.hooks.filter(hook => !hookEntries({ hooks: { [event]: [{ ...group, hooks: [hook] }] } }).some(entry => entry.id === id))
          return kept.length ? [{ ...group, hooks: kept }] : []
        })
      }
    })
  })
}
