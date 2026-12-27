// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, mkdtemp, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { ALL_FILES_BOUNDARY, applyRunMode, changePrivateFolders, HYBRID_BOUNDARY, readRunMode, runModeTiers, runtimeSettingsFile, type RunModeProfile } from '../src/daemon/runMode.js'

const bonsai: RunModeProfile = { name: 'bonsai-local', model: 'ternary-bonsai-2-27b', base_url: 'http://127.0.0.1:11581/v1', data_trust: 'local' }
const claude: RunModeProfile = { name: 'claude-code', model: 'claude-code/opus', base_url: 'claude-code://local' }
const openrouter: RunModeProfile = { name: 'openrouter', model: 'deepseek/deepseek-v4.1-flash', base_url: 'https://openrouter.ai/api/v1' }
const hybridRuntime = { data_boundary: 'hybrid', boundary: { ...HYBRID_BOUNDARY } }

const profiles = new Map([bonsai, claude, openrouter].map(profile => [profile.name, profile]))

function read(saved: Record<string, unknown>, worker: RunModeProfile | undefined, loaded: Record<string, unknown> = saved, env: Record<string, string> = {}) {
  return readRunMode({ saved, loaded, env, worker, profile: name => profiles.get(name) })
}

test('the mode follows the main profile, fully local mode and the Hybrid boundary', () => {
  expect(read({}, undefined).mode).toBeNull()
  expect(read({ local_only: true }, bonsai)).toMatchObject({ mode: 'private', localOnly: true, worker: { profile: 'bonsai-local', local: true } })
  expect(read(hybridRuntime, claude)).toMatchObject({ mode: 'hybrid', worker: { profile: 'claude-code', local: false } })
  expect(read({}, openrouter)).toMatchObject({ mode: 'cloud', worker: { local: false } })
  expect(read(hybridRuntime, claude)).toMatchObject({ lead: 'cloud', advisor: null })
  // Bonsai leading with a cloud advisor is Hybrid led locally; the advisor's own model wins over its profile's.
  expect(read({ advisor: { profile: 'claude-code' } }, bonsai)).toMatchObject({ mode: 'hybrid', lead: 'local', advisor: { profile: 'claude-code', model: 'claude-code/opus' }, worker: { profile: 'bonsai-local', local: true } })
  expect(read({ advisor: { profile: 'openrouter', model: 'x/y' } }, bonsai).advisor).toEqual({ profile: 'openrouter', model: 'x/y' })
  // A local advisor, a missing one, or Bonsai alone without fully local mode is no mode: the person picks again.
  expect(read({ advisor: { profile: 'bonsai-local' } }, bonsai).mode).toBeNull()
  expect(read({ advisor: { profile: 'gone' } }, bonsai).mode).toBeNull()
  expect(read({}, bonsai).mode).toBeNull()
  // Fully local mode wins: Private never has an advisor.
  expect(read({ local_only: true, advisor: { profile: 'claude-code' } }, bonsai)).toMatchObject({ mode: 'private', lead: null, advisor: null })
  // The advisor is read at start, so naming one needs a restart.
  expect(read({ advisor: { profile: 'claude-code' } }, bonsai, {}).restartPending).toBe(true)
})

test('a saved change the daemon has not started with is reported as needing a restart', () => {
  expect(read({ local_only: true }, bonsai, {}).restartPending).toBe(true)
  expect(read(hybridRuntime, claude, {}).restartPending).toBe(true)
  expect(read(hybridRuntime, claude, hybridRuntime).restartPending).toBe(false)
  expect(read({ escalation: { max_usd: 3 } }, bonsai, {}).restartPending).toBe(false)
  expect(read({}, bonsai, {}, { XERXES_LOCAL_ONLY: '1' })).toMatchObject({ mode: 'private', lockedBy: ['XERXES_LOCAL_ONLY'] })
  expect(read({}, claude, {}, { XERXES_DATA_BOUNDARY: 'hybrid' })).toMatchObject({ mode: 'hybrid', lockedBy: ['XERXES_DATA_BOUNDARY'] })
})

test('a mode change writes only its own settings and keeps the rest', () => {
  const saved = { model_card: 'x', advisor: { profile: 'claude-code', model: 'claude-code/opus', max_calls: 3 }, escalation: { mode: 'on' }, boundary: { output_dir: 'results' } }
  // The advisor is no longer part of a mode: its profile goes, its other limits stay.
  expect(applyRunMode(saved, 'private')).toEqual({ model_card: 'x', advisor: { max_calls: 3 }, escalation: { mode: 'on' }, boundary: { output_dir: 'results' }, local_only: true })
  const hybrid = applyRunMode({ ...saved, local_only: true }, 'hybrid')
  expect(hybrid).toEqual({
    model_card: 'x', advisor: { max_calls: 3 }, escalation: { mode: 'on' },
    data_boundary: 'hybrid', boundary: { read_only_inputs: false, output_dir: 'results', summary_max_bytes: 3000, commands: 'hide', cloud_results: 'summary', approve_outbound: 'off' },
  })
  // Leaving Hybrid takes its boundary off; a boundary someone set in another mode is left alone.
  expect(applyRunMode(hybrid, 'cloud')).toEqual({ model_card: 'x', advisor: { max_calls: 3 }, escalation: { mode: 'on' } })
  expect(applyRunMode({ data_boundary: 'private' }, 'cloud')).toEqual({ data_boundary: 'private' })
  expect(applyRunMode({ advisor: { profile: 'claude-code' } }, 'cloud')).toEqual({})
  // Hybrid led locally names the advisor, keeps its limits, and takes the cloud lead's boundary off.
  const local = applyRunMode(hybrid, 'hybrid', { lead: 'local', advisor: { profile: 'claude-code', model: 'claude-code/opus' } })
  expect(local).toEqual({ model_card: 'x', advisor: { max_calls: 3, profile: 'claude-code', model: 'claude-code/opus' }, escalation: { mode: 'on' } })
  expect(() => applyRunMode({}, 'hybrid', { lead: 'local' })).toThrow('needs a cloud advisor')
  // Leaving it clears the advisor again.
  expect(applyRunMode(local, 'private')).toEqual({ model_card: 'x', advisor: { max_calls: 3 }, escalation: { mode: 'on' }, local_only: true })
})

test('each mode places subagents: Bonsai answering directly for light and balanced work, smart on the lead in Hybrid', () => {
  const fast = { model: 'ternary-bonsai-2-27b', provider_profile: 'bonsai-local', reasoning_effort: 'off' }
  expect(runModeTiers('hybrid', bonsai, claude)).toEqual({ default: 'balanced', light: fast, balanced: fast, smart: { model: 'claude-code/opus', provider_profile: 'claude-code' } })
  // Where the cloud model works on files itself, only the light tier stays here.
  const cloud = { model: 'claude-code/opus', provider_profile: 'claude-code' }
  expect(runModeTiers('hybrid', bonsai, claude, true)).toEqual({ default: 'inherit', light: { model: 'ternary-bonsai-2-27b', provider_profile: 'bonsai-local' }, balanced: cloud, smart: cloud })
  expect(runModeTiers('private', bonsai, bonsai)).toEqual({ default: 'balanced', light: fast, balanced: fast, smart: { model: 'ternary-bonsai-2-27b', provider_profile: 'bonsai-local' } })
  expect(runModeTiers('cloud', undefined, claude)).toEqual({})
  expect(() => runModeTiers('hybrid', undefined, claude)).toThrow('hybrid needs local-model set up on this machine')
})

test('the settings file keeps other sections, starts empty when missing and is owner-only', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-run-mode-'))
  try {
    const path = join(dir, 'daemon', 'config.json')
    const missing = runtimeSettingsFile(path)
    expect(missing.read()).toEqual({})
    missing.write({ local_only: true })
    expect(JSON.parse(await readFile(path, 'utf8'))).toEqual({ runtime: { local_only: true } })
    expect((await stat(path)).mode & 0o777).toBe(0o600)

    await writeFile(path, JSON.stringify({ control: { websocket_port: 1 }, runtime: { model: 'm', local_only: true } }))
    const file = runtimeSettingsFile(path)
    file.write(applyRunMode(file.read(), 'cloud'))
    expect(JSON.parse(await readFile(path, 'utf8'))).toEqual({ control: { websocket_port: 1 }, runtime: { model: 'm' } })

    await writeFile(path, '[1]')
    expect(() => runtimeSettingsFile(path).read()).toThrow('must be a JSON object')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('Hybrid privacy: how long a yes lasts, and what a cloud lead gets back, are saved and kept', () => {
  expect(read({}, bonsai).privacy).toEqual({ askScope: 'request', cloudResults: 'summary', allFiles: false, askSensitive: true })
  // Led locally: the ask scope goes in the escalation settings and survives a change of mode.
  const local = applyRunMode({}, 'hybrid', { lead: 'local', advisor: { profile: 'claude-code', model: 'claude-code/opus' } }, { askScope: 'task' })
  expect(local.escalation).toEqual({ ask_scope: 'task' })
  expect(read(local, bonsai).privacy.askScope).toBe('task')
  expect(applyRunMode(local, 'private').escalation).toEqual({ ask_scope: 'task' })
  // The advisor's gate reads it at start, so a change needs a restart.
  expect(read(local, bonsai, {}).restartPending).toBe(true)
  // Led from the cloud: the stricter choice is saved in Hybrid's boundary and kept when Hybrid is applied again.
  const strict = applyRunMode({}, 'hybrid', { lead: 'cloud' }, { cloudResults: 'withhold' })
  expect((strict.boundary as Record<string, unknown>).cloud_results).toBe('withhold')
  expect(read(strict, claude).privacy.cloudResults).toBe('withhold')
  expect((applyRunMode(strict, 'hybrid').boundary as Record<string, unknown>).cloud_results).toBe('withhold')
  expect((applyRunMode(strict, 'hybrid', { lead: 'cloud' }, { cloudResults: 'summary' }).boundary as Record<string, unknown>).cloud_results).toBe('summary')
})

test('Hybrid that kept every file private keeps doing so until the person chooses otherwise, and across modes', () => {
  const old = { data_boundary: 'hybrid', boundary: { ...ALL_FILES_BOUNDARY } }
  expect(read(old, claude).privacy.allFiles).toBe(true)
  const again = applyRunMode(old, 'hybrid')
  expect(again.boundary).toMatchObject({ private_paths: ['**'] }); expect((again.boundary as Record<string, unknown>).commands).toBeUndefined()
  // Through Cloud and back it is still there.
  const back = applyRunMode(applyRunMode(old, 'cloud'), 'hybrid')
  expect(back.boundary).toMatchObject({ private_paths: ['**'] }); expect(read(back, claude).privacy.allFiles).toBe(true)
  // Whether it asks about sensitive files is kept through the other modes too.
  const quiet = applyRunMode({}, 'hybrid', { lead: 'cloud' }, { askSensitive: false }), returned = applyRunMode(applyRunMode(quiet, 'cloud'), 'hybrid')
  expect(quiet.sensitive_files).toBe('allow'); expect(read(returned, bonsai).privacy.askSensitive).toBe(false); expect(applyRunMode(returned, 'hybrid', { lead: 'cloud' }, { askSensitive: true })).not.toHaveProperty('sensitive_files')
  const open = applyRunMode(back, 'hybrid', { lead: 'cloud' }, { allFiles: false })
  expect(open.boundary).toMatchObject({ commands: 'hide' }); expect((open.boundary as Record<string, unknown>).private_paths).toBeUndefined()
  expect(open.private_all_files).toBeUndefined(); expect(read(open, claude).privacy.allFiles).toBe(false)
})

test('private folders are full paths of real folders inside the home folder, and stay through every mode', async () => {
  const home = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-private-')))
  try {
    await mkdir(join(home, 'Clients', 'Acme'), { recursive: true }); await writeFile(join(home, 'note.txt'), 'x')
    const clients = join(home, 'Clients'), acme = join(clients, 'Acme')
    expect(changePrivateFolders({}, [clients], [], home)).toEqual([clients])
    // The inner folder stays on the list, so opening the outer one again does not open it.
    const both = changePrivateFolders({ private_folders: [acme] }, [clients], [], home)
    expect(both).toEqual([clients, acme]); expect(changePrivateFolders({ private_folders: both }, [], [clients], home)).toEqual([acme])
    for (const [folder, why] of [[join(home, 'gone'), 'no such folder'], [join(home, 'note.txt'), 'no such folder'], [home, 'inside your home folder'], ['/', 'inside your home folder'], ['Clients', 'full path']] as const) {
      expect(() => changePrivateFolders({}, [folder], [], home)).toThrow(why)
    }
    const saved = { private_folders: [clients] }
    for (const mode of ['private', 'hybrid', 'cloud'] as const) expect(applyRunMode(saved, mode).private_folders).toEqual([clients])
    expect(read(saved, claude)).toMatchObject({ mode: 'cloud', privateFolders: [clients], restartPending: false })
  } finally { await rm(home, { recursive: true, force: true }) }
})
