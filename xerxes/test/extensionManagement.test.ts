// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { installLocalSkill } from '../src/extensions/localSkillInstall.js'
import { ManagedPlugins } from '../src/extensions/managedPlugins.js'
import { SlashPluginRegistry } from '../src/extensions/slashPlugins.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const exec = (tools: ToolRegistry, name: string, args: JsonObject = { args: [] }, signal?: AbortSignal) =>
  tools.execute({ id: '1', type: 'function', function: { name, arguments: args } }, { metadata: {} }, signal)

test('installed native tool modules execute, disable immediately, and retain settings across restart', () => withTempDir(async root => {
  const p = join(root, 'fixture.ts'), manifest = join(root, 'settings.json')
  await writeFile(p, `export function register(registry) { registry.registerTool('fixture_echo', (...args) => args.join(' '), {name: 'fixture'}); }`)
  const mgr = new ManagedPlugins(manifest)
  await mgr.change('install', p)
  const tools = new ToolRegistry()
  mgr.registerTools(tools)
  expect(await exec(tools, 'plugin_fixture_echo', { args: ['hello', 'world'] })).toBe('hello world')
  await mgr.change('disable', 'fixture')
  await expect(exec(tools, 'plugin_fixture_echo', { args: ['hello', 'world'] })).rejects.toThrow('not registered')
  expect(tools.definitions().map(d => d.function.name)).not.toContain('plugin_fixture_echo')
  const restarted = new ManagedPlugins(manifest)
  await restarted.load()
  expect(restarted.inventory()[0]).toMatchObject({ name: 'fixture', enabled: false })
  await restarted.change('enable', 'fixture')
  const fresh = new ToolRegistry()
  restarted.registerTools(fresh)
  expect(await exec(fresh, 'plugin_fixture_echo', { args: ['hello', 'world'] })).toBe('hello world')
  await expect(restarted.change('install', p)).rejects.toThrow('already installed')
}, 'managed-plugins-'))

test('plugin registration errors are actionable and do not persist a successful install', () => withTempDir(async root => {
  const p = join(root, 'bad.ts'), manifest = join(root, 'settings.json')
  await writeFile(p, `export function register(registry) { registry.registerHook('before', () => {}, {name: 'bad'}); }`)
  const mgr = new ManagedPlugins(manifest)
  await expect(mgr.change('install', p)).rejects.toThrow('embedding host')
  expect(mgr.inventory()).toEqual([])
  expect(await Bun.file(manifest).exists()).toBe(false)
}, 'managed-plugins-invalid-'))

test('local skill installation preserves resources and rejects overwrites and symlinks', () => withTempDir(async root => {
  const src = join(root, 'source')
  await mkdir(join(src, 'references'), { recursive: true })
  await writeFile(join(src, 'SKILL.md'), '---\nname: fixture\ndescription: Fixture guide\n---\nRead references/guide.md.')
  await writeFile(join(src, 'references/guide.md'), 'Detailed instructions.')
  const installed = await installLocalSkill(src, join(root, 'skills'), [])
  expect(await readFile(join(installed, 'references/guide.md'), 'utf8')).toBe('Detailed instructions.')
  await expect(installLocalSkill(src, join(root, 'skills'), [])).rejects.toThrow('already installed')
  await symlink(join(src, 'references/guide.md'), join(src, 'linked'))
  await expect(installLocalSkill(src, join(root, 'other-skills'), [])).rejects.toThrow('symlink')
  expect(await Bun.file(join(root, 'other-skills/fixture/SKILL.md')).exists()).toBe(false)
}, 'local-skill-install-'))

test('plugin mutations serialize across managers and repeated loads do not duplicate modules', () => withTempDir(async root => {
  const manifest = join(root, 'plugins.json'), first = new ManagedPlugins(manifest), second = new ManagedPlugins(manifest)
  for (const n of ['one', 'two']) await writeFile(join(root, `${n}.ts`), `export function register(r) { r.registerTool('${n}', () => '${n}', {name: '${n}'}); }`)
  await Promise.all([first.change('install', join(root, 'one.ts')), second.change('install', join(root, 'two.ts'))])
  await first.load(); await first.load()
  expect(first.inventory().map(i => i.name).sort()).toEqual(['one', 'two'])
  const tools = new ToolRegistry()
  first.registerTools(tools)
  await second.change('disable', 'one')
  await expect(exec(tools, 'plugin_one')).rejects.toThrow('disabled')
  await first.load()
  expect(first.inventory().find(i => i.name === 'one')?.enabled).toBe(false)
  await writeFile(join(root, 'one.ts'), `export function register(r) { r.registerTool('one', () => 'changed', {name: 'one'}); }`)
  await expect(first.change('enable', 'one')).resolves.toContain('current code')
  expect(await exec(tools, 'plugin_one')).toBe('changed')
}, 'managed-plugin-race-'))

test('structured plugin tools reach the model with their own schema and receive the turn signal', () => withTempDir(async root => {
  const p = join(root, 'weather.ts')
  await writeFile(p, `export function register(r) {
    r.registerPlugin({ name: 'weather', description: 'Weather helpers' })
    r.registerTool('forecast', { description: 'Forecast for a city', parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] }, execute: (i, ctx) => ({ city: i.city, aborted: ctx.signal?.aborted ?? null }) }, undefined, 'weather')
    r.registerTool('legacy', (...args) => args.length, undefined, 'weather')
  }`)
  const mgr = new ManagedPlugins(join(root, 'plugins.json'))
  await mgr.change('install', p)
  const tools = new ToolRegistry()
  mgr.registerTools(tools)
  const defs = Object.fromEntries(tools.definitions().map(d => [d.function.name, d.function]))
  expect(defs.plugin_forecast?.description).toContain('Forecast for a city')
  expect(defs.plugin_forecast?.parameters).toEqual({ type: 'object', properties: { city: { type: 'string' } }, required: ['city'] })
  expect(defs.plugin_legacy?.description).toContain('Weather helpers')
  expect(defs.plugin_legacy?.parameters).toMatchObject({ required: ['args'] })
  expect(JSON.parse(await exec(tools, 'plugin_forecast', { city: 'Paris' }, new AbortController().signal))).toEqual({ city: 'Paris', aborted: false })
  expect(mgr.inventory()[0]?.toolDescriptions).toEqual({ forecast: 'Forecast for a city' })
  await writeFile(join(root, 'bad.ts'), `export function register(r) { r.registerTool('broken', { description: 'x', parameters: { type: 'array' }, execute: () => 1 }, { name: 'bad' }) }`)
  await expect(mgr.change('install', join(root, 'bad.ts'))).rejects.toThrow('type "object"')
}, 'managed-plugin-schema-'))

test('reload runs edited code, including edited helpers, and a failed reload keeps the working version', () => withTempDir(async root => {
  const p = join(root, 'index.ts'), helper = join(root, 'helper.ts')
  await writeFile(helper, `export const word = 'first'`)
  await writeFile(p, `import { word } from './helper.ts'\nexport function register(r) { r.registerTool('word', () => word, {name: 'words'}); }`)
  const mgr = new ManagedPlugins(join(root, 'plugins.json')), tools = new ToolRegistry()
  await mgr.change('install', p)
  mgr.registerTools(tools)
  expect(await exec(tools, 'plugin_word')).toBe('first')
  await writeFile(helper, `export const word = 'second'`)
  await mgr.load()
  expect(mgr.inventory()[0]?.stale).toBeFalsy()
  await writeFile(p, `import { word } from './helper.ts'\nexport function register(r) { r.registerTool('word', () => word + '!', {name: 'words'}); }`)
  await mgr.load()
  expect(mgr.inventory()[0]?.stale).toBe(true)
  await expect(mgr.change('reload', 'words')).resolves.toContain('Reloaded')
  expect(await exec(tools, 'plugin_word')).toBe('second!')
  await writeFile(p, `throw new Error('syntax trouble')`)
  await expect(mgr.change('reload', 'words')).rejects.toThrow('syntax trouble')
  expect(await exec(tools, 'plugin_word')).toBe('second!')
  expect(mgr.inventory()[0]).toMatchObject({ name: 'words', enabled: true })
}, 'managed-plugin-reload-'))

test('uninstall removes the manifest entry and refuses live calls but leaves the module file', () => withTempDir(async root => {
  const p = join(root, 'gone.ts'), manifest = join(root, 'plugins.json')
  await writeFile(p, `export function register(r) { r.registerTool('gone', () => 'here', {name: 'gone'}); }`)
  const mgr = new ManagedPlugins(manifest), tools = new ToolRegistry()
  await mgr.change('install', p)
  mgr.registerTools(tools)
  await expect(mgr.change('uninstall', 'gone')).resolves.toContain('Uninstalled')
  await expect(exec(tools, 'plugin_gone')).rejects.toThrow('not registered')
  expect(tools.definitions().map(d => d.function.name)).not.toContain('plugin_gone')
  expect(mgr.inventory()).toEqual([])
  expect(JSON.parse(await readFile(manifest, 'utf8'))).toEqual([])
  expect(await Bun.file(p).exists()).toBe(true)
  await expect(mgr.change('uninstall', 'gone')).rejects.toThrow('not found')
  await expect(mgr.change('install', p)).resolves.toContain('Installed')
}, 'managed-plugin-uninstall-'))

test('managed plugins publish their slash commands with arguments and withdraw them when disabled', () => withTempDir(async root => {
  const p = join(root, 'cmd.ts')
  await writeFile(p, `export function register(r) { r.registerCommand('xshout', (args, ctx) => args.toUpperCase() + ' @' + ctx.cwd, { description: 'Shout' }, { name: 'shout' }) }`)
  const mgr = new ManagedPlugins(join(root, 'plugins.json')), reg = new SlashPluginRegistry()
  await mgr.change('install', p)
  expect(mgr.syncCommands(reg)).toEqual([])
  const cmd = reg.resolve('/xshout hi there')
  expect(cmd?.command.description).toBe('Shout')
  expect(await cmd?.handler('hi there', { cwd: '/w' })).toBe('HI THERE @/w')
  expect(mgr.inventory()[0]?.commands).toEqual(['xshout'])
  await mgr.change('disable', 'shout')
  await expect(cmd?.handler('x', {})).rejects.toThrow('disabled')
  mgr.syncCommands(reg)
  expect(reg.resolve('/xshout')).toBeUndefined()
  await writeFile(join(root, 'clash.ts'), `export function register(r) { r.registerCommand('help', () => 'x', {}, { name: 'clash' }) }`)
  await expect(mgr.change('install', join(root, 'clash.ts'))).rejects.toThrow('built-in')
}, 'managed-plugin-commands-'))

test('managed plugin manifests reject relative paths and duplicate entries', () => withTempDir(async root => {
  const manifest = join(root, 'plugins.json')
  await writeFile(manifest, JSON.stringify([{ path: './relative.ts', enabled: false, names: ['one'] }]))
  await expect(new ManagedPlugins(manifest).load()).rejects.toThrow('Invalid managed plugin entry')
  const entry = { path: join(root, 'one.ts'), enabled: false, names: ['one'] }
  await writeFile(manifest, JSON.stringify([entry, entry]))
  await expect(new ManagedPlugins(manifest).load()).rejects.toThrow('Duplicate')
}, 'managed-plugin-manifest-'))

test('concurrent skill installation never replaces an existing destination', () => withTempDir(async root => {
  const src = join(root, 'source'), target = join(root, 'skills')
  await mkdir(src)
  await writeFile(join(src, 'SKILL.md'), '---\nname: fixture\ndescription: Guide\n---\nRead this guide.')
  const res = await Promise.allSettled([installLocalSkill(src, target, []), installLocalSkill(src, target, [])])
  expect(res.filter(r => r.status === 'fulfilled')).toHaveLength(1)
  expect(res.filter(r => r.status === 'rejected')).toHaveLength(1)
  const existing = join(root, 'other/fixture')
  await mkdir(existing, { recursive: true })
  await expect(installLocalSkill(src, join(root, 'other'), [])).rejects.toThrow('already installed')
  expect(await Bun.file(join(existing, 'SKILL.md')).exists()).toBe(false)
}, 'skill-install-race-'))

test('broken enabled modules can still be disabled without reading their edited or missing source', () => withTempDir(async root => {
  for (const failure of ['edited', 'missing']) {
    const p = join(root, `${failure}.ts`), manifest = join(root, `${failure}.json`)
    await writeFile(p, `export function register(r) { r.registerTool('${failure}', () => 'ok', {name: '${failure}'}); }`)
    const mgr = new ManagedPlugins(manifest)
    await mgr.change('install', p)
    if (failure === 'edited') await writeFile(p, 'invalid module contents')
    else await rm(p)
    await expect(mgr.change('disable', failure)).resolves.toContain('Disabled')
    expect(mgr.inventory()[0]?.enabled).toBe(false)
    const restarted = new ManagedPlugins(manifest)
    await expect(restarted.load()).resolves.toBeUndefined()
    expect(restarted.inventory()[0]?.enabled).toBe(false)
  }
}, 'managed-plugin-recovery-'))

test('a missing, broken or renamed enabled module does not stop startup and leaves the manifest untouched', () => withTempDir(async root => {
  const manifest = join(root, 'plugins.json'), good = join(root, 'good.ts'), broken = join(root, 'broken.ts'), renamed = join(root, 'renamed.ts')
  await Promise.all([
    writeFile(good, `export function register(r) { r.registerTool('good', () => 'good', {name: 'good'}); }`),
    writeFile(broken, `throw new Error('import exploded')`),
    writeFile(renamed, `export function register(r) { r.registerTool('other', () => 'x', {name: 'other'}); }`),
  ])
  const entries = [
    { path: join(root, 'gone.ts'), enabled: true, names: ['gone'] },
    { path: broken, enabled: true, names: ['broken'] },
    { path: renamed, enabled: true, names: ['renamed'] },
    { path: good, enabled: true, names: ['good'] },
  ]
  await writeFile(manifest, JSON.stringify(entries))
  const mgr = new ManagedPlugins(manifest)
  await expect(mgr.load()).resolves.toBeUndefined()
  const inv = mgr.inventory()
  expect(inv.find(i => i.name === 'good')?.enabled).toBe(true)
  for (const name of ['gone', 'broken', 'renamed']) {
    const e = inv.find(i => i.name === name)
    expect(e?.enabled).toBe(false)
    expect(e?.loadError).toBeTruthy()
  }
  const tools = new ToolRegistry()
  mgr.registerTools(tools)
  expect(await exec(tools, 'plugin_good')).toBe('good')
  expect(JSON.parse(await readFile(manifest, 'utf8'))).toEqual(entries)
  await expect(mgr.change('disable', 'good')).resolves.toContain('Disabled')
  expect(JSON.parse(await readFile(manifest, 'utf8')).find((i: { names: string[] }) => i.names[0] === 'gone').enabled).toBe(true)
  await expect(mgr.change('disable', 'gone')).resolves.toContain('Disabled')
  await writeFile(join(root, 'gone.ts'), `export function register(r) { r.registerTool('gone', () => 'back', {name: 'gone'}); }`)
  await expect(mgr.change('enable', 'gone')).resolves.toContain('Enabled')
  expect(mgr.inventory().find(i => i.name === 'gone')).toMatchObject({ enabled: true })
}, 'managed-plugin-startup-'))
