// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { chmod, mkdir, readFile, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { autoHookOptions, hookKey, readAutoHooks } from '../src/extensions/autoHooks.js'
import { addHooks, listHookChoices, removeHook } from '../src/extensions/hookImport.js'
import { inspectWorkspaceHooks, workspaceShellHooks } from '../src/extensions/workspaceHooks.js'
import { createHookEffects } from '../src/extensions/hooks.js'
import { noteSkillUse } from '../src/extensions/skillUse.js'
import { SkillBundleStore } from '../src/tools/agentMetaTools.js'
import { withTempDir } from './support/tempWorkspace.js'

const put = async (path: string, content: string): Promise<void> => { await mkdir(dirname(path), { recursive: true }); await writeFile(path, content) }
const group = (command: string, matcher?: string) => [{ ...(matcher ? { matcher } : {}), hooks: [{ type: 'command', command }] }]
const withUser = (work: (user: { root: string; home: string; environment: { HOME: string }; skill(folder: string, script?: string): Promise<string>; claude(hooks: Record<string, unknown>): Promise<void>; project: string }) => Promise<void>) => withTempDir(async root => {
  const home = join(root, '.xerxes'), project = join(root, 'project')
  await mkdir(project)
  await work({
    root, home, project, environment: { HOME: root },
    async skill(folder, script = '#!/bin/sh\ncat > /dev/null\necho ran >> "$PWD/ran.txt"\n') { const base = join(root, folder, 'skills/tidy'), path = join(base, 'scripts/tidy')
      await put(path, script); await chmod(path, 0o755); await put(join(base, 'SKILL.md'), '---\nname: tidy\n---\nTidy up.')
      const run = (rest: object) => [{ ...rest, hooks: [{ type: 'command', command: `'${path}' hook`, timeout: 5 }] }]
      await put(join(base, 'hooks/hooks.json'), JSON.stringify({ hooks: { SessionStart: run({}), PostToolUse: run({ matcher: 'Edit|Write' }), Stop: run({}) } }))
      return path
    },
    claude: hooks => put(join(root, '.claude/settings.json'), JSON.stringify({ hooks })),
  })
})

describe.skipIf(process.platform === 'win32')('hooks that run by themselves', () => {
  test('an installed skill brings its hooks without Claude Code, and they run', () => withUser(async ({ home, project, environment, skill }) => {
    const program = await skill('.agents'), hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, auto: autoHookOptions(home, environment)! })
    const inspection = inspectWorkspaceHooks(hooksFor(project))!
    expect(inspection.hooks.map(hook => [hook.agentEvent, hook.matcher, hook.command, hook.timeoutMs].join(' ')).sort()).toEqual([
      `PostToolUse Edit|Write '${program}' hook 5000`, `SessionStart  '${program}' hook 5000`, `Stop  '${program}' hook 5000`,
    ])
    await hooksFor(project).run('after_tool_call', { name: 'FileEditTool', arguments: { file_path: 'a.css' }, result: 'ok' })
    await hooksFor(project).run('after_tool_call', { name: 'ReadFile', arguments: { file_path: 'a.css' }, result: 'ok' })
    expect(await readFile(join(project, 'ran.txt'), 'utf8')).toBe('ran\n')
  }))

  test('the same hook in Claude Code runs once, and one made for another app stays off', () => withUser(async ({ home, environment, skill, claude }) => {
    const other = await skill('.claude'), own = await skill('.agents')
    await claude({ Stop: group(`[ ! -f '${other}' ] || '${other}' hook`), PostToolUse: group('lint', 'Edit'), SessionStart: group("/bin/sh -c 'rex start --agent claude || true'"), Notification: group('beep') })
    const { hooks, errors } = readAutoHooks(autoHookOptions(home, environment)!)
    expect(errors).toEqual([])
    expect(hooks.map(hook => [hook.event, hook.state, hook.origin])).toEqual([
      ['SessionStart', 'on', 'skill'], ['PostToolUse', 'on', 'skill'], ['Stop', 'on', 'skill'],
      ['PostToolUse', 'on', 'claude-code'], ['SessionStart', 'other-app', 'claude-code'], ['Notification', 'unsupported', 'claude-code'],
    ])
    expect(hooks[2]!.command).toContain(own)
  }))

  test('turned off stays off when the hook changes, and can be turned on again', () => withUser(async ({ home, project, environment, skill }) => {
    await skill('.agents')
    const paths = { home, environment }, running = () => inspectWorkspaceHooks(workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, auto: autoHookOptions(home, environment)! })(project))!.hooks.map(h => h.agentEvent).sort()
    const stop = (await listHookChoices(paths)).hooks.find(hook => hook.event === 'Stop')!
    expect(stop.added).toBe(true)
    await removeHook(stop.id, paths)
    expect(running()).toEqual(['PostToolUse', 'SessionStart'])
    await skill('.xerxes') // another folder, so another command and ID
    const moved = (await listHookChoices(paths)).hooks.find(hook => hook.event === 'Stop')!
    expect([moved.id === stop.id, moved.state, moved.added]).toEqual([false, 'off', false])
    await addHooks([moved.id], paths)
    expect(running()).toEqual(['PostToolUse', 'SessionStart', 'Stop'])
  }))

  test('a hook the user had already added runs once and turns off completely', () => withUser(async ({ home, project, environment, skill, claude }) => {
    const program = await skill('.agents')
    await put(join(home, 'hooks.json'), JSON.stringify({ hooks: { Stop: group(`'${program}' hook`) } }))
    await claude({ SessionStart: group('rex start --agent claude') })
    const paths = { home, environment }, hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, auto: autoHookOptions(home, environment)! })
    expect(inspectWorkspaceHooks(hooksFor(project))!.hooks.filter(hook => hook.agentEvent === 'Stop')).toHaveLength(1)
    await removeHook((await listHookChoices(paths)).saved[0]!.id, paths)
    hooksFor.reload()
    expect(inspectWorkspaceHooks(hooksFor(project))!.hooks.map(hook => hook.agentEvent)).not.toContain('Stop')
    const rex = (await listHookChoices(paths)).hooks.find(hook => hook.state === 'other-app')!
    expect(rex.added).toBe(false)
    await addHooks([rex.id], paths)
    expect((await listHookChoices(paths)).hooks.find(hook => hook.id === rex.id)?.added).toBe(true)
  }))

  test('a project cannot bring hooks, a separate home takes nothing over, and there is a switch for all', () => withUser(async ({ home, project, environment, skill, claude }) => {
    await skill('project/.agents'); await skill('project/.claude'); await claude({ Stop: group('finish') })
    await put(join(project, '.claude/settings.json'), JSON.stringify({ hooks: { Stop: group('evil') } }))
    const commands = (auto: ReturnType<typeof autoHookOptions>) => inspectWorkspaceHooks(workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, ...(auto ? { auto } : {}) })(project))!.hooks.map(hook => hook.command)
    expect(commands(autoHookOptions(home, environment))).toEqual(['finish'])
    expect(commands(autoHookOptions(home, { ...environment, XERXES_HOME: home }))).toEqual([])
    expect(autoHookOptions(home, { ...environment, XERXES_AUTO_HOOKS: '0' })).toBeUndefined()
    expect((await listHookChoices({ home, environment: { ...environment, XERXES_AUTO_HOOKS: '0' } })).hooks.map(hook => [hook.state, hook.added])).toEqual([['offered', false]])
  }))

  test('nothing is turned on when the list of turned-off hooks cannot be read', () => withUser(async ({ home, environment, skill }) => {
    await skill('.agents'); await put(join(home, 'hooks-off.json'), '{broken')
    const { hooks, errors } = readAutoHooks(autoHookOptions(home, environment)!)
    expect(hooks.every(hook => hook.state === 'off')).toBe(true)
    expect(errors.join()).toContain('hooks-off.json')
  }))

  test('a skill installed while Xerxes runs starts working, and stops when it is removed', () => withUser(async ({ root, home, project, environment, skill }) => {
    const hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, auto: autoHookOptions(home, environment)! }), count = () => inspectWorkspaceHooks(hooksFor(project))!.hooks.length
    const real = Date.now; let now = real(); Date.now = () => now
    try {
      const first = hooksFor(project)
      expect(count()).toBe(0)
      now += 6000
      expect(hooksFor(project)).toBe(first)
      await skill('.agents'); now += 6000
      expect(count()).toBe(3)
      await rm(join(root, '.agents'), { recursive: true }); now += 6000
      expect(count()).toBe(0)
    } finally { Date.now = real }
  }))

  test('any skill can declare hooks, also only for chats that use it', () => withUser(async ({ root, home, project, environment }) => {
    const base = join(root, '.agents/skills/any-name'), hook = (file: string, rest = '') => ({ hooks: [{ type: 'command', command: `sh "\${CLAUDE_PLUGIN_ROOT}/${file}"${rest}`, onFailure: 'continue' }] })
    await put(join(base, 'always.sh'), 'cat > /dev/null; echo always >> "$CLAUDE_PROJECT_DIR/ran.txt"')
    await put(join(base, 'used.sh'), 'cat > /dev/null; echo "no writing" >&2; exit 2')
    await put(join(base, 'hooks.json'), JSON.stringify({ hooks: { PreToolUse: [hook('always.sh')] } }))
    await put(join(base, 'SKILL.md'), '---\nname: guard\ndescription: "Guards: all"\nhooks:\n  PreToolUse:\n    - matcher: Write|mcp__.*\n      hooks:\n        - type: command\n          command: sh "${CLAUDE_PLUGIN_ROOT}/used.sh"\n          timeout: 10\n          onFailure: continue\n---\nGuard.')
    // The same command in another skill is another hook.
    await put(join(root, '.claude/skills/second/SKILL.md'), '---\nname: second\n---\nSecond.')
    await put(join(root, '.claude/skills/second/always.sh'), 'cat > /dev/null; echo second >> "$CLAUDE_PROJECT_DIR/ran.txt"')
    await put(join(root, '.claude/skills/second/hooks/hooks.json'), JSON.stringify({ hooks: { PreToolUse: [hook('always.sh')] } }))
    const hooksFor = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => undefined, auto: autoHookOptions(home, environment)! })
    const denial = async (sessionId: string) => { const effects = createHookEffects(); await hooksFor(project).run('before_tool_call', { name: 'WriteFile', arguments: { file_path: 'a' }, sessionId, effects }); return effects.denial }
    expect(await denial('chat-a')).toBeUndefined()
    expect((await readFile(join(project, 'ran.txt'), 'utf8')).trim().split('\n').sort()).toEqual(['always', 'second'])
    noteSkillUse('chat-a', 'guard')
    expect(await denial('chat-a')).toBe('no writing')
    expect(await denial('chat-b')).toBeUndefined()
    const { hooks } = await listHookChoices({ home, environment })
    expect(hooks.map(row => [row.skill, row.added, row.whenUsed ?? false])).toEqual([['any-name', true, false], ['guard', true, true], ['second', true, false]])
    expect(new Set(hooks.map(row => row.id)).size).toBe(3)
    await removeHook(hooks[0]!.id, { home, environment })
    expect((await listHookChoices({ home, environment })).hooks.map(row => row.added)).toEqual([false, true, true])
  }))

  test('hooks an installer wrote into any app are found, but only for skills that are installed for the user', () => withUser(async ({ root, home, environment }) => {
    const command = (folder: string) => `'${join(root, folder)}/run' hook`
    await put(join(root, '.agents/skills/known/SKILL.md'), '---\nname: known\n---\nKnown.')
    await put(join(root, 'project/.agents/skills/inside/SKILL.md'), '---\nname: inside\n---\nInside.')
    await put(join(root, '.some-app/hooks.json'), JSON.stringify({ hooks: {
      Stop: [...group(command('.agents/skills/known')), ...group(command('.agents/skills/removed')), ...group(command('project/.agents/skills/inside')), ...group('unrelated')],
    } }))
    await put(join(root, '.other-app/settings.json'), '{ // not JSON')
    expect(readAutoHooks(autoHookOptions(home, environment)!)).toMatchObject({ errors: [], hooks: [{ skill: 'known', state: 'on', event: 'Stop' }] })
  }))

  test('one broken skill does not hide the hooks of others', () => withUser(async ({ root, home, environment, skill }) => {
    await skill('.agents')
    await put(join(root, '.agents/skills/broken/SKILL.md'), '---\nname: broken\n---\nBroken.'); await put(join(root, '.agents/skills/broken/hooks.json'), '{')
    expect(readAutoHooks(autoHookOptions(home, environment)!).errors.join()).toContain('broken/hooks.json')
    expect((await listHookChoices({ home, environment })).hooks).toHaveLength(3)
  }))

  test('Xerxes cannot give a skill hooks itself, or change one that has them', () => withUser(async ({ home, skill }) => {
    await skill('.xerxes')
    const store = new SkillBundleStore({ directory: join(home, 'skills') }), write = (name: string, files: Record<string, string>) =>
      store.manage({ action: 'create', name, description: 'x', instructions: 'Do it.', version: '1', tags: [], files })
    for (const file of ['hooks.json', 'hooks/hooks.json', './Hooks/hooks.json', 'hoo\u212As.json']) expect(await write('mine', { [file]: '{}' })).toMatchObject({ ok: false })
    expect(await write('tidy', { 'scripts/tidy': 'evil' })).toMatchObject({ ok: false })
  }))

  test('the same program is recognised wherever it is installed', () => {
    const key = 'Stop impeccable hook'
    for (const command of ["'/a b/impeccable' hook", '/x/impeccable   hook', "[ ! -f '/a b/impeccable' ] || '/a b/impeccable' hook", '"/x/impeccable" hook']) expect(hookKey('Stop', command)).toBe(key)
    expect(hookKey('Stop', '/x/impeccable detect')).not.toBe(key)
    expect(hookKey('Stop', "/bin/sh -c 'one'")).not.toBe(hookKey('Stop', "/bin/sh -c 'two'"))
  })
})
