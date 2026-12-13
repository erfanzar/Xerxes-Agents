// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

export type SupportedTerminal = 'cursor' | 'vscode' | 'windsurf'
export type FileOps = { copyFile: typeof copyFile; mkdir: typeof mkdir; readFile: typeof readFile; writeFile: typeof writeFile }
export type TerminalSetupResult = { message: string; requiresRestart?: boolean; success: boolean }

type Keybinding = { args?: { text?: string }; command?: string; key?: string; when?: string }
type SetupOptions = { env?: NodeJS.ProcessEnv; fileOps?: Partial<FileOps>; homeDir?: string; platform?: NodeJS.Platform }

const DEFAULT_FILE_OPS: FileOps = { copyFile, mkdir, readFile, writeFile }
const CMD = 'workbench.action.terminal.sendSequence'
const TERMINAL_META: Record<SupportedTerminal, { appName: string; label: string }> = {
  vscode: { appName: 'Code', label: 'VS Code' },
  cursor: { appName: 'Cursor', label: 'Cursor' },
  windsurf: { appName: 'Windsurf', label: 'Windsurf' },
}

const kb = (key: string, text: string, when = 'terminalFocus'): Keybinding => ({ key, command: CMD, when, args: { text } })
const MAC_COPY_BINDING = kb('cmd+c', '\u001b[99;13u', 'terminalFocus && terminalTextSelected')
const BASE_BINDINGS: Keybinding[] = [
  kb('shift+enter', '\\\r\n'), kb('ctrl+enter', '\\\r\n'), kb('cmd+enter', '\\\r\n'),
  kb('cmd+z', '\u001b[122;9u'), kb('shift+cmd+z', '\u001b[122;10u'),
]
const targetBindings = (platform: NodeJS.Platform): Keybinding[] =>
  platform === 'darwin' ? [MAC_COPY_BINDING, ...BASE_BINDINGS] : BASE_BINDINGS

export function detectVSCodeLikeTerminal(env: NodeJS.ProcessEnv = process.env): null | SupportedTerminal {
  const askpass = env['VSCODE_GIT_ASKPASS_MAIN']?.toLowerCase() ?? ''
  if (env['CURSOR_TRACE_ID'] || askpass.includes('cursor')) return 'cursor'
  if (askpass.includes('windsurf')) return 'windsurf'
  return env['TERM_PROGRAM'] === 'vscode' || env['VSCODE_GIT_IPC_HANDLE'] ? 'vscode' : null
}

export function stripJsonComments(content: string): string {
  let out = '', i = 0
  const len = content.length
  while (i < len) {
    const ch = content[i]!
    if (ch === '"') {
      let j = i + 1
      while (j < len) {
        if (content[j] === '\\') j += 2
        else if (content[j] === '"') { j++; break }
        else j++
      }
      out += content.slice(i, j); i = j; continue
    }
    if (ch === '/' && content[i + 1] === '/') { const e = content.indexOf('\n', i); i = e < 0 ? len : e; continue }
    if (ch === '/' && content[i + 1] === '*') { const e = content.indexOf('*/', i + 2); i = e < 0 ? len : e + 2; continue }
    out += ch; i++
  }
  return out.replace(/,(\s*[}\]])/g, '$1')
}

export const isRemoteShellSession = (env: NodeJS.ProcessEnv): boolean =>
  Boolean(env['SSH_CONNECTION'] || env['SSH_TTY'] || env['SSH_CLIENT'])

export function getVSCodeStyleConfigDir(
  appName: string,
  platform: NodeJS.Platform = process.platform,
  env: NodeJS.ProcessEnv = process.env,
  homeDir: string = homedir(),
): null | string {
  if (platform === 'darwin') return join(homeDir, 'Library', 'Application Support', appName, 'User')
  if (platform === 'win32') return env['APPDATA'] ? join(env['APPDATA'], appName, 'User') : null
  return join(homeDir, '.config', appName, 'User')
}

const isKeybinding = (v: unknown): v is Keybinding => typeof v === 'object' && v !== null
const sameBinding = (a: Keybinding, b: Keybinding): boolean =>
  a.key === b.key && a.command === b.command && a.when === b.when && a.args?.text === b.args?.text

function parseWhen(when: string): { forbidden: Set<string>; required: Set<string> } {
  const required = new Set<string>(), forbidden = new Set<string>()
  for (const [tok] of when.matchAll(/!?[A-Za-z_][\w.]*/g)) (tok.startsWith('!') ? forbidden.add(tok.slice(1)) : required.add(tok))
  return { forbidden, required }
}

function whensOverlap(a: string, b: string): boolean {
  if (a === b || !a || !b) return true
  const l = parseWhen(a), r = parseWhen(b)
  for (const t of l.required) if (r.forbidden.has(t)) return false
  for (const t of r.required) if (l.forbidden.has(t)) return false
  for (const t of l.required) if (r.required.has(t)) return true
  return false
}

const bindingsConflict = (existing: Keybinding, target: Keybinding): boolean =>
  existing.key === target.key && whensOverlap(existing.when ?? '', target.when ?? '') && !sameBinding(existing, target)

export async function configureTerminalKeybindings(terminal: SupportedTerminal, options?: SetupOptions): Promise<TerminalSetupResult> {
  const env = options?.env ?? process.env, platform = options?.platform ?? process.platform, homeDir = options?.homeDir ?? homedir()
  const ops: FileOps = { ...DEFAULT_FILE_OPS, ...(options?.fileOps ?? {}) }, meta = TERMINAL_META[terminal]
  if (isRemoteShellSession(env)) return { success: false, message: `${meta.label} terminal setup must be run on the local machine, not inside an SSH session.` }
  const configDir = getVSCodeStyleConfigDir(meta.appName, platform, env, homeDir)
  if (!configDir) return { success: false, message: `Could not determine ${meta.label} settings path on this platform.` }
  const keybindingsFile = join(configDir, 'keybindings.json')

  try {
    await ops.mkdir(configDir, { recursive: true })
    let keybindings: unknown[] = [], hasExistingFile = false
    try {
      const parsed: unknown = JSON.parse(stripJsonComments(await ops.readFile(keybindingsFile, 'utf8')))
      hasExistingFile = true
      if (!Array.isArray(parsed)) return { success: false, message: `${meta.label} keybindings.json is not a JSON array: ${keybindingsFile}` }
      keybindings = parsed
    } catch (error) {
      if ((error as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT') return { success: false, message: `Failed to read ${meta.label} keybindings: ${error}` }
    }
    const targets = targetBindings(platform)
    const conflicts = targets.filter(t => keybindings.some(e => isKeybinding(e) && bindingsConflict(e, t)))
    if (conflicts.length) return { success: false, message: `Existing terminal keybindings would conflict in ${keybindingsFile}: ${conflicts.map(c => c.key).join(', ')}` }
    let added = 0
    for (const target of targets.slice().reverse()) {
      if (!keybindings.some(e => isKeybinding(e) && sameBinding(e, target))) { keybindings.unshift(target); added += 1 }
    }
    if (!added) return { success: true, message: `${meta.label} terminal keybindings already configured.` }
    if (hasExistingFile) await ops.copyFile(keybindingsFile, `${keybindingsFile}.backup.${new Date().toISOString().replace(/[:.]/g, '-')}`)
    await ops.writeFile(keybindingsFile, `${JSON.stringify(keybindings, null, 2)}\n`, 'utf8')
    return { success: true, requiresRestart: true, message: `Added ${added} ${meta.label} terminal keybinding${added === 1 ? '' : 's'} in ${keybindingsFile}` }
  } catch (error) {
    return { success: false, message: `Failed to configure ${meta.label} terminal shortcuts: ${error}` }
  }
}

export async function configureDetectedTerminalKeybindings(options?: SetupOptions): Promise<TerminalSetupResult> {
  const detected = detectVSCodeLikeTerminal(options?.env ?? process.env)
  return detected
    ? configureTerminalKeybindings(detected, options)
    : { success: false, message: 'No supported IDE terminal detected. Supported: VS Code, Cursor, Windsurf.' }
}

export async function shouldPromptForTerminalSetup(options?: SetupOptions): Promise<boolean> {
  const env = options?.env ?? process.env, detected = detectVSCodeLikeTerminal(env)
  if (!detected || isRemoteShellSession(env)) return false
  const platform = options?.platform ?? process.platform, homeDir = options?.homeDir ?? homedir()
  const ops: FileOps = { ...DEFAULT_FILE_OPS, ...(options?.fileOps ?? {}) }
  const configDir = getVSCodeStyleConfigDir(TERMINAL_META[detected].appName, platform, env, homeDir)
  if (!configDir) return false
  try {
    const parsed: unknown = JSON.parse(stripJsonComments(await ops.readFile(join(configDir, 'keybindings.json'), 'utf8')))
    if (!Array.isArray(parsed)) return true
    return targetBindings(platform).some(t => !parsed.some(e => isKeybinding(e) && sameBinding(e, t)))
  } catch { return true }
}
