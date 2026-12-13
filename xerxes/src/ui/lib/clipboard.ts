// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { execFile, spawn } from 'node:child_process'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)
const CLIPBOARD_MAX_BUFFER = 4 * 1024 * 1024
const PS_GET_ARGS = ['-NoProfile', '-NonInteractive', '-Command', 'Get-Clipboard -Raw'] as const
const PS_BASE_ARGS = ['-NoProfile', '-NonInteractive'] as const

type ClipboardRun = typeof execFileAsync
type WriteCmd = { args: readonly string[]; cmd: string; stdin: boolean }

export function isUsableClipboardText(text: null | string): text is string {
  if (!text || !/[^\s]/.test(text) || text.includes('\u0000')) return false
  let suspicious = 0
  for (const ch of text) {
    const code = ch.charCodeAt(0)
    if ((code < 0x20 && ch !== '\n' && ch !== '\r' && ch !== '\t') || ch === '\ufffd') suspicious += 1
  }
  return suspicious <= Math.max(2, Math.floor(text.length * 0.02))
}

function readClipboardCommands(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): Array<{ args: readonly string[]; cmd: string }> {
  if (platform === 'darwin') return [{ cmd: 'pbpaste', args: [] }]
  if (platform === 'win32') return [{ cmd: 'powershell', args: PS_GET_ARGS }]
  return [
    ...(env.WSL_INTEROP || env.WSL_DISTRO_NAME ? [{ cmd: 'powershell.exe', args: PS_GET_ARGS }] : []),
    ...(env.WAYLAND_DISPLAY ? [{ cmd: 'wl-paste', args: ['--type', 'text'] }] : []),
    { cmd: 'xclip', args: ['-selection', 'clipboard', '-out'] },
  ]
}

export async function readClipboardText(
  platform: NodeJS.Platform = process.platform,
  run: ClipboardRun = execFileAsync,
  env: NodeJS.ProcessEnv = process.env,
): Promise<string | null> {
  for (const a of readClipboardCommands(platform, env)) {
    try {
      const res = await run(a.cmd, [...a.args], { encoding: 'utf8', maxBuffer: CLIPBOARD_MAX_BUFFER, windowsHide: true })
      if (typeof res.stdout === 'string') return res.stdout
    } catch { /* try next backend */ }
  }
  return null
}

function writeClipboardCommands(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): WriteCmd[] {
  if (platform === 'darwin') return [{ cmd: 'pbcopy', args: [], stdin: true }]
  if (platform === 'win32') return [{ cmd: 'powershell', args: PS_BASE_ARGS, stdin: false }]
  return [
    ...(env.WSL_INTEROP || env.WSL_DISTRO_NAME ? [{ cmd: 'powershell.exe', args: PS_BASE_ARGS, stdin: false }] : []),
    ...(env.WAYLAND_DISPLAY ? [{ cmd: 'wl-copy', args: ['--type', 'text/plain'], stdin: true }] : []),
    { cmd: 'xclip', args: ['-selection', 'clipboard', '-in'], stdin: true },
    { cmd: 'xsel', args: ['--clipboard', '--input'], stdin: true },
  ]
}

export async function writeClipboardText(
  text: string,
  platform: NodeJS.Platform = process.platform,
  start: typeof spawn = spawn,
  env: NodeJS.ProcessEnv = process.env,
): Promise<boolean> {
  for (const entry of writeClipboardCommands(platform, env)) {
    try {
      const ok = await new Promise<boolean>(resolve => {
        const args = entry.stdin
          ? [...entry.args]
          : [...entry.args, '-Command', `Set-Clipboard -Value ([System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('${Buffer.from(text, 'utf8').toString('base64')}')))`]
        const child = start(entry.cmd, args, { stdio: [entry.stdin ? 'pipe' : 'ignore', 'ignore', 'ignore'], windowsHide: true })
        child.once('error', () => resolve(false))
        child.once('close', (code: number | null) => resolve(code === 0))
        if (entry.stdin) child.stdin?.end(text)
      })
      if (ok) return true
    } catch { /* try next backend */ }
  }
  return false
}
