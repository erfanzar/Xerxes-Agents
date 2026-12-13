// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { getActiveRenderer } from '../opentui/rendererSingleton.js'

const ESC = '\x1b', BEL = '\x07', ST = `${ESC}\\`
export const OSC52_CLIPBOARD_QUERY = `${ESC}]52;c;?${BEL}`

type OscResponse = { code: number; data: string; type: 'osc' }
type OscQuerier = { flush: () => Promise<void>; send: <T>(query: { match: (r: unknown) => r is T; request: string }) => Promise<T | undefined> }

export const inTmux = (env: NodeJS.ProcessEnv = process.env): boolean =>
  Boolean(env.TMUX) || String(env.TERM ?? '').startsWith('tmux')

export function osc52Sequence(text: string, tmux = inTmux()): string {
  const seq = `${ESC}]52;c;${Buffer.from(text, 'utf8').toString('base64')}${BEL}`
  return tmux ? `${ESC}Ptmux;${seq.split(ESC).join(ESC + ESC)}${ST}` : seq
}

export function osc52Copy(text: string, writer: (sequence: string) => unknown = s => process.stdout.write(s)): boolean {
  if (!text) return false
  writer(osc52Sequence(text))
  return true
}

export const buildOsc52ClipboardQuery = (): string =>
  process.env['TMUX'] ? `${ESC}Ptmux;${OSC52_CLIPBOARD_QUERY.split(ESC).join(ESC + ESC)}${ST}`
  : process.env['STY'] ? `${ESC}P${OSC52_CLIPBOARD_QUERY}${ST}`
  : OSC52_CLIPBOARD_QUERY

export function parseOsc52ClipboardData(data: string): null | string {
  const sep = data.indexOf(';')
  if (sep === -1) return null
  const sel = data.slice(0, sep), payload = data.slice(sep + 1)
  if ((sel !== 'c' && sel !== 'p') || !payload || payload === '?') return null
  try { return Buffer.from(payload, 'base64').toString('utf8') } catch { return null }
}

export async function readOsc52Clipboard(querier: null | OscQuerier, timeoutMs = 500): Promise<null | string> {
  if (!querier) return null
  let timer: ReturnType<typeof setTimeout> | undefined
  const timeout = new Promise<undefined>(r => { timer = setTimeout(() => r(undefined), timeoutMs); timer.unref?.() })
  const query = querier.send<OscResponse>({
    request: buildOsc52ClipboardQuery(),
    match: (r: unknown): r is OscResponse => !!r && typeof r === 'object' && (r as OscResponse).type === 'osc' && (r as OscResponse).code === 52,
  })
  const response = await Promise.race([query, timeout]).finally(() => clearTimeout(timer))
  await querier.flush()
  return response ? parseOsc52ClipboardData(response.data) : null
}

export const writeOsc52Clipboard = (s: string): boolean => (s ? (getActiveRenderer()?.copyToClipboardOSC52(s) ?? false) : false)
