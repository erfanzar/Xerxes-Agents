// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const isMac = process.platform === 'darwin'

type ModKey = { ctrl: boolean; meta: boolean; super?: boolean }

export const isActionMod = (key: ModKey): boolean => (isMac ? key.meta || key.super === true : key.ctrl)

export const isMacActionFallback = (key: ModKey, ch: string, target: 'a' | 'e' | 'u' | 'k' | 'w'): boolean =>
  isMac && key.ctrl && !key.meta && key.super !== true && ch.toLowerCase() === target

export const isAction = (key: ModKey, ch: string, target: string): boolean =>
  isActionMod(key) && ch.toLowerCase() === target

export const isRemoteShell = (env: NodeJS.ProcessEnv = process.env): boolean =>
  Boolean(env.SSH_CONNECTION || env.SSH_CLIENT || env.SSH_TTY)

export const isCopyShortcut = (key: ModKey, ch: string, env: NodeJS.ProcessEnv = process.env): boolean =>
  ch.toLowerCase() === 'c' &&
  (isAction(key, ch, 'c') || (isRemoteShell(env) && (key.meta || key.super === true)) || (isMac && key.ctrl && (key.meta || key.super === true)))

export type VoiceRecordKeyMod = 'alt' | 'ctrl' | 'super'
export type VoiceRecordKeyNamed = 'backspace' | 'delete' | 'enter' | 'escape' | 'space' | 'tab'
export interface ParsedVoiceRecordKey { ch: string; mod: VoiceRecordKeyMod; named?: VoiceRecordKeyNamed; raw: string }

export const DEFAULT_VOICE_RECORD_KEY: ParsedVoiceRecordKey = { ch: 'b', mod: 'ctrl', raw: 'ctrl+b' }

const MOD_ALIASES: Record<string, VoiceRecordKeyMod> = {
  alt: 'alt', control: 'ctrl', ctrl: 'ctrl', option: 'alt', opt: 'alt', super: 'super', win: 'super', windows: 'super',
}
const NAMED_KEY_ALIASES: Record<string, VoiceRecordKeyNamed> = {
  backspace: 'backspace', bs: 'backspace', del: 'delete', delete: 'delete',
  enter: 'enter', esc: 'escape', escape: 'escape', ret: 'enter', return: 'enter', space: 'space', spc: 'space', tab: 'tab',
}
const RESERVED_CTRL = new Set(['c', 'd', 'l'])
const RESERVED_SUPER_MAC = new Set(['c', 'd', 'l', 'v'])
const RESERVED_ALT_MAC = new Set(['c', 'd', 'l'])

interface RuntimeKeyEvent {
  alt?: boolean; backspace?: boolean; ctrl: boolean; delete?: boolean; escape?: boolean
  meta: boolean; return?: boolean; shift?: boolean; super?: boolean; tab?: boolean
}

const matchesNamedKey = (named: VoiceRecordKeyNamed, key: RuntimeKeyEvent, ch: string): boolean =>
  named === 'backspace' ? key.backspace === true
  : named === 'delete' ? key.delete === true
  : named === 'enter' ? key.return === true
  : named === 'escape' ? key.escape === true
  : named === 'space' ? ch === ' '
  : key.tab === true

export const parseVoiceRecordKey = (raw: unknown): ParsedVoiceRecordKey => {
  if (typeof raw !== 'string') return DEFAULT_VOICE_RECORD_KEY
  const lower = raw.trim().toLowerCase()
  if (!lower) return DEFAULT_VOICE_RECORD_KEY
  const parts = lower.split('+').map(p => p.trim()).filter(Boolean)
  if (parts.length !== 2) return DEFAULT_VOICE_RECORD_KEY
  const mod = MOD_ALIASES[parts[0]!], last = parts[1]!
  if (!mod) return DEFAULT_VOICE_RECORD_KEY
  if (last.length === 1) {
    if ((mod === 'ctrl' && RESERVED_CTRL.has(last)) || (isMac && mod === 'super' && RESERVED_SUPER_MAC.has(last)) || (isMac && mod === 'alt' && RESERVED_ALT_MAC.has(last))) {
      return DEFAULT_VOICE_RECORD_KEY
    }
    return { ch: last, mod, raw: lower }
  }
  const named = NAMED_KEY_ALIASES[last]
  return named ? { ch: named, mod, named, raw: lower } : DEFAULT_VOICE_RECORD_KEY
}

export const formatVoiceRecordKey = (parsed: ParsedVoiceRecordKey): string => {
  const modLabel = parsed.mod === 'super' ? (isMac ? 'Cmd' : 'Super') : parsed.mod[0]!.toUpperCase() + parsed.mod.slice(1)
  const keyLabel = parsed.named ? parsed.named[0]!.toUpperCase() + parsed.named.slice(1) : parsed.ch.toUpperCase()
  return `${modLabel}+${keyLabel}`
}

const isDefaultVoiceKey = (p: ParsedVoiceRecordKey) =>
  p.mod === DEFAULT_VOICE_RECORD_KEY.mod && p.ch === DEFAULT_VOICE_RECORD_KEY.ch && p.named === DEFAULT_VOICE_RECORD_KEY.named

export const isVoiceToggleKey = (key: RuntimeKeyEvent, ch: string, configured: ParsedVoiceRecordKey = DEFAULT_VOICE_RECORD_KEY): boolean => {
  if (configured.named ? !matchesNamedKey(configured.named, key, ch) : ch.toLowerCase() !== configured.ch) return false
  if (key.shift === true) return false
  if (configured.mod === 'alt') return (key.alt === true || (key.meta && key.escape !== true)) && !key.ctrl && key.super !== true
  if (configured.mod === 'ctrl') {
    if (key.ctrl) return !key.alt && !key.meta && key.super !== true
    return isDefaultVoiceKey(configured) && isMac && key.super === true && !key.alt && !key.meta
  }
  return key.super === true && !key.ctrl && !key.alt && !key.meta
}
