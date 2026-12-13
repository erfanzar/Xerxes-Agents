// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { accessSync, constants } from 'node:fs'
import { delimiter, join } from 'node:path'

const FALLBACKS = ['editor', 'nano', 'pico', 'vi', 'emacs']
const isExecutable = (p: string): boolean => { try { accessSync(p, constants.X_OK); return true } catch { return false } }

export function resolveEditor(env: NodeJS.ProcessEnv = process.env, platform: NodeJS.Platform = process.platform): string[] {
  const explicit = env.VISUAL ?? env.EDITOR
  if (explicit?.trim()) return explicit.trim().split(/\s+/)
  if (platform === 'win32') return ['notepad.exe']
  const dirs = (env.PATH ?? '').split(delimiter).filter(Boolean)
  return [FALLBACKS.flatMap(name => dirs.map(d => join(d, name))).find(isExecutable) ?? 'vi']
}
