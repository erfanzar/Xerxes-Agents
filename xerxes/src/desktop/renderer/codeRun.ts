// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createContext } from 'react'

export type CodeRunner = (code: string) => Promise<void>
export const CodeRunContext = createContext<CodeRunner | undefined>(undefined)

const RUNNABLE = new Set(['', 'text', 'sh', 'bash', 'zsh', 'shell', 'console', 'terminal', 'fish'])
export const isRunnableBlock = (language: string, code: string): boolean => RUNNABLE.has(language.trim().toLowerCase()) && code.trim() !== '' && code.length <= 16_384

export function commandOf(code: string): string {
  const lines = code.replace(/\s+$/, '').split('\n')
  return lines.every(l => !l.trim() || /^\s*\$ /.test(l))
    ? lines.filter(l => l.trim()).map(l => l.replace(/^\s*\$ /, '')).join('\n')
    : lines.join('\n')
}
