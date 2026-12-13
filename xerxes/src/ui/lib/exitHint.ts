// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export interface ExitHintInput { aliasCommand?: string; bunCommand?: string; sessionId?: null | string }

export function formatExitHint({ aliasCommand = 'xerxes', bunCommand = 'bun run xerxes', sessionId }: ExitHintInput): string {
  const id = sessionId?.trim()
  return (id
    ? ['Goodbye.', `Resume this session: ${aliasCommand} -r ${id}`, `or: ${bunCommand} -r ${id}`]
    : ['Goodbye.', `Resume a saved session: ${aliasCommand} -r <session-id>`, `or start again: ${bunCommand}`]
  ).join('\n')
}
