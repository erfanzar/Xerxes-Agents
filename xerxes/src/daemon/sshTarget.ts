// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const SSH_TARGET = /^(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?::([0-9]{1,5}))?$/

export function isSshTarget(value: unknown): value is string {
  if (typeof value !== 'string' || value.length > 255) return false
  const match = SSH_TARGET.exec(value)
  if (!match) return false
  const port = match[1]
  return port === undefined || (Number(port) >= 1 && Number(port) <= 65535)
}

export const sshDestination = (target: string): string => (/:[0-9]+$/.test(target) ? `ssh://${target}` : target)
