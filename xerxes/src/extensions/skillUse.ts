// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Which skills a chat has loaded. Hooks in a skill's `SKILL.md` run only in those chats. */
const MAX_SESSIONS = 512
const used = new Map<string, Set<string>>()

export function noteSkillUse(sessionId: string | undefined, skill: string): void {
  if (!sessionId) return
  const skills = used.get(sessionId) ?? new Set<string>()
  used.delete(sessionId); used.set(sessionId, skills.add(skill))
  if (used.size > MAX_SESSIONS) used.delete(used.keys().next().value!)
}

export const skillInUse = (sessionId: string, skill: string): boolean => used.get(sessionId)?.has(skill) === true
