// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const FOR_CODE = /^(?:git|github|code-review|software-development|swe|testing|debugging|refactor|multi-agent|immortals|swarm|xerxes|mcp|skills|cli|parallel)$/u

/** Everyday office skills first, then the rest, then the ones for writing software and running agents. Each part by name. */
export function officeFirst<T>(rows: readonly T[], read: (row: T) => { readonly name: string; readonly tags: readonly string[] }): T[] {
  const place = (tags: readonly string[]): number => {
    const all = tags.map(tag => tag.toLowerCase())
    return all.includes('productivity') ? 0 : all.some(tag => FOR_CODE.test(tag)) ? 2 : 1
  }
  return rows.map(row => { const { name, tags } = read(row); return { row, name, at: place(tags) } })
    .sort((a, b) => a.at - b.at || a.name.localeCompare(b.name)).map(entry => entry.row)
}
