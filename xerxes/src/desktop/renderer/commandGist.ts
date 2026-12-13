// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const SETUP_STATEMENT = /^(?:(?:export|unset|set|cd|pushd|source)\s|\.\s)|^[A-Za-z_][A-Za-z0-9_]*=\S*$/
const ENV_ASSIGN = /^[A-Z_][A-Z0-9_]*=(?:"[^"]*"|'[^']*'|\S*)$/

export function commandGist(command: string): string {
  let rest = command.trim()
  const wrapper = rest.match(/^(?:\S*\/)?(?:ba|z|da)?sh\s+-[a-z]*c\s+(.*)$/s)
  if (wrapper?.[1]) {
    rest = wrapper[1].trim()
    const q = rest[0]
    if ((q === '"' || q === "'") && rest.endsWith(q) && rest.length > 1) rest = rest.slice(1, -1).trim()
  }
  rest = rest.slice(firstWorkStatement(rest)).trim() || rest
  const tokens = rest.split(/\s+/).filter(Boolean)
  let first = 0
  while (first < tokens.length && ENV_ASSIGN.test(tokens[first] ?? '')) first += 1
  return (first < tokens.length ? tokens.slice(first).join(' ') : '') || rest || command.trim()
}

function firstWorkStatement(script: string): number {
  const starts: number[] = [0]
  let quote = ''
  for (let i = 0; i < script.length; i++) {
    const ch = script[i]!
    if (quote) { if (ch === quote) quote = ''; else if (ch === '\\' && quote === '"') i++; continue }
    if (ch === '\\') { i++; continue }
    if (ch === '"' || ch === "'") { quote = ch; continue }
    if (ch === ';' || ch === '\n') starts.push(i + 1)
    else if ((ch === '&' || ch === '|') && script[i + 1] === ch) { starts.push(i + 2); i++ }
  }
  for (let at = 0; at < starts.length; at++) {
    const end = at + 1 < starts.length ? starts[at + 1]! : script.length
    const stmt = script.slice(starts[at], end).replace(/(?:;|&&|\|\|)\s*$/, '').trim()
    if (stmt && !SETUP_STATEMENT.test(stmt)) return starts[at]!
  }
  return 0
}
