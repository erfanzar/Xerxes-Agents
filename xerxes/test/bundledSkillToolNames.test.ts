// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

/**
 * Tool names from other harnesses that Xerxes never registers. A bundled skill
 * that tells the model to call one sends it into an "is not registered" error;
 * name the Xerxes tool instead (WebScraper, GrepTool, AgentTool, exec_command...).
 */
const FOREIGN_TOOL_NAMES = /\b(web_search|web_extract|delegate_task|execute_code|write_file|read_file|search_files|browser_vision)\b/

/** Lines where the word is not a tool call: a Python metric function and an MCP namespacing example. */
const ALLOWED: ReadonlySet<string> = new Set([
  'evaluation/lm-evaluation-harness/references/custom-tasks.md:- metric: !function utils.execute_code',
  'evaluation/lm-evaluation-harness/references/custom-tasks.md:def execute_code(predictions, references):',
  'native-mcp/SKILL.md:- Server `filesystem`, tool `read_file` → `mcp_filesystem_read_file`',
])

test('bundled skills name Xerxes tools, not tool names from other harnesses', async () => {
  const root = join(import.meta.dir, '..', 'skills')
  const offenders: string[] = []
  for (const file of new Bun.Glob('**/*.md').scanSync(root)) {
    const lines = (await Bun.file(join(root, file)).text()).split('\n')
    lines.forEach((line, index) => {
      if (!FOREIGN_TOOL_NAMES.test(line)) return
      if (ALLOWED.has(`${file}:${line.trim()}`)) return
      offenders.push(`${file}:${index + 1}: ${line.trim().slice(0, 120)}`)
    })
  }
  expect(offenders).toEqual([])
})
