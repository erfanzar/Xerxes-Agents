// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

const FOREIGN_TOOL_NAMES = /\b(web_search|web_extract|delegate_task|execute_code|write_file|read_file|search_files|browser_vision)\b/
const ALLOWED = new Set([
  'evaluation/lm-evaluation-harness/references/custom-tasks.md:- metric: !function utils.execute_code',
  'evaluation/lm-evaluation-harness/references/custom-tasks.md:def execute_code(predictions, references):',
  'native-mcp/SKILL.md:- Server `filesystem`, tool `read_file` → `mcp_filesystem_read_file`',
])

test('bundled skills name Xerxes tools, not tool names from other harnesses', async () => {
  const root = join(import.meta.dir, '..', 'skills'), offenders: string[] = []
  for (const file of new Bun.Glob('**/*.md').scanSync(root)) {
    (await Bun.file(join(root, file)).text()).split('\n').forEach((line, i) => {
      if (FOREIGN_TOOL_NAMES.test(line) && !ALLOWED.has(`${file}:${line.trim()}`)) offenders.push(`${file}:${i + 1}: ${line.trim().slice(0, 120)}`)
    })
  }
  expect(offenders).toEqual([])
})
