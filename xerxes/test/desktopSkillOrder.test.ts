// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { officeFirst } from '../src/desktop/renderer/skillOrder.js'

test('the Skills page opens with office skills and ends with coding ones', () => {
  const rows = [['commit', 'Git'], ['himalaya', 'Email', 'CLI'], ['llm-wiki', 'notes'], ['xlsx', 'excel', 'productivity'], ['linear', 'Issues', 'Productivity'], ['arxiv'], ['github', 'GitHub', 'software-development']]
  expect(officeFirst(rows, ([name, ...tags]) => ({ name: name!, tags })).map(r => r[0])).toEqual(['linear', 'xlsx', 'arxiv', 'llm-wiki', 'commit', 'github', 'himalaya'])
})
