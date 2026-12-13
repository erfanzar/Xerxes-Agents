// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { latestArtifactId } from '../src/desktop/renderer/ArtifactCard.js'
import type { Block, ToolItem } from '../src/desktop/renderer/types.js'

const artifactTool = (id: string, title: string, verb = 'Created', ver = 1): ToolItem => ({
  id: `call-${id}`, verb: 'Artifact', arg: title, dur: '', state: 'done', name: 'ArtifactTool',
  input: '{"action":"create","kind":"markdown"}', output: `${verb} artifact "${title}" (id ${id}, version ${ver})`,
})

test('the Plan ready card opens the newest artifact this conversation saved, not an older pinned one', () => {
  const blocks: Block[] = [
    { kind: 'tools', id: 1, running: false, items: [artifactTool('aaaaaa1111', 'Old plan')] },
    { kind: 'agent', id: 2, text: 'ok', streaming: false },
    { kind: 'tools', id: 3, running: false, items: [artifactTool('bbbbbb2222', 'New plan'), { ...artifactTool('x', 'y'), name: 'ReadFile', output: 'text' }] },
  ]
  expect(latestArtifactId(blocks)).toBe('bbbbbb2222')
  expect(latestArtifactId([{ kind: 'agent', id: 1, text: 'no artifacts', streaming: false }])).toBeUndefined()
})

test('a goal or report artifact updated after the plan does not replace the plan', () => {
  const enter: ToolItem = { ...artifactTool('z', 'z'), name: 'EnterPlanModeTool', output: 'Entered plan mode' }
  const blocks: Block[] = [
    { kind: 'tools', id: 1, running: false, items: [artifactTool('oldplan111', 'Plan: last week')] },
    { kind: 'tools', id: 2, running: false, items: [enter] },
    { kind: 'tools', id: 3, running: false, items: [artifactTool('newplan222', 'Plan: grouped usage')] },
    { kind: 'tools', id: 4, running: false, items: [artifactTool('goalart333', 'Goal: UI inspection', 'Updated', 4)] },
  ]
  expect(latestArtifactId(blocks)).toBe('newplan222')
  expect(latestArtifactId([blocks[1]!, { kind: 'tools', id: 5, running: false, items: [artifactTool('design4444', 'Design notes')] }, blocks[3]!])).toBe('design4444')
})
