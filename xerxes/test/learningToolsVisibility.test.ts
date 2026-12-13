// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { loadAgentDefinitions } from '../src/agents/definitions.js'
import { toolListAdmits } from '../src/agents/toolPatterns.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { addLearningToolsToBuiltinAgents, registerSessionSearchTool } from '../src/tools/agentMetaTools.js'
import { MODEL_FACING_LEARNING_TOOLS, registerLessonTools } from '../src/tools/lessonTools.js'
import { withTempDir } from './support/tempWorkspace.js'

test('the shipped default agent admits session_search, lesson_record and lesson_recall', () =>
  withTempDir(cwd => {
    const defs = loadAgentDefinitions({ cwd })
    expect(defs.get('default')!.source).toBe('built-in')
    addLearningToolsToBuiltinAgents(defs, MODEL_FACING_LEARNING_TOOLS)
    const agent = defs.get('default')!
    for (const name of MODEL_FACING_LEARNING_TOOLS) expect(agent.tools.length === 0 || toolListAdmits(agent.tools, name)).toBe(true)
    expect(toolListAdmits(agent.tools, 'lesson_review')).toBe(false)
  }, 'xerxes-learning-tools-'))

test('user-defined agents keep their own allow lists', () => {
  const defs = new Map([['mine', { name: 'mine', source: 'user', tools: ['ReadFile'] } as never]])
  addLearningToolsToBuiltinAgents(defs, MODEL_FACING_LEARNING_TOOLS)
  expect((defs.get('mine') as unknown as { tools: string[] }).tools).toEqual(['ReadFile'])
})

test('the learning tools carry when-to-use guidance and are not deferred', () => {
  const reg = new ToolRegistry()
  registerLessonTools(reg, { store: () => { throw new Error('unused') }, activeWorkspace: () => '/tmp' })
  registerSessionSearchTool(reg, { async search() { return [] } } as never)
  const names = reg.guidanceForTools(['session_search', 'lesson_record', 'lesson_recall', 'lesson_list', 'lesson_review']).map(s => s.name)
  expect(names).toEqual(expect.arrayContaining(['session_search', 'lesson_record', 'lesson_recall', 'lesson_list']))
  expect(names).not.toContain('lesson_review')
})
