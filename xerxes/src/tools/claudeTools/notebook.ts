// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../../core/errors.js'
import { errorMessage, isRecord } from '../../core/parse.js'
import { ToolRegistry } from '../../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../../types/toolCalls.js'
import { optionalString, requiredString } from '../inputs.js'
import { WorkspacePathResolver } from '../pathSafety.js'
import { sEnum, sInt, sStr, toolDef } from '../schemaKit.js'

export const NOTEBOOK_EDIT_TOOL_DEFINITION: ToolDefinition = toolDef(
  'NotebookEditTool',
  'Replace the source of one existing .ipynb cell, addressed by zero-based index. Overwriting is all it can do: cells cannot be inserted, appended, deleted, or reordered, and an index at or past the end is refused with the valid range in the message. cell_type is only nominally optional — it defaults to "code" and is written unconditionally, so omitting it while editing a markdown cell converts that cell to code and leaves it without the outputs and execution_count keys nbformat expects; always pass the type the cell should keep. Existing outputs are preserved untouched and therefore go stale against the new source. The whole notebook is reserialized with one-space indentation, so even a one-line change produces a whole-file diff. Read the notebook first — ReadFile shows the raw JSON — to get the index right, because there is no dry run and no way to address a cell by its content.',
  {
    notebook_path: sStr('Workspace-relative .ipynb path.'),
    cell_index: sInt('Zero-based cell index.', { minimum: 0 }),
    new_source: sStr('New complete cell source; may be empty.'),
    cell_type: sEnum(['code', 'markdown'], undefined, { default: 'code' }),
  },
  ['notebook_path', 'cell_index', 'new_source'],
)

export function registerClaudeNotebookTools(registry: ToolRegistry, paths: WorkspacePathResolver, agentId = 'default'): readonly ToolDefinition[] {
  registry.replace(NOTEBOOK_EDIT_TOOL_DEFINITION, inputs => editNotebookCell(inputs, paths), agentId)
  return [NOTEBOOK_EDIT_TOOL_DEFINITION]
}

export async function editNotebookCell(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const notebookPath = requiredString(inputs, 'notebook_path')
  const cellIndex = inputs.cell_index
  if (typeof cellIndex !== 'number' || !Number.isInteger(cellIndex) || cellIndex < 0) {
    throw new ValidationError('cell_index', 'must be a non-negative integer', cellIndex)
  }
  const newSource = inputs.new_source
  if (typeof newSource !== 'string') throw new ValidationError('new_source', 'must be a string', newSource)
  const cellType = optionalString(inputs, 'cell_type') ?? 'code'
  if (cellType !== 'code' && cellType !== 'markdown') throw new ValidationError('cell_type', 'must be code or markdown', cellType)
  const target = await paths.resolve(notebookPath)
  let parsed: unknown
  try { parsed = JSON.parse(await Bun.file(target).text()) as unknown }
  catch (error) { throw new ValidationError('notebook_path', `must contain valid notebook JSON: ${errorMessage(error)}`, notebookPath) }
  if (!isRecord(parsed) || !Array.isArray(parsed.cells)) throw new ValidationError('notebook_path', 'must contain a cells array', notebookPath)
  if (cellIndex >= parsed.cells.length) {
    throw new ValidationError('cell_index', `is outside the notebook cell range 0-${Math.max(parsed.cells.length - 1, 0)}`, cellIndex)
  }
  const cell = parsed.cells[cellIndex]
  if (!isRecord(cell)) throw new ValidationError('cell_index', 'must refer to an object cell', cellIndex)
  cell.source = newSource.match(/[^\n]*\n|[^\n]+$/g) ?? []
  cell.cell_type = cellType
  const relativePath = await paths.relative(target)
  await Bun.write(await paths.recheck(target), `${JSON.stringify(parsed, null, 1)}\n`)
  return `Updated cell ${cellIndex} in ${relativePath} (${cellType}, ${newSource.length} chars).`
}
