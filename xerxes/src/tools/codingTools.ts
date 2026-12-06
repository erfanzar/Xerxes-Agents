// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { writeFileSync } from 'node:fs'
import { cp, lstat, mkdir, readdir, rename, rm, stat, unlink } from 'node:fs/promises'
import { basename, dirname, extname, join, relative, resolve, sep } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { ToolRegistry, type ToolCapabilities } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import type { FileToolContext } from './fileState.js'
import { fileStateTracker, guardedCreate, guardedWrite, recordFileRead, withStaleNotice } from './fileState.js'
import {
  DEFAULT_MAX_READ_FILE_BYTES,
  enforceReadWindowCeiling,
  MAX_READ_WINDOW_CHARS,
  MAX_WINDOWED_READ_FILE_BYTES,
  readSizeRefusal,
} from './fileTools.js'
import {
  optionalBoolean,
  optionalInteger,
  optionalString,
  optionalStringArray,
  requireRange,
  requiredString,
} from './inputs.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { collectChildOutput } from './processOutput.js'

export const DEFAULT_READ_LINE_LIMIT = 400
const DEFAULT_GIT_TIMEOUT = 30_000
const MAX_GIT_OUTPUT = 200_000
const MAX_DIRECTORY_DEPTH = 100
const MAX_DIRECTORY_RESULTS = 10_000
const MAX_DIFF_LINES = 1_000
const MAX_DIFF_BYTES = 500_000
const MAX_REGEX_SUBJECT_BYTES = 1_000_000
const MAX_REGEX_PATTERN_CHARS = 256

export const CODING_READ_FILE_DEFINITION = codingDefinition(
  'read_file',
  'Read an inclusive, one-indexed line range of one UTF-8 text file. file_path is workspace-relative; an absolute '
    + 'path inside the workspace also resolves, anything outside it is refused. Every returned line is prefixed with '
    + 'its right-aligned line number, a space, a pipe, and a space ("   12 | code"); strip that prefix before reusing '
    + 'the text as a search string or as replacement content. Defaults to '
    + DEFAULT_READ_LINE_LIMIT + ' lines from start_line and reports the start_line to continue from; end_line=-1 '
    + 'reads from start_line (default 1) through EOF under the whole-file limit. The numbered text is capped at '
    + MAX_READ_WINDOW_CHARS + ' characters. Default file-size limits are ' + DEFAULT_MAX_READ_FILE_BYTES
    + ' bytes for end_line=-1 and ' + MAX_WINDOWED_READ_FILE_BYTES + ' bytes for windows. Both are errors, not truncation. '
    + 'An empty range returns a notice; a nonempty read records the file state for later session edits. '
    + 'A file with very long lines (minified bundles, single-line JSON, lockfiles) can exceed the character ceiling '
    + 'on a single line, so locate what you need with GrepTool instead of paging. A missing file is a normal '
    + 'recoverable outcome — confirm the path with list_directory rather than retrying the same read. A directory is '
    + 'not readable here; use list_directory.',
  {
    file_path: { type: 'string', description: 'Workspace-relative file path.' },
    start_line: { type: 'integer', default: 1, description: 'First one-indexed line to include.' },
    end_line: {
      type: 'integer',
      description: 'Last inclusive line. Omit for a ' + DEFAULT_READ_LINE_LIMIT + '-line chunk; use -1 for a full '
        + 'read, which is still subject to the character ceiling.',
    },
  },
  ['file_path'],
)

export const CODING_WRITE_FILE_DEFINITION = codingDefinition(
  'write_file',
  'Write one workspace file from complete UTF-8 content and return a capped unified diff of what changed (the diff '
    + 'shows up to 60 lines; it is skipped if either version exceeds 1000 lines or 500000 UTF-16 code units). '
    + 'Read before overwriting: session freshness checks can refuse an unread or stale target. content is the whole file, '
    + 'never a patch, so replacing an existing file requires overwrite=true and discards everything not repeated in '
    + 'content — for a targeted change to a file that already exists, use find_and_replace after reading it. '
    + 'file_path is workspace-relative; an absolute path inside the workspace also resolves, anything outside it is '
    + 'refused. Missing parent directories are created unless create_dirs=false, and an existing directory at the '
    + 'target path is an error rather than an overwrite.',
  {
    file_path: { type: 'string', description: 'Workspace-relative destination path.' },
    content: { type: 'string', description: 'Complete UTF-8 content to write.' },
    create_dirs: { type: 'boolean', default: true },
    overwrite: { type: 'boolean', default: false, description: 'Allow replacing an existing regular file.' },
  },
  ['file_path', 'content'],
)

export const LIST_DIRECTORY_DEFINITION = codingDefinition(
  'list_directory',
  'List an existing workspace directory (default .); files and missing paths are errors. By default only immediate, '
    + 'non-hidden entries are listed. Set show_hidden to include dot entries. With recursive=true, pattern matches '
    + 'relative paths: * (default) cannot cross /, so use ** for all depths. max_depth counts descents below the '
    + 'starting directory (default 3, range 0–100). Directory links are not traversed. Stops after 10000 results.',
  {
    directory: { type: 'string', default: '.', description: 'Workspace-relative directory.' },
    pattern: { type: 'string', default: '*', description: 'Glob pattern such as *.ts or **/*.ts.' },
    recursive: { type: 'boolean', default: false },
    show_hidden: { type: 'boolean', default: false },
    max_depth: { type: 'integer', default: 3 },
  },
)

export const COPY_FILE_DEFINITION = codingDefinition(
  'copy_file',
  'Copy an existing workspace file or directory tree to the exact destination path, creating missing parents. '
    + 'An identical path is refused. overwrite defaults to false and rejects existing destinations. With overwrite=true, '
    + 'files can be replaced and directories merge: unrelated destination entries are not removed.',
  {
    source: { type: 'string', description: 'Workspace-relative source path.' },
    destination: { type: 'string', description: 'Workspace-relative destination path.' },
    overwrite: { type: 'boolean', default: false },
  },
  ['source', 'destination'],
)

export const MOVE_FILE_DEFINITION = codingDefinition(
  'move_file',
  'Move an existing workspace file or directory tree to a different destination path, creating missing parents. '
    + 'Existing destinations are refused unless overwrite=true. Unlike copy_file, overwrite removes the entire '
    + 'destination BEFORE moving, even if the move later fails; directories do not merge. Cross-device moves copy then delete.',
  {
    source: { type: 'string', description: 'Workspace-relative source path.' },
    destination: { type: 'string', description: 'Workspace-relative destination path.' },
    overwrite: { type: 'boolean', default: false },
  },
  ['source', 'destination'],
)

export const DELETE_FILE_DEFINITION = codingDefinition(
  'delete_file',
  'Permanently delete an existing workspace path. Files and directories with up to 10 descendants are removed '
    + 'without force, including their contents. Larger trees require force=true (default false). force does not '
    + 'ignore a missing path or permit deleting the workspace root. List or read the path first; there is no undo.',
  {
    path: { type: 'string', description: 'Workspace-relative path to delete.' },
    force: { type: 'boolean', default: false },
  },
  ['path'],
)

export const GIT_STATUS_DEFINITION = codingDefinition(
  'git_status',
  'Run git status --porcelain=v1 -b from repo_path (default .), an existing workspace directory. Returns a Branch '
    + 'line and human-readable change labels, not raw porcelain; a clean repository normally still has a branch line. '
    + 'Git may refresh its index. Git commands time out after 30 seconds; stdout is capped at 200000 characters.',
  { repo_path: { type: 'string', default: '.' } },
)

export const GIT_DIFF_DEFINITION = codingDefinition(
  'git_diff',
  'Show unstaged tracked changes by default, or staged changes with staged=true. Run in repo_path (default .); '
    + 'optional file_path resolves from the workspace, not repo_path, and must be inside it. context_lines is 0–100 '
    + '(default 3). Empty output returns No changes detected. Git may use configured diff helpers; output is capped at 200000 characters.',
  {
    repo_path: { type: 'string', default: '.' },
    file_path: { type: 'string', description: 'Optional file inside repo_path.' },
    staged: { type: 'boolean', default: false },
    context_lines: { type: 'integer', default: 3 },
  },
)

export const GIT_APPLY_PATCH_DEFINITION = codingDefinition(
  'git_apply_patch',
  'Pass patch_content (the patch text, not a filename) to git apply in repo_path, an existing workspace directory '
    + '(default .). By default this changes working-tree files without staging them. Set check_only=true to check '
    + 'applicability without applying. Symlink mode changes are refused; Git failures are errors, not success messages.',
  {
    patch_content: { type: 'string' },
    repo_path: { type: 'string', default: '.' },
    check_only: { type: 'boolean', default: false },
  },
  ['patch_content'],
)

export const GIT_LOG_DEFINITION = codingDefinition(
  'git_log',
  'List commits from HEAD in repo_path (default .), up to max_commits (default 10, range 1–100). oneline defaults '
    + 'to true; false includes abbreviated hash, author, relative age and subject, not the full message. Optional '
    + 'file_path is workspace-relative and must be inside repo_path. A Git error such as an unborn HEAD is not an empty history.',
  {
    repo_path: { type: 'string', default: '.' },
    max_commits: { type: 'integer', default: 10 },
    oneline: { type: 'boolean', default: true },
    file_path: { type: 'string', description: 'Optional file inside repo_path.' },
  },
)

export const GIT_ADD_DEFINITION = codingDefinition(
  'git_add',
  'Stage changes with git add in repo_path (default .). files must contain at least one path; paths are resolved '
    + 'from the workspace and must be within repo_path. Directory arguments can stage a whole subtree, including '
    + 'deletions. The reported count is supplied paths, not changed files. Does not commit; Git errors are reported.',
  {
    files: { type: 'array', items: { type: 'string' }, minItems: 1 },
    repo_path: { type: 'string', default: '.' },
  },
  ['files'],
)

export const CREATE_DIFF_DEFINITION = codingDefinition(
  'create_diff',
  'Compare original and modified text in memory, not files. file_name (default file.txt) labels both sides unless '
    + 'from_file or to_file overrides that side. Identical inputs return an empty string. Each side is limited to '
    + '1000 newline-separated elements (including a trailing empty element) and 500000 UTF-16 code units; excess is an error.',
  {
    original: { type: 'string' },
    modified: { type: 'string' },
    file_name: { type: 'string', default: 'file.txt' },
    from_file: { type: 'string', description: 'Optional old-side display filename.' },
    to_file: { type: 'string', description: 'Optional new-side display filename.' },
  },
  ['original', 'modified'],
)

export const APPLY_DIFF_DEFINITION = codingDefinition(
  'apply_diff',
  'Apply a single-file unified diff to the supplied original text and return the resulting text; header filenames '
    + 'are not opened and no file is written. Requires at least one hunk. Overlap, bad counts, or mismatched context '
    + 'or removals are errors. CRLF is accepted on either side; if original contains CRLF, output uses CRLF.',
  {
    original: { type: 'string' },
    diff: { type: 'string' },
  },
  ['original', 'diff'],
)

export const FIND_AND_REPLACE_DEFINITION = codingDefinition(
  'find_and_replace',
  'Replace literal text (default) or JavaScript regular-expression matches in one workspace file. Read the file '
    + 'first: search must match what is on disk right now, with the "   12 | " line-number prefix that read_file adds '
    + 'stripped off. Unlike an exact-edit tool this replaces EVERY occurrence and never refuses an ambiguous match, '
    + 'so include enough surrounding text to select only what you meant. replace is inserted literally in both modes '
    + '— $&, $1, and friends are not expanded. Matching is case-sensitive unless case_sensitive=false. Regex mode '
    + 'limits search to 256 characters and content to 1000000 UTF-16 code units. Zero matches returns a count of 0. '
    + 'Only changed content creates or overwrites the adjacent .bak copy, unless backup=false. '
    + 'file_path must be an existing regular file inside the workspace; a missing file is a normal recoverable '
    + 'outcome, so confirm the path with list_directory rather than retrying.',
  {
    file_path: { type: 'string' },
    search: { type: 'string' },
    replace: { type: 'string' },
    regex: {
      type: 'boolean',
      default: false,
      description: 'Treat search as a JavaScript regex. Nested or adjacent unbounded quantifiers '
        + '(catastrophic-backtracking risk) and patterns over 256 characters are rejected.',
    },
    case_sensitive: { type: 'boolean', default: true },
    backup: { type: 'boolean', default: true },
  },
  ['file_path', 'search', 'replace'],
)

export const ANALYZE_CODE_STRUCTURE_DEFINITION = codingDefinition(
  'analyze_code_structure',
  'Analyze one existing workspace file_path, not a directory. Reads the entire file as text, infers language from '
    + 'the extension and uses line heuristics, not a syntax tree. Python, JS/TS and Java have symbol rules; other '
    + 'languages get generic line counts. Reports up to 10 imports and 20 functions, plus recognized classes.',
  { file_path: { type: 'string', description: 'Workspace-relative source file.' } },
  ['file_path'],
)

export const CODING_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  CODING_READ_FILE_DEFINITION,
  CODING_WRITE_FILE_DEFINITION,
  LIST_DIRECTORY_DEFINITION,
  COPY_FILE_DEFINITION,
  MOVE_FILE_DEFINITION,
  DELETE_FILE_DEFINITION,
  GIT_STATUS_DEFINITION,
  GIT_DIFF_DEFINITION,
  GIT_APPLY_PATCH_DEFINITION,
  GIT_LOG_DEFINITION,
  GIT_ADD_DEFINITION,
  CREATE_DIFF_DEFINITION,
  APPLY_DIFF_DEFINITION,
  FIND_AND_REPLACE_DEFINITION,
  ANALYZE_CODE_STRUCTURE_DEFINITION,
]

const CODING_READ_ONLY_CAPABILITIES: Partial<ToolCapabilities> = Object.freeze({
  concurrencySafe: true,
  defer: true,
  destructive: false,
  openWorld: false,
  readOnly: true,
})

const CODING_WRITE_CAPABILITIES: Partial<ToolCapabilities> = Object.freeze({
  concurrencySafe: false,
  defer: true,
  destructive: true,
  interruptBehavior: 'block',
  openWorld: false,
  readOnly: false,
})

/** Register the lower-case compatibility surface used by the universal coding agent. */
export function registerCodingTools(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(CODING_READ_FILE_DEFINITION, (inputs, context) => readFile(inputs, paths, context), 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(CODING_WRITE_FILE_DEFINITION, (inputs, context) => writeFile(inputs, paths, context), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(LIST_DIRECTORY_DEFINITION, inputs => listDirectory(inputs, paths), 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(COPY_FILE_DEFINITION, inputs => copyFile(inputs, paths), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(MOVE_FILE_DEFINITION, (inputs, context) => moveFile(inputs, paths, context), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(DELETE_FILE_DEFINITION, (inputs, context) => deleteFile(inputs, paths, context), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(GIT_STATUS_DEFINITION, inputs => gitStatus(inputs, paths), 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(GIT_DIFF_DEFINITION, inputs => gitDiff(inputs, paths), 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(GIT_APPLY_PATCH_DEFINITION, (inputs, context) => gitApplyPatch(inputs, paths, context), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(GIT_LOG_DEFINITION, inputs => gitLog(inputs, paths), 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(GIT_ADD_DEFINITION, inputs => gitAdd(inputs, paths), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(CREATE_DIFF_DEFINITION, createDiff, 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(APPLY_DIFF_DEFINITION, applyDiff, 'default', CODING_READ_ONLY_CAPABILITIES)
  registry.register(FIND_AND_REPLACE_DEFINITION, (inputs, context) => findAndReplace(inputs, paths, context), 'default', CODING_WRITE_CAPABILITIES)
  registry.register(ANALYZE_CODE_STRUCTURE_DEFINITION, inputs => analyzeCodeStructure(inputs, paths), 'default', CODING_READ_ONLY_CAPABILITIES)
}

function codingDefinition(
  name: string,
  description: string,
  properties: Record<string, JsonObject>,
  required: readonly string[] = [],
): ToolDefinition {
  return {
    type: 'function',
    function: {
      name,
      description,
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties,
        ...(required.length > 0 ? { required: [...required] } : {}),
      },
    },
  }
}

/** Read a line-numbered, bounded chunk of one regular file. */
export async function readFile(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const startLine = Math.max(1, optionalNullableInteger(inputs, 'start_line', 1))
  const requestedEnd = optionalNullableInteger(inputs, 'end_line', Number.NaN)
  if (!Number.isNaN(requestedEnd) && requestedEnd !== -1 && requestedEnd < startLine) {
    throw new ValidationError('end_line', 'must be -1 or at least start_line', requestedEnd)
  }

  const target = await paths.resolve(filePath)
  await requireRegularFile(target, filePath)
  const fileInfo = await stat(target)
  // Shares ReadFile's rule on purpose: this lower-case surface is registered
  // alongside it, so a laxer cap here would just be the bypass a model finds first.
  const tooLarge = readSizeRefusal(fileInfo.size, requestedEnd === -1, { tool: 'read_file', window: 'start_line and end_line' })
  if (tooLarge) throw new ValidationError('file_path', tooLarge, filePath)
  const text = await Bun.file(target).text()
  const lines = splitTextLines(text)
  const fullFile = requestedEnd === -1
  const endLine = fullFile
    ? lines.length
    : Number.isNaN(requestedEnd)
      ? Math.min(startLine + DEFAULT_READ_LINE_LIMIT - 1, lines.length)
      : Math.min(requestedEnd, lines.length)
  const output = lines
    .slice(startLine - 1, endLine)
    .map((line, index) => String(startLine + index).padStart(6) + ' | ' + line.text)
    .join('\n')
  if (!output) {
    return 'No content in specified range'
  }
  enforceReadWindowCeiling(output, {
    filePath,
    lineParameter: 'end_line',
    lineParameterBase: startLine - 1,
    toolName: 'read_file',
  })
  recordFileRead(context, target, text, {
    mtimeMs: fileInfo.mtimeMs,
    partialView: startLine > 1 || endLine < lines.length,
    size: fileInfo.size,
  })
  if (!fullFile && endLine < lines.length) {
    return output + '\n\n[read_file] Showing lines ' + startLine + '-' + endLine + ' of ' + lines.length + '. '
      + 'Continue with start_line=' + (endLine + 1) + '. '
      + 'Pass end_line=-1 only when the whole file is intentionally required.'
  }
  return output
}

/** Write UTF-8 text, preserving Python compatibility while constraining writes to the workspace. */
export async function writeFile(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const content = requiredText(inputs, 'content')
  const createDirs = optionalBoolean(inputs, 'create_dirs', true)
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const target = await paths.resolve(filePath)
  const exists = await pathExists(target)
  if (exists && !overwrite) {
    throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', filePath)
  }
  if (exists) {
    await requireRegularFile(target, filePath)
  }
  if (createDirs) {
    await mkdir(dirname(target), { recursive: true })
  } else if (!(await isDirectory(dirname(target)))) {
    throw new ValidationError('file_path', 'parent directory does not exist and create_dirs is false', filePath)
  }

  const relativePath = await paths.relative(target)
  // Re-validate containment immediately before mutating; resolve() ran earlier
  // and a swapped symlink could redirect the write (best-effort; see recheck).
  // This is also the last await: the freshness check, the read of the bytes about
  // to be lost, and the write itself all run synchronously after it.
  const checkedTarget = await paths.recheck(target)
  let previous = ''
  if (!exists) {
    guardedCreate({ absolutePath: checkedTarget, content, displayPath: filePath, sessionId: context?.sessionId })
  } else {
    previous = guardedWrite({
      absolutePath: checkedTarget,
      displayPath: filePath,
      mode: 'overwrite',
      sessionId: context?.sessionId,
      toolName: 'write_file',
      transform: () => content,
    }).previous
  }
  const lineCount = content.length === 0 ? 0 : content.split('\n').length
  const summary = 'Successfully wrote ' + content.length + ' characters (' + lineCount + ' lines) to ' + relativePath
  if (previous === content) {
    return summary
  }
  if (exceedsDiffLimits(previous, content)) {
    // The write already succeeded; only the best-effort diff preview is skipped so the
    // quadratic Myers trace can never block or exhaust the single-threaded daemon.
    return summary + ' (diff skipped: input exceeds the ' + MAX_DIFF_LINES + '-line or '
      + MAX_DIFF_BYTES + '-byte diff limit)'
  }
  const diff = createUnifiedDiff(previous, content, basename(target), basename(target))
  const lines = diff.split('\n')
  const capped = lines.length > 60
    ? lines.slice(0, 60).join('\n') + '\n... (' + (lines.length - 60) + ' more lines)'
    : diff
  return summary + ':\n\n' + capped
}

/** List workspace entries without following symlinked directories. */
export async function listDirectory(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const directory = optionalString(inputs, 'directory') ?? '.'
  const pattern = optionalString(inputs, 'pattern') ?? '*'
  const recursive = optionalBoolean(inputs, 'recursive', false)
  const showHidden = optionalBoolean(inputs, 'show_hidden', false)
  const maxDepth = requireRange(optionalInteger(inputs, 'max_depth', 3), 'max_depth', 0, MAX_DIRECTORY_DEPTH)
  const root = await paths.resolve(directory)
  if (!(await isDirectory(root))) {
    throw new ValidationError('directory', 'must refer to an existing directory', directory)
  }

  const entries: string[] = []
  const matcher = globMatcher(pattern)
  let truncated = false
  const collect = async (current: string, depth: number, relativePath: string): Promise<void> => {
    const children = await readdir(current, { withFileTypes: true })
    children.sort((left, right) => left.name.localeCompare(right.name))
    for (const child of children) {
      if (entries.length >= MAX_DIRECTORY_RESULTS) {
        truncated = true
        return
      }
      if (!showHidden && child.name.startsWith('.')) {
        continue
      }
      const childRelative = relativePath ? relativePath + '/' + child.name : child.name
      const visible = recursive ? childRelative : child.name
      const childAbsolute = resolve(current, child.name)
      if (child.isDirectory()) {
        if (matcher(visible)) {
          entries.push('  '.repeat(depth) + '📁 ' + childRelative + '/')
        }
        if (recursive && depth < maxDepth) {
          await collect(childAbsolute, depth + 1, childRelative)
        }
        continue
      }
      if (!matcher(visible)) {
        continue
      }
      try {
        const safe = await paths.resolve(childAbsolute)
        const fileInfo = await stat(safe)
        entries.push('  '.repeat(depth) + '📄 ' + childRelative + ' (' + formatSize(fileInfo.size) + ')')
      } catch (error) {
        entries.push('  '.repeat(depth) + '❌ ' + childRelative + ': ' + errorMessage(error))
      }
    }
  }

  await collect(root, 0, '')
  if (entries.length === 0) {
    return "No items matching pattern '" + pattern + "' in " + directory
  }
  const header = 'Directory listing for: ' + root + '\n'
    + 'Pattern: ' + pattern + ' | Recursive: ' + recursive + ' | Hidden: ' + showHidden + '\n'
    + '-'.repeat(60) + '\n'
  return header + entries.join('\n') + (truncated ? '\n… (' + MAX_DIRECTORY_RESULTS + ' result limit reached)' : '')
}

/** Copy one workspace-contained file tree to another workspace-contained target. */
export async function copyFile(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const source = requiredString(inputs, 'source')
  const destination = requiredString(inputs, 'destination')
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const sourcePath = await paths.resolve(source)
  const destinationPath = await paths.resolve(destination)
  const sourceInfo = await requireExistingPath(sourcePath, source)
  if (sourcePath === destinationPath) {
    throw new ValidationError('destination', 'must differ from source', destination)
  }
  if ((await pathExists(destinationPath)) && !overwrite) {
    throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
  }
  await mkdir(dirname(destinationPath), { recursive: true })
  const checkedSource = await paths.recheck(sourcePath)
  const checkedDestination = await paths.recheck(destinationPath)
  await cp(checkedSource, checkedDestination, {
    dereference: false,
    errorOnExist: !overwrite,
    force: overwrite,
    preserveTimestamps: true,
    recursive: sourceInfo.isDirectory(),
  })
  const kind = sourceInfo.isDirectory() ? 'directory' : 'file'
  return 'Successfully copied ' + kind + ' ' + (await paths.relative(sourcePath))
    + ' to ' + (await paths.relative(destinationPath))
}

/** Move one workspace-contained file tree to another workspace-contained target. */
export async function moveFile(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const source = requiredString(inputs, 'source')
  const destination = requiredString(inputs, 'destination')
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const sourcePath = await paths.resolve(source)
  const destinationPath = await paths.resolve(destination)
  const sourceInfo = await requireExistingPath(sourcePath, source)
  if (sourcePath === destinationPath) {
    throw new ValidationError('destination', 'must differ from source', destination)
  }
  if (await pathExists(destinationPath)) {
    if (!overwrite) {
      throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
    }
    await rm(destinationPath, { force: true, recursive: true })
  }
  await mkdir(dirname(destinationPath), { recursive: true })
  // Re-validate both endpoints immediately before the move (see recheck).
  const checkedSource = await paths.recheck(sourcePath)
  const checkedDestination = await paths.recheck(destinationPath)
  // The existence check above is only a snapshot: POSIX rename replaces a
  // destination that appears in the gap silently. With overwrite=false the
  // destination is therefore RESERVED exclusively first, so the kernel — not a
  // check-then-act race — refuses a competing creator. The reservation matches
  // the payload kind: an empty FILE for file moves (the rename atomically
  // replaces it with the real bytes) and an empty DIRECTORY for directory moves
  // (a reserved empty file would make every directory rename fail ENOTDIR, and
  // no flag combination could move a directory to a fresh destination). The
  // rename then replaces either reservation atomically.
  let reserved = false
  if (!overwrite) {
    try {
      if (sourceInfo.isDirectory()) {
        await mkdir(checkedDestination)
      } else {
        writeFileSync(checkedDestination, '', { flag: 'wx' })
      }
      reserved = true
    } catch (error) {
      if (isAlreadyExists(error)) {
        throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
      }
      throw error
    }
  }
  try {
    await rename(checkedSource, checkedDestination)
  } catch (error) {
    if (!isCrossDevice(error)) {
      // A failed move must not leave the empty reservation behind posing as the
      // destination.
      if (reserved) await rm(checkedDestination, { force: true, recursive: true })
      throw error
    }
    // Cross-device moves cannot rename; fall back to copy+delete. The exclusive
    // reservation has to be lifted first (copy does not replace), and the copy's
    // own errorOnExist keeps refusing a destination someone else created in the
    // interim.
    if (reserved) await rm(checkedDestination, { force: true, recursive: true })
    await cp(checkedSource, checkedDestination, {
      dereference: false,
      errorOnExist: true,
      force: false,
      preserveTimestamps: true,
      recursive: sourceInfo.isDirectory(),
    })
    await rm(checkedSource, { force: true, recursive: sourceInfo.isDirectory() })
  }
  if (context?.sessionId) {
    fileStateTracker.forget(context.sessionId, checkedSource)
    fileStateTracker.forget(context.sessionId, checkedDestination)
  }
  return 'Successfully moved ' + (await paths.relative(sourcePath)) + ' to ' + (await paths.relative(destinationPath))
}

/** Delete a workspace-contained path while protecting the workspace root and large directories by default. */
export async function deleteFile(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const candidate = requiredString(inputs, 'path')
  const force = optionalBoolean(inputs, 'force', false)
  const target = await paths.resolve(candidate)
  const relativePath = await paths.relative(target)
  if (relativePath === '.') {
    throw new ValidationError('path', 'refuses to delete the workspace root', candidate)
  }
  const targetInfo = await requireExistingPath(target, candidate)
  if (targetInfo.isDirectory() && !force) {
    const count = await countDescendants(target, 11)
    if (count > 10) {
      throw new ValidationError(
        'path',
        'directory contains ' + count + '+ items; pass force=true to delete it',
        candidate,
      )
    }
  }
  // Re-validate containment immediately before the destructive operation (see recheck).
  const checkedTarget = await paths.recheck(target)
  if (targetInfo.isDirectory()) {
    await rm(checkedTarget, { force: false, recursive: true })
    if (context?.sessionId) fileStateTracker.forget(context.sessionId, checkedTarget)
    return 'Successfully deleted directory: ' + relativePath
  }
  await unlink(checkedTarget)
  if (context?.sessionId) fileStateTracker.forget(context.sessionId, checkedTarget)
  return 'Successfully deleted file: ' + relativePath
}

/** Return a human-readable porcelain Git status without allowing repository escapes. */
export async function gitStatus(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repo = await resolveRepository(inputs, paths)
  const output = await runGit(repo, ['status', '--porcelain=v1', '-b'])
  const lines = output.trimEnd().split('\n').filter(Boolean)
  if (lines.length === 0) {
    return 'Working directory clean'
  }
  const result: string[] = []
  for (const line of lines) {
    if (line.startsWith('##')) {
      result.push('Branch: ' + line.slice(3))
      continue
    }
    const status = line.slice(0, 2)
    const path = line.slice(3)
    result.push('  ' + describeGitStatus(status) + ': ' + path)
  }
  return result.join('\n')
}

/** Return a Git diff from a workspace-contained repository. */
export async function gitDiff(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repo = await resolveRepository(inputs, paths)
  const staged = optionalBoolean(inputs, 'staged', false)
  const contextLines = requireRange(optionalInteger(inputs, 'context_lines', 3), 'context_lines', 0, 100)
  const arguments_ = ['diff', '-U' + contextLines]
  if (staged) {
    arguments_.push('--staged')
  }
  const filePath = optionalString(inputs, 'file_path')
  if (filePath !== undefined) {
    arguments_.push('--', await repositoryRelativePath(filePath, repo, paths))
  }
  const output = await runGit(repo, arguments_)
  return output || 'No changes detected'
}

/** Check or apply a unified patch through direct Git argv execution. */
export async function gitApplyPatch(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const patch = requiredText(inputs, 'patch_content')
  const repo = await resolveRepository(inputs, paths)
  const checkOnly = optionalBoolean(inputs, 'check_only', false)
  // The repo only passed a lexical resolve; a patch path beneath an in-repo
  // symlink could write outside the workspace. Enumerate every file the patch
  // touches (including extended rename/copy/mode headers) and validate each
  // through the symlink-aware workspace resolver before Git sees the patch.
  const resolvedTargets: string[] = []
  for (const patchPath of extractPatchFilePaths(patch)) {
    resolvedTargets.push(await paths.resolve(join(repo, patchPath)))
  }
  const arguments_ = ['apply']
  if (checkOnly) {
    arguments_.push('--check')
  }
  await runGit(repo, arguments_, patch)
  if (!checkOnly && context?.sessionId) {
    for (const target of resolvedTargets) {
      fileStateTracker.forget(context.sessionId, target)
    }
  }
  return checkOnly ? 'Patch can be applied cleanly' : 'Patch applied successfully'
}

/**
 * Enumerate every file path a unified or extended Git patch touches, across
 * `diff --git`, `rename`/`copy`, and `---`/`+++` headers, while rejecting
 * symbolic-link mode patches (`120000`) and C-quoted paths.
 */
function extractPatchFilePaths(patch: string): string[] {
  const lines = patch.split('\n')
  const result: string[] = []
  let inHunk = false
  let hunkRemainingOld = 0
  let hunkRemainingNew = 0
  for (let index = 0; index < lines.length; index += 1) {
    const rawLine = lines[index] ?? ''
    const line = rawLine.replace(/\r$/, '')
    if (inHunk) {
      if (hunkRemainingOld === 0 && hunkRemainingNew === 0) {
        inHunk = false
      } else {
        const prefix = line[0]
        if (prefix === ' ') {
          hunkRemainingOld = Math.max(0, hunkRemainingOld - 1)
          hunkRemainingNew = Math.max(0, hunkRemainingNew - 1)
          continue
        }
        if (prefix === '-') {
          hunkRemainingOld = Math.max(0, hunkRemainingOld - 1)
          continue
        }
        if (prefix === '+') {
          hunkRemainingNew = Math.max(0, hunkRemainingNew - 1)
          continue
        }
        if (line === '\\ No newline at end of file') {
          continue
        }
        inHunk = false
      }
    }

    const hunkHeader = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line)
    if (hunkHeader) {
      hunkRemainingOld = hunkHeader[2] === undefined ? 1 : Number(hunkHeader[2])
      hunkRemainingNew = hunkHeader[4] === undefined ? 1 : Number(hunkHeader[4])
      inHunk = hunkRemainingOld > 0 || hunkRemainingNew > 0
      continue
    }

    // Creating or altering a Git symlink (`120000`) inside a multi-file patch lets
    // a later hunk write through the newly created link outside the workspace.
    if (/^(?:new file mode|deleted file mode|old mode|new mode)\s+120000$/.test(line)
      || /^index\s+[0-9a-f]+\.\.[0-9a-f]+\s+120000$/i.test(line)) {
      throw new ValidationError(
        'patch_content',
        'cannot create or modify symbolic links (mode 120000)',
        line,
      )
    }

    if (line.startsWith('diff --git ')) {
      for (const parsedPath of parseDiffGitHeaderPaths(line.slice('diff --git '.length))) {
        result.push(parsedPath)
      }
      continue
    }

    for (const headerPrefix of ['rename from ', 'rename to ', 'copy from ', 'copy to '] as const) {
      if (line.startsWith(headerPrefix)) {
        const normalized = normalizePatchHeaderPath(line.slice(headerPrefix.length), false)
        if (normalized !== undefined) result.push(normalized)
        break
      }
    }

    const next = (lines[index + 1] ?? '').replace(/\r$/, '')
    if (!line.startsWith('--- ') || !next.startsWith('+++ ')) {
      continue
    }
    for (const raw of [line.slice(4), next.slice(4)]) {
      const normalized = normalizePatchHeaderPath(raw.split('\t')[0] ?? raw, true)
      if (normalized !== undefined) result.push(normalized)
    }
    index += 1
  }
  return result
}

function parseDiffGitHeaderPaths(rest: string): string[] {
  if (rest.includes('"')) {
    throw new ValidationError(
      'patch_content',
      'contains a quoted file path that cannot be containment-checked; apply it manually',
      rest,
    )
  }
  if (!rest.startsWith('a/')) return []
  // Symmetric `a/<path> b/<path>` handles filenames with spaces unambiguously.
  if (rest.length >= 7 && (rest.length - 5) % 2 === 0) {
    const candidateLength = (rest.length - 5) / 2
    const candidate = rest.slice(2, 2 + candidateLength)
    if (`a/${candidate} b/${candidate}` === rest) {
      const normalized = normalizePatchHeaderPath(candidate, false)
      return normalized === undefined ? [] : [normalized]
    }
  }
  const splitIndex = rest.indexOf(' b/')
  if (splitIndex < 2) return []
  const left = normalizePatchHeaderPath(rest.slice(2, splitIndex), false)
  const right = normalizePatchHeaderPath(rest.slice(splitIndex + 3), false)
  return [left, right].filter((value): value is string => value !== undefined)
}

function normalizePatchHeaderPath(raw: string, stripAbPrefix: boolean): string | undefined {
  if (raw.startsWith('"')) {
    throw new ValidationError(
      'patch_content',
      'contains a quoted file path that cannot be containment-checked; apply it manually',
      raw,
    )
  }
  if (raw === '/dev/null') {
    return undefined
  }
  const name = stripAbPrefix && (raw.startsWith('a/') || raw.startsWith('b/'))
    ? raw.slice(2)
    : raw
  if (name === '/dev/null') {
    return undefined
  }
  if (name.startsWith('/')) {
    throw new ValidationError('patch_content', 'must use repository-relative paths, not absolute paths', raw)
  }
  return name
}

/** Return bounded Git history from a workspace-contained repository. */
export async function gitLog(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repo = await resolveRepository(inputs, paths)
  const maxCommits = requireRange(optionalInteger(inputs, 'max_commits', 10), 'max_commits', 1, 100)
  const oneline = optionalBoolean(inputs, 'oneline', true)
  const arguments_ = ['log', '-' + maxCommits]
  arguments_.push(oneline ? '--oneline' : '--pretty=format:%h - %an, %ar : %s')
  const filePath = optionalString(inputs, 'file_path')
  if (filePath !== undefined) {
    arguments_.push('--', await repositoryRelativePath(filePath, repo, paths))
  }
  const output = await runGit(repo, arguments_)
  return output || 'No commit history found'
}

/** Stage explicit workspace-contained files in a workspace-contained repository. */
export async function gitAdd(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const files = optionalStringArray(inputs, 'files')
  if (files.length === 0) {
    throw new ValidationError('files', 'must include at least one path', files)
  }
  const repo = await resolveRepository(inputs, paths)
  const relativeFiles = await Promise.all(files.map(filePath => repositoryRelativePath(filePath, repo, paths)))
  await runGit(repo, ['add', '--', ...relativeFiles])
  return 'Successfully staged ' + files.length + ' file(s)'
}

async function resolveRepository(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repoPath = optionalString(inputs, 'repo_path') ?? '.'
  const repo = await paths.resolve(repoPath)
  if (!(await isDirectory(repo))) {
    throw new ValidationError('repo_path', 'must refer to an existing workspace directory', repoPath)
  }
  return repo
}

async function repositoryRelativePath(
  candidate: string,
  repository: string,
  paths: WorkspacePathResolver,
): Promise<string> {
  const target = await paths.resolve(candidate)
  const result = relative(repository, target)
  if (!isWithin(repository, target)) {
    throw new ValidationError('file_path', 'must be inside repo_path', candidate)
  }
  return result || '.'
}

/**
 * Run one bounded git command inside a repository and collect its output.
 *
 * Exported so hosts that embed git flows share the exact bounded behavior, and
 * so the wedge regression tests can drive it directly with a stub `git`.
 *
 * The failure this survives: a git hook (or anything git backgrounds) keeps a
 * copy of stdout open after git itself is dead. Waiting on pipe EOF then waits
 * forever, which made the kill-on-timeout below a lie — the timer fired, the
 * direct child died, and the call sat on `.text()` indefinitely. Output is
 * collected through owned readers instead ({@link collectChildOutput}), so the
 * result lands once git exits whether or not anyone else still holds the pipe,
 * and a git that ignores SIGTERM meets SIGKILL after a short grace.
 */
export async function runGit(
  repository: string,
  arguments_: readonly string[],
  input?: string,
  timeoutMs: number = DEFAULT_GIT_TIMEOUT,
  /** Absolute path to the git binary; tests drive stubs through this. */
  executable: string = 'git',
): Promise<string> {
  let child: Bun.PipedSubprocess
  try {
    child = Bun.spawn([executable, ...arguments_], {
      cwd: repository,
      stdin: 'pipe',
      stderr: 'pipe',
      stdout: 'pipe',
      maxBuffer: MAX_GIT_OUTPUT * 4,
      // Detached on POSIX so the timeout's kill reaches hook helpers and
      // anything else git spawned, not just the git process itself.
      ...(process.platform !== 'win32' ? { detached: true } : {}),
    })
  } catch (error) {
    throw new ValidationError('git', errorMessage(error))
  }
  child.stdin.write(input ?? '')
  child.stdin.end()

  const collected = await collectChildOutput(child, {
    capacityChars: MAX_GIT_OUTPUT * 4,
    timeoutMs,
    ...(process.platform !== 'win32' ? { processGroupLeader: true } : {}),
  })
  if (collected.timedOut) {
    throw new ValidationError('git', 'command timed out after ' + timeoutMs + 'ms')
  }
  if (collected.exitCode !== 0) {
    throw new ValidationError('git', collected.stderr.trim() || 'git exited with code ' + collected.exitCode)
  }
  if (collected.stdout.length > MAX_GIT_OUTPUT) {
    return collected.stdout.slice(0, MAX_GIT_OUTPUT) + '\n…[truncated]…'
  }
  return collected.stdout
}

function describeGitStatus(status: string): string {
  const descriptions: Record<string, string> = {
    ' M': 'Modified (unstaged)',
    'A ': 'Added',
    'D ': 'Deleted',
    'M ': 'Modified (staged)',
    '??': 'Untracked',
    '!!': 'Ignored',
    'C ': 'Copied',
    'MM': 'Modified (staged and unstaged)',
    'R ': 'Renamed',
  }
  return descriptions[status] ?? status
}

/** Create a complete unified diff suitable for applyDiff or git apply. */
export function createDiff(inputs: JsonObject): string {
  const original = requiredText(inputs, 'original')
  const modified = requiredText(inputs, 'modified')
  const fileName = optionalString(inputs, 'file_name') || 'file.txt'
  const fromFile = optionalString(inputs, 'from_file') || fileName
  const toFile = optionalString(inputs, 'to_file') || fileName
  return createUnifiedDiff(original, modified, fromFile, toFile)
}

/** Apply one unified diff while checking every hunk line against the supplied original text. */
export function applyDiff(inputs: JsonObject): string {
  const original = requiredText(inputs, 'original')
  const diff = requiredText(inputs, 'diff')
  // Tolerate CRLF on either side: hunk context lines are compared without
  // line-ending bytes, and the result preserves the original's dominant EOL
  // so Windows checkouts are not rewritten to LF.
  const originalEol = dominantEol(original)
  const source = splitTextLines(normalizeLineEndings(original))
  const hunks = parseUnifiedDiff(normalizeLineEndings(diff))
  const output: SourceLine[] = []
  let sourceIndex = 0

  for (const hunk of hunks) {
    const hunkStart = hunk.oldStart === 0 ? 0 : hunk.oldStart - 1
    if (hunkStart < sourceIndex || hunkStart > source.length) {
      throw new ValidationError('diff', 'contains overlapping or out-of-range hunks')
    }
    output.push(...source.slice(sourceIndex, hunkStart))
    sourceIndex = hunkStart
    let oldCount = 0
    let newCount = 0
    for (const line of hunk.lines) {
      if (line.prefix === '+') {
        output.push({ hasNewline: line.hasNewline, text: line.text })
        newCount += 1
        continue
      }
      const sourceLine = source[sourceIndex]
      if (!sourceLine || sourceLine.text !== line.text || sourceLine.hasNewline !== line.hasNewline) {
        throw new ValidationError('diff', 'hunk context does not match original content')
      }
      sourceIndex += 1
      oldCount += 1
      if (line.prefix === ' ') {
        output.push(sourceLine)
        newCount += 1
      }
    }
    if (oldCount !== hunk.oldCount || newCount !== hunk.newCount) {
      throw new ValidationError('diff', 'hunk line counts do not match its header')
    }
  }
  output.push(...source.slice(sourceIndex))
  const result = joinSourceLines(output)
  return originalEol === '\r\n' ? result.replaceAll('\n', '\r\n') : result
}

/** Dominant line ending of a text blob: CRLF when any CRLF pair exists, else LF. */
function dominantEol(value: string): '\r\n' | '\n' {
  return value.includes('\r\n') ? '\r\n' : '\n'
}

/** Fold CRLF pairs to LF so line-oriented parsing/compare is EOL-agnostic. */
function normalizeLineEndings(value: string): string {
  return value.replaceAll('\r\n', '\n')
}

/**
 * The Myers trace keeps one frontier snapshot per edit-distance step, so memory grows
 * quadratically with the line counts; cap each side before building an in-memory diff.
 */
function exceedsDiffLimits(original: string, modified: string): boolean {
  if (original.length > MAX_DIFF_BYTES || modified.length > MAX_DIFF_BYTES) {
    return true
  }
  const originalLines = original.length === 0 ? 0 : original.split('\n').length
  const modifiedLines = modified.length === 0 ? 0 : modified.split('\n').length
  return originalLines > MAX_DIFF_LINES || modifiedLines > MAX_DIFF_LINES
}

export function createUnifiedDiff(original: string, modified: string, fromFile = 'file.txt', toFile = fromFile): string {
  if (exceedsDiffLimits(original, modified)) {
    throw new ValidationError(
      'diff',
      'inputs exceed the ' + MAX_DIFF_LINES + '-line or ' + MAX_DIFF_BYTES
        + '-byte diff limit; refusing to build an in-memory line diff',
    )
  }
  const before = splitTextLines(original)
  const after = splitTextLines(modified)
  const operations = myersDiff(before, after)
  if (operations.every(operation => operation.kind === ' ')) {
    return ''
  }

  const header = '--- a/' + normalizeDiffName(fromFile) + '\n'
    + '+++ b/' + normalizeDiffName(toFile) + '\n'
  const body: string[] = []
  for (const hunk of createDiffHunks(operations)) {
    body.push('@@ -' + formatRange(hunk.oldStart, hunk.oldCount)
      + ' +' + formatRange(hunk.newStart, hunk.newCount) + ' @@\n')
    for (const operation of hunk.operations) {
      body.push(operation.kind + operation.line.text + '\n')
      if (!operation.line.hasNewline) {
        body.push('\\ No newline at end of file\n')
      }
    }
  }
  return header + body.join('')
}

interface SourceLine {
  readonly hasNewline: boolean
  readonly text: string
}

interface DiffOperation {
  readonly kind: ' ' | '+' | '-'
  readonly line: SourceLine
}

interface ParsedPatchLine {
  hasNewline: boolean
  readonly prefix: ' ' | '+' | '-'
  readonly text: string
}

interface AnnotatedOperation {
  readonly newLine: number
  readonly oldLine: number
  readonly operation: DiffOperation
}

interface DiffHunk {
  readonly newCount: number
  readonly newStart: number
  readonly oldCount: number
  readonly oldStart: number
  readonly operations: readonly DiffOperation[]
}

interface ParsedHunk {
  readonly lines: ParsedPatchLine[]
  readonly newCount: number
  readonly oldCount: number
  readonly oldStart: number
}

function splitTextLines(value: string): SourceLine[] {
  if (value.length === 0) {
    return []
  }
  const parts = value.split('\n')
  const endsWithNewline = value.endsWith('\n')
  if (endsWithNewline) {
    parts.pop()
  }
  return parts.map((text, index) => ({
    hasNewline: endsWithNewline || index < parts.length - 1,
    text,
  }))
}

function joinSourceLines(lines: readonly SourceLine[]): string {
  return lines.map(line => line.text + (line.hasNewline ? '\n' : '')).join('')
}

function myersDiff(before: readonly SourceLine[], after: readonly SourceLine[]): DiffOperation[] {
  const maxDistance = before.length + after.length
  const trace: Map<number, number>[] = []
  let frontier = new Map<number, number>([[1, 0]])

  for (let distance = 0; distance <= maxDistance; distance += 1) {
    trace.push(new Map(frontier))
    for (let diagonal = -distance; diagonal <= distance; diagonal += 2) {
      const next = frontier.get(diagonal + 1) ?? Number.NEGATIVE_INFINITY
      const previous = frontier.get(diagonal - 1) ?? Number.NEGATIVE_INFINITY
      let beforeIndex = diagonal === -distance || (diagonal !== distance && previous < next)
        ? (frontier.get(diagonal + 1) ?? 0)
        : (frontier.get(diagonal - 1) ?? 0) + 1
      let afterIndex = beforeIndex - diagonal
      while (
        beforeIndex < before.length
        && afterIndex < after.length
        && sameLine(before[beforeIndex], after[afterIndex])
      ) {
        beforeIndex += 1
        afterIndex += 1
      }
      frontier.set(diagonal, beforeIndex)
      if (beforeIndex >= before.length && afterIndex >= after.length) {
        return backtrackMyers(trace, before, after)
      }
    }
  }
  throw new ValidationError('diff', 'could not construct a line diff')
}

function backtrackMyers(
  trace: readonly Map<number, number>[],
  before: readonly SourceLine[],
  after: readonly SourceLine[],
): DiffOperation[] {
  let beforeIndex = before.length
  let afterIndex = after.length
  const output: DiffOperation[] = []
  for (let distance = trace.length - 1; distance > 0; distance -= 1) {
    const frontier = trace[distance]
    if (!frontier) {
      throw new ValidationError('diff', 'diff trace is incomplete')
    }
    const diagonal = beforeIndex - afterIndex
    const previous = frontier.get(diagonal - 1) ?? Number.NEGATIVE_INFINITY
    const next = frontier.get(diagonal + 1) ?? Number.NEGATIVE_INFINITY
    const previousDiagonal = diagonal === -distance || (diagonal !== distance && previous < next)
      ? diagonal + 1
      : diagonal - 1
    const previousBeforeIndex = frontier.get(previousDiagonal) ?? 0
    const previousAfterIndex = previousBeforeIndex - previousDiagonal
    while (beforeIndex > previousBeforeIndex && afterIndex > previousAfterIndex) {
      const line = before[beforeIndex - 1]
      if (!line) {
        throw new ValidationError('diff', 'diff trace referenced a missing source line')
      }
      output.push({ kind: ' ', line })
      beforeIndex -= 1
      afterIndex -= 1
    }
    if (beforeIndex === previousBeforeIndex) {
      const line = after[afterIndex - 1]
      if (!line) {
        throw new ValidationError('diff', 'diff trace referenced a missing modified line')
      }
      output.push({ kind: '+', line })
      afterIndex -= 1
    } else {
      const line = before[beforeIndex - 1]
      if (!line) {
        throw new ValidationError('diff', 'diff trace referenced a missing source line')
      }
      output.push({ kind: '-', line })
      beforeIndex -= 1
    }
  }
  while (beforeIndex > 0 && afterIndex > 0) {
    const line = before[beforeIndex - 1]
    if (!line) {
      throw new ValidationError('diff', 'diff trace referenced a missing source line')
    }
    output.push({ kind: ' ', line })
    beforeIndex -= 1
    afterIndex -= 1
  }
  while (beforeIndex > 0) {
    const line = before[beforeIndex - 1]
    if (!line) {
      throw new ValidationError('diff', 'diff trace referenced a missing source line')
    }
    output.push({ kind: '-', line })
    beforeIndex -= 1
  }
  while (afterIndex > 0) {
    const line = after[afterIndex - 1]
    if (!line) {
      throw new ValidationError('diff', 'diff trace referenced a missing modified line')
    }
    output.push({ kind: '+', line })
    afterIndex -= 1
  }
  return output.reverse()
}

function parseUnifiedDiff(value: string): ParsedHunk[] {
  const rows = value.split('\n')
  const hunks: ParsedHunk[] = []
  let index = 0
  let sawHunk = false
  while (index < rows.length) {
    const row = rows[index] ?? ''
    if (!row.startsWith('@@')) {
      if (sawHunk && (row.startsWith('diff --git ') || row.startsWith('--- ') || row.startsWith('+++ '))) {
        throw new ValidationError('diff', 'must contain only one file')
      }
      index += 1
      continue
    }
    sawHunk = true
    const header = row.match(/^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/)
    if (!header) {
      throw new ValidationError('diff', 'contains an invalid unified-diff hunk header', row)
    }
    const oldStart = Number(header[1])
    const oldCount = header[2] === undefined ? 1 : Number(header[2])
    const newCount = header[4] === undefined ? 1 : Number(header[4])
    const lines: ParsedPatchLine[] = []
    index += 1
    while (index < rows.length) {
      const body = rows[index] ?? ''
      if (body.startsWith('@@')) {
        break
      }
      if (body === '' && index === rows.length - 1) {
        index += 1
        break
      }
      if (body === '\\ No newline at end of file') {
        const previous = lines[lines.length - 1]
        if (!previous) {
          throw new ValidationError('diff', 'has a newline marker without a preceding patch line')
        }
        previous.hasNewline = false
        index += 1
        continue
      }
      const prefix = body.charAt(0)
      if (prefix !== ' ' && prefix !== '+' && prefix !== '-') {
        throw new ValidationError('diff', 'contains an invalid unified-diff body line', body)
      }
      lines.push({ hasNewline: true, prefix, text: body.slice(1) })
      index += 1
    }
    hunks.push({ lines, newCount, oldCount, oldStart })
  }
  if (hunks.length === 0) {
    throw new ValidationError('diff', 'does not contain a unified-diff hunk')
  }
  return hunks
}

function sameLine(left: SourceLine | undefined, right: SourceLine | undefined): boolean {
  return left !== undefined && right !== undefined && left.text === right.text && left.hasNewline === right.hasNewline
}

function formatRange(start: number, count: number): string {
  if (count === 0) {
    return Math.max(0, start) + ',0'
  }
  return count === 1 ? String(start) : start + ',' + count
}

function normalizeDiffName(value: string): string {
  const normalized = value.replaceAll('\\', '/').replace(/^\/+/, '')
  return normalized || 'file.txt'
}

function createDiffHunks(operations: readonly DiffOperation[], context = 3): DiffHunk[] {
  const annotated = annotateOperations(operations)
  const changed = annotated
    .map((value, index) => value.operation.kind === ' ' ? -1 : index)
    .filter(index => index >= 0)
  if (changed.length === 0) {
    return []
  }

  const ranges: Array<{ end: number; start: number }> = []
  for (const index of changed) {
    const start = Math.max(0, index - context)
    const end = Math.min(annotated.length, index + context + 1)
    const latest = ranges[ranges.length - 1]
    if (latest && start <= latest.end) {
      latest.end = Math.max(latest.end, end)
    } else {
      ranges.push({ end, start })
    }
  }

  return ranges.map(range => {
    const members = annotated.slice(range.start, range.end)
    const first = members[0]
    if (!first) {
      throw new ValidationError('diff', 'could not construct a unified-diff hunk')
    }
    const hunkOperations = members.map(member => member.operation)
    const oldCount = hunkOperations.filter(operation => operation.kind !== '+').length
    const newCount = hunkOperations.filter(operation => operation.kind !== '-').length
    return {
      newCount,
      newStart: newCount === 0 ? first.newLine - 1 : first.newLine,
      oldCount,
      oldStart: oldCount === 0 ? first.oldLine - 1 : first.oldLine,
      operations: hunkOperations,
    }
  })
}

function annotateOperations(operations: readonly DiffOperation[]): AnnotatedOperation[] {
  let oldLine = 1
  let newLine = 1
  return operations.map(operation => {
    const annotated = { newLine, oldLine, operation }
    if (operation.kind !== '+') {
      oldLine += 1
    }
    if (operation.kind !== '-') {
      newLine += 1
    }
    return annotated
  })
}

/** Find and replace text in one workspace file, optionally preserving a sibling backup. */
export async function findAndReplace(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const search = requiredString(inputs, 'search')
  const replacement = requiredText(inputs, 'replace')
  const regex = optionalBoolean(inputs, 'regex', false)
  const caseSensitive = optionalBoolean(inputs, 'case_sensitive', true)
  const backup = optionalBoolean(inputs, 'backup', true)
  const target = await paths.resolve(filePath)
  await requireRegularFile(target, filePath)

  // Validate the model-supplied regex before any workspace mutation, including the backup write.
  let pattern: RegExp | undefined
  if (regex) {
    try {
      pattern = new RegExp(search, caseSensitive ? 'g' : 'gi')
    } catch (error) {
      throw new ValidationError(
        'search',
        'must be a valid JavaScript regular expression: ' + errorMessage(error),
        search,
      )
    }
    assertSafeRegexPattern(search)
  }

  const backupPath = backup ? await paths.resolve(filePath + '.bak') : undefined
  const relativePath = await paths.relative(target)
  // Last await before the guarded region; the backup, the substitution and the write
  // all see the same bytes, so the backup can never record a state that was not replaced.
  const checkedTarget = await paths.recheck(target)
  const checkedBackup = backupPath === undefined ? undefined : await paths.recheck(backupPath)

  let count = 0
  let backupWritten = false
  const written = guardedWrite({
    absolutePath: checkedTarget,
    displayPath: filePath,
    mode: 'targeted',
    sessionId: context?.sessionId,
    toolName: 'find_and_replace',
    transform: content => {
      if (pattern !== undefined && content.length > MAX_REGEX_SUBJECT_BYTES) {
        // A synchronous regex cannot be timed out; cap the subject size so catastrophic
        // backtracking cannot freeze the single-threaded daemon.
        throw new ValidationError(
          'file_path',
          'is ' + content.length + ' characters, exceeding the ' + MAX_REGEX_SUBJECT_BYTES
            + '-character regex subject limit; use literal mode or a smaller file',
          filePath,
        )
      }
      let next: string
      if (pattern !== undefined) {
        count = [...content.matchAll(pattern)].length
        // A function replacer keeps $-sequences in the replacement literal,
        // consistent with the literal search modes below.
        next = content.replace(pattern, () => replacement)
      } else {
        // Literal modes: a model supplies LF-only search text even for CRLF
        // files. Retry with the file's dominant EOL, and write the replacement
        // back in that EOL so Windows checkouts are not converted to LF.
        const fileEol = dominantEol(content)
        const effectiveSearch =
          fileEol === '\r\n' && search.includes('\n') && !content.includes(search)
            ? normalizeLineEndings(search).replaceAll('\n', fileEol)
            : search
        const effectiveReplacement =
          fileEol === '\r\n' ? normalizeLineEndings(replacement).replaceAll('\n', fileEol) : replacement
        if (caseSensitive) {
          count = content.split(effectiveSearch).length - 1
          next = content.replaceAll(effectiveSearch, () => effectiveReplacement)
        } else {
          const literalPattern = new RegExp(escapeRegularExpression(effectiveSearch), 'gi')
          next = content.replace(literalPattern, () => {
            count += 1
            return effectiveReplacement
          })
        }
      }
      if (checkedBackup !== undefined && next !== content) {
        writeFileSync(checkedBackup, content)
        backupWritten = true
      }
      return next
    },
  })
  const backupMessage = !backupWritten || checkedBackup === undefined ? '' : ' (backup saved as ' + basename(checkedBackup) + ')'
  return withStaleNotice(
    written.staleNotice,
    'Replaced ' + count + ' occurrence(s) in ' + relativePath + backupMessage,
  )
}

/**
 * Best-effort rejection of catastrophic-backtracking regex shapes before the
 * pattern runs synchronously on the daemon thread. A synchronous RegExp cannot
 * be timed out, so this documented heuristic rejects:
 *   1. patterns longer than MAX_REGEX_PATTERN_CHARS;
 *   2. an unbounded quantifier (*, +, {n,}) applied to a group that already
 *      contains a quantifier, e.g. (a+)+, (\w*)*, or (a?)+ (nested
 *      quantifiers); bounded outer quantifiers such as (https?://)? stay legal; and
 *   3. two adjacent unbounded wildcard quantifiers, e.g. .*.* or .+.* — the
 *      dot matches anything, so the atoms always overlap.
 * The heuristic is intentionally conservative and incomplete: overlapping
 * character classes such as [a-z]+[a-z]+$ are not detected. Rejected patterns
 * can be rewritten as a literal search or a more specific regex.
 */
function assertSafeRegexPattern(pattern: string): void {
  if (pattern.length > MAX_REGEX_PATTERN_CHARS) {
    throw new ValidationError(
      'search',
      'must be at most ' + MAX_REGEX_PATTERN_CHARS + ' characters in regex mode',
      pattern,
    )
  }
  const groupStack: boolean[] = []
  let previousAtomDotUnbounded = false
  let index = 0
  const noteQuantifier = (): void => {
    if (groupStack.length > 0) {
      groupStack[groupStack.length - 1] = true
    }
  }
  while (index < pattern.length) {
    const char = pattern[index] ?? ''
    if (char === '\\') {
      index += 2
      previousAtomDotUnbounded = false
      const quantifier = readRegexQuantifier(pattern, index)
      if (quantifier !== undefined) {
        noteQuantifier()
        index = quantifier.next
      }
      continue
    }
    if (char === '[') {
      index = skipRegexCharacterClass(pattern, index)
      previousAtomDotUnbounded = false
      const quantifier = readRegexQuantifier(pattern, index)
      if (quantifier !== undefined) {
        noteQuantifier()
        index = quantifier.next
      }
      continue
    }
    if (char === '(') {
      groupStack.push(false)
      previousAtomDotUnbounded = false
      index += 1
      continue
    }
    if (char === ')') {
      const hadInnerQuantifier = groupStack.pop() ?? false
      index += 1
      const quantifier = readRegexQuantifier(pattern, index)
      if (quantifier !== undefined) {
        if (hadInnerQuantifier && quantifier.unbounded) {
          throw new ValidationError(
            'search',
            'must not apply an unbounded quantifier to a group that already contains a quantifier'
              + ' (catastrophic-backtracking risk)',
            pattern,
          )
        }
        noteQuantifier()
        index = quantifier.next
      }
      previousAtomDotUnbounded = false
      continue
    }
    const isDot = char === '.'
    index += 1
    const quantifier = readRegexQuantifier(pattern, index)
    if (quantifier !== undefined) {
      noteQuantifier()
      if (isDot && quantifier.unbounded) {
        if (previousAtomDotUnbounded) {
          throw new ValidationError(
            'search',
            'must not place adjacent unbounded wildcard quantifiers (catastrophic-backtracking risk)',
            pattern,
          )
        }
        previousAtomDotUnbounded = true
      } else {
        previousAtomDotUnbounded = false
      }
      index = quantifier.next
    } else {
      previousAtomDotUnbounded = false
    }
  }
}

/** Read a `*`, `+`, `?`, or `{m,n}` quantifier at index, skipping a lazy `?` suffix. */
function readRegexQuantifier(
  pattern: string,
  index: number,
): { readonly next: number; readonly unbounded: boolean } | undefined {
  const char = pattern[index]
  if (char === '*' || char === '+') {
    return { next: index + 1 + (pattern[index + 1] === '?' ? 1 : 0), unbounded: true }
  }
  if (char === '?') {
    return { next: index + 1 + (pattern[index + 1] === '?' ? 1 : 0), unbounded: false }
  }
  if (char === '{') {
    const match = /^\{(\d+)(?:,(\d*))?\}/.exec(pattern.slice(index))
    if (match === null) {
      return undefined
    }
    // {n} and {n,m} are bounded; {n,} is unbounded.
    const unbounded = match[0].includes(',') && match[2] === ''
    return { next: index + match[0].length + (pattern[index + match[0].length] === '?' ? 1 : 0), unbounded }
  }
  return undefined
}

/** Return the index just past the character class that opens at start. */
function skipRegexCharacterClass(pattern: string, start: number): number {
  let index = start + 1
  if (pattern[index] === '^') index += 1
  if (pattern[index] === ']') index += 1
  while (index < pattern.length && pattern[index] !== ']') {
    index += pattern[index] === '\\' ? 2 : 1
  }
  return Math.min(index + 1, pattern.length)
}

/** Analyze basic structural features of Python, JavaScript/TypeScript, Java, and common source files. */
export async function analyzeCodeStructure(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const target = await paths.resolve(filePath)
  await requireRegularFile(target, filePath)
  const text = await Bun.file(target).text()
  const lines = text.split('\n')
  if (text.endsWith('\n')) {
    lines.pop()
  }
  const language = detectLanguage(filePath)
  const analysis: CodeAnalysis = {
    blankLines: 0,
    classes: [],
    comments: 0,
    functions: [],
    imports: [],
  }
  if (language === 'Python') {
    analyzePython(lines, analysis)
  } else if (language === 'JavaScript' || language === 'TypeScript') {
    analyzeJavaScript(lines, analysis)
  } else if (language === 'Java') {
    analyzeJava(lines, analysis)
  } else {
    analyzeGeneric(lines, analysis)
  }

  const output = [
    'Code Structure Analysis: ' + basename(target),
    'Language: ' + language,
    'Total Lines: ' + lines.length,
    'Blank Lines: ' + analysis.blankLines,
    'Comment Lines: ' + analysis.comments,
    'Code Lines: ' + (lines.length - analysis.blankLines - analysis.comments),
  ]
  appendAnalysisSection(output, 'Imports', analysis.imports, 10)
  appendAnalysisSection(output, 'Classes', analysis.classes)
  appendAnalysisSection(output, 'Functions', analysis.functions, 20)
  return output.join('\n')
}

/** Detect a display language from an extension or filename. */
export function detectLanguage(fileNameOrExtension: string): string {
  const extension = fileNameOrExtension.startsWith('.') && !fileNameOrExtension.includes('/')
    ? fileNameOrExtension.toLowerCase()
    : extname(fileNameOrExtension).toLowerCase()
  const languages: Record<string, string> = {
    '.bash': 'Bash',
    '.c': 'C',
    '.cc': 'C++',
    '.cpp': 'C++',
    '.cs': 'C#',
    '.css': 'CSS',
    '.go': 'Go',
    '.h': 'C/C++ Header',
    '.html': 'HTML',
    '.java': 'Java',
    '.jl': 'Julia',
    '.js': 'JavaScript',
    '.jsx': 'JavaScript',
    '.json': 'JSON',
    '.kt': 'Kotlin',
    '.m': 'MATLAB',
    '.md': 'Markdown',
    '.php': 'PHP',
    '.py': 'Python',
    '.r': 'R',
    '.rb': 'Ruby',
    '.rs': 'Rust',
    '.scala': 'Scala',
    '.scss': 'SCSS',
    '.sh': 'Shell',
    '.sql': 'SQL',
    '.swift': 'Swift',
    '.ts': 'TypeScript',
    '.tsx': 'TypeScript',
    '.xml': 'XML',
    '.yaml': 'YAML',
    '.yml': 'YAML',
  }
  return languages[extension] ?? 'Unknown'
}

interface CodeAnalysis {
  readonly classes: string[]
  readonly functions: string[]
  readonly imports: string[]
  blankLines: number
  comments: number
}

function analyzePython(lines: readonly string[], analysis: CodeAnalysis): void {
  let inDocstring: '"' | "'" | undefined
  for (const line of lines) {
    const stripped = line.trim()
    if (!stripped) {
      analysis.blankLines += 1
      continue
    }
    if (inDocstring !== undefined) {
      analysis.comments += 1
      if (stripped.includes(inDocstring.repeat(3))) {
        inDocstring = undefined
      }
      continue
    }
    if (stripped.startsWith('#')) {
      analysis.comments += 1
      continue
    }
    if (stripped.startsWith('"""') || stripped.startsWith("'''")) {
      analysis.comments += 1
      const quote = stripped.charAt(0) as '"' | "'"
      if (stripped.indexOf(quote.repeat(3), 3) < 0) {
        inDocstring = quote
      }
      continue
    }
    if (stripped.startsWith('import ') || stripped.startsWith('from ')) {
      analysis.imports.push(stripped)
      continue
    }
    const classMatch = stripped.match(/^class\s+([A-Za-z_]\w*)/)
    if (classMatch?.[1]) {
      analysis.classes.push(classMatch[1])
      continue
    }
    const functionMatch = stripped.match(/^(?:async\s+)?def\s+([A-Za-z_]\w*)/)
    if (functionMatch?.[1]) {
      analysis.functions.push(functionMatch[1])
    }
  }
}

function analyzeJavaScript(lines: readonly string[], analysis: CodeAnalysis): void {
  let inBlockComment = false
  for (const line of lines) {
    const stripped = line.trim()
    if (!stripped) {
      analysis.blankLines += 1
      continue
    }
    if (inBlockComment || stripped.startsWith('/*') || stripped.startsWith('*')) {
      analysis.comments += 1
      inBlockComment = !stripped.includes('*/')
      continue
    }
    if (stripped.startsWith('//')) {
      analysis.comments += 1
      continue
    }
    if (/^(?:import|export\s+[^=]+\s+from)\b/.test(stripped) || /\brequire\s*\(/.test(stripped)) {
      analysis.imports.push(stripped)
    }
    const classMatch = stripped.match(/(?:^|\s)class\s+([A-Za-z_$][\w$]*)/)
    if (classMatch?.[1]) {
      analysis.classes.push(classMatch[1])
    }
    const functionMatch = stripped.match(/(?:^|\s)(?:async\s+)?function\s+([A-Za-z_$][\w$]*)/)
      ?? stripped.match(/(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>/)
      ?? stripped.match(/(?:^|\s)([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{/)
    if (functionMatch?.[1] && !['catch', 'for', 'if', 'switch', 'while'].includes(functionMatch[1])) {
      analysis.functions.push(functionMatch[1])
    }
  }
}

function analyzeJava(lines: readonly string[], analysis: CodeAnalysis): void {
  let inBlockComment = false
  for (const line of lines) {
    const stripped = line.trim()
    if (!stripped) {
      analysis.blankLines += 1
      continue
    }
    if (inBlockComment || stripped.startsWith('/*') || stripped.startsWith('*')) {
      analysis.comments += 1
      inBlockComment = !stripped.includes('*/')
      continue
    }
    if (stripped.startsWith('//')) {
      analysis.comments += 1
      continue
    }
    if (stripped.startsWith('import ')) {
      analysis.imports.push(stripped)
    }
    const classMatch = stripped.match(/\bclass\s+([A-Za-z_$][\w$]*)/)
    if (classMatch?.[1]) {
      analysis.classes.push(classMatch[1])
    }
    const functionMatch = stripped.match(
      /(?:public|private|protected|static|final|synchronized|\s)+[\w<>\[\], ?]+\s+([A-Za-z_$][\w$]*)\s*\(/,
    )
    if (functionMatch?.[1] && !['catch', 'for', 'if', 'switch', 'while'].includes(functionMatch[1])) {
      analysis.functions.push(functionMatch[1])
    }
  }
}

function analyzeGeneric(lines: readonly string[], analysis: CodeAnalysis): void {
  for (const line of lines) {
    const stripped = line.trim()
    if (!stripped) {
      analysis.blankLines += 1
    } else if (stripped.startsWith('#') || stripped.startsWith('//') || stripped.startsWith('/*')) {
      analysis.comments += 1
    }
  }
}

function appendAnalysisSection(
  output: string[],
  title: string,
  values: readonly string[],
  limit = Number.MAX_SAFE_INTEGER,
): void {
  if (values.length === 0) {
    return
  }
  output.push('\n' + title + ' (' + values.length + '):')
  for (const value of values.slice(0, limit)) {
    output.push('  • ' + value)
  }
}

function optionalNullableInteger(inputs: JsonObject, name: string, defaultValue: number): number {
  const value = inputs[name]
  if (value === undefined || value === null) {
    return defaultValue
  }
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new ValidationError(name, 'must be an integer or null', value)
  }
  return value
}

function requiredText(inputs: JsonObject, name: string): string {
  const value = inputs[name]
  if (typeof value !== 'string') {
    throw new ValidationError(name, 'must be a string', value)
  }
  return value
}

async function requireRegularFile(path: string, input: string): Promise<void> {
  const info = await requireExistingPath(path, input)
  if (!info.isFile()) {
    throw new ValidationError('file_path', 'must refer to an existing regular file', input)
  }
}

async function requireExistingPath(path: string, input: string) {
  try {
    return await lstat(path)
  } catch (error) {
    if (isNotFound(error)) {
      throw new ValidationError('path', 'was not found in the workspace', input)
    }
    throw error
  }
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await lstat(path)
    return true
  } catch (error) {
    if (isNotFound(error)) {
      return false
    }
    throw error
  }
}

async function isDirectory(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory()
  } catch (error) {
    if (isNotFound(error)) {
      return false
    }
    throw error
  }
}

async function countDescendants(directory: string, maximum: number): Promise<number> {
  let count = 0
  const collect = async (current: string): Promise<void> => {
    if (count >= maximum) {
      return
    }
    const entries = await readdir(current, { withFileTypes: true })
    for (const entry of entries) {
      count += 1
      if (count >= maximum) {
        return
      }
      if (entry.isDirectory()) {
        await collect(resolve(current, entry.name))
      }
    }
  }
  await collect(directory)
  return count
}

function globMatcher(pattern: string): (candidate: string) => boolean {
  const normalized = pattern.replaceAll('\\', '/')
  let source = '^'
  for (let index = 0; index < normalized.length; index += 1) {
    const character = normalized.charAt(index)
    if (character === '*') {
      if (normalized.charAt(index + 1) === '*') {
        index += 1
        if (normalized.charAt(index + 1) === '/') {
          index += 1
          source += '(?:.*/)?'
        } else {
          source += '.*'
        }
      } else {
        source += '[^/]*'
      }
      continue
    }
    if (character === '?') {
      source += '[^/]'
      continue
    }
    source += escapeRegularExpression(character)
  }
  const expression = new RegExp(source + '$')
  return candidate => expression.test(candidate.replaceAll('\\', '/'))
}

function escapeRegularExpression(value: string): string {
  const special = new Set(['\\', '^', '$', '.', '|', '?', '*', '+', '(', ')', '[', ']', '{', '}'])
  return [...value].map(character => special.has(character) ? '\\' + character : character).join('')
}

function formatSize(size: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let remaining = size
  for (const unit of units) {
    if (remaining < 1024 || unit === 'TB') {
      return remaining.toFixed(1) + unit
    }
    remaining /= 1024
  }
  return remaining.toFixed(1) + 'TB'
}

function isWithin(root: string, candidate: string): boolean {
  const fromRoot = relative(root, candidate)
  return fromRoot === ''
    || (!fromRoot.startsWith('..' + sep) && fromRoot !== '..' && !fromRoot.startsWith(sep))
}

function isNotFound(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'ENOENT'
}

function isAlreadyExists(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'EEXIST'
}

function isCrossDevice(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && error.code === 'EXDEV'
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}
