// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { cp, lstat, mkdir, readdir, rename, rm, stat, unlink, writeFile as writeFileAsync } from 'node:fs/promises'
import { basename, dirname, extname, join, relative, resolve } from 'node:path'

import { isAlreadyExistsError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { ToolRegistry, type ToolCapabilities } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import type { FileToolContext } from './fileState.js'
import { fileStateTracker, guardedCreateAsync, guardedWriteAsync, recordFileRead, withStaleNotice } from './fileState.js'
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
  optionalNullableInteger,
  optionalString,
  optionalStringArray,
  requireRange,
  requiredString,
  requiredText,
} from './inputs.js'
import { isDirectory, isEnoent, isWithinRoot, pathExists, WorkspacePathResolver } from './pathSafety.js'
import { collectChildOutput } from './processOutput.js'
import { sArr, sBool, sInt, sStr, toolDef } from './schemaKit.js'

export const DEFAULT_READ_LINE_LIMIT = 400
const DEFAULT_GIT_TIMEOUT = 30_000
const MAX_GIT_OUTPUT = 200_000
const MAX_DIRECTORY_DEPTH = 100
const MAX_DIRECTORY_RESULTS = 10_000
const MAX_DIFF_LINES = 1_000
const MAX_DIFF_BYTES = 500_000
const MAX_REGEX_SUBJECT_BYTES = 1_000_000
const MAX_REGEX_PATTERN_CHARS = 256

export const CODING_READ_FILE_DEFINITION: ToolDefinition = toolDef(
  'read_file',
  `Read an inclusive, one-indexed line range of one UTF-8 text file. file_path is workspace-relative; an absolute path inside the workspace also resolves, anything outside it is refused. Every returned line is prefixed with its right-aligned line number, a space, a pipe, and a space ("   12 | code"); strip that prefix before reusing the text as a search string or as replacement content. Defaults to ${DEFAULT_READ_LINE_LIMIT} lines from start_line and reports the start_line to continue from; end_line=-1 reads from start_line (default 1) through EOF under the whole-file limit. The numbered text is capped at ${MAX_READ_WINDOW_CHARS} characters. Default file-size limits are ${DEFAULT_MAX_READ_FILE_BYTES} bytes for end_line=-1 and ${MAX_WINDOWED_READ_FILE_BYTES} bytes for windows. Both are errors, not truncation. An empty range returns a notice; a nonempty read records the file state for later session edits. A file with very long lines (minified bundles, single-line JSON, lockfiles) can exceed the character ceiling on a single line, so locate what you need with GrepTool instead of paging. A missing file is a normal recoverable outcome — confirm the path with list_directory rather than retrying the same read. A directory is not readable here; use list_directory.`,
  {
    file_path: sStr('Workspace-relative file path.'),
    start_line: sInt('First one-indexed line to include.', { default: 1 }),
    end_line: sInt(`Last inclusive line. Omit for a ${DEFAULT_READ_LINE_LIMIT}-line chunk; use -1 for a full read, which is still subject to the character ceiling.`),
  },
  ['file_path'],
)

export const CODING_WRITE_FILE_DEFINITION: ToolDefinition = toolDef(
  'write_file',
  'Write one workspace file from complete UTF-8 content and return a capped unified diff of what changed (the diff shows up to 60 lines; it is skipped if either version exceeds 1000 lines or 500000 UTF-16 code units). Read before overwriting: session freshness checks can refuse an unread or stale target. content is the whole file, never a patch, so replacing an existing file requires overwrite=true and discards everything not repeated in content — for a targeted change to a file that already exists, use find_and_replace after reading it. file_path is workspace-relative; an absolute path inside the workspace also resolves, anything outside it is refused. Missing parent directories are created unless create_dirs=false, and an existing directory at the target path is an error rather than an overwrite.',
  {
    file_path: sStr('Workspace-relative destination path.'),
    content: sStr('Complete UTF-8 content to write.'),
    create_dirs: sBool(undefined, { default: true }),
    overwrite: sBool('Allow replacing an existing regular file.', { default: false }),
  },
  ['file_path', 'content'],
)

export const LIST_DIRECTORY_DEFINITION: ToolDefinition = toolDef(
  'list_directory',
  'List an existing workspace directory (default .); files and missing paths are errors. By default only immediate, non-hidden entries are listed. Set show_hidden to include dot entries. With recursive=true, pattern matches relative paths: * (default) cannot cross /, so use ** for all depths. max_depth counts descents below the starting directory (default 3, range 0–100). Directory links are not traversed. Stops after 10000 results.',
  {
    directory: sStr('Workspace-relative directory.', { default: '.' }),
    pattern: sStr('Glob pattern such as *.ts or **/*.ts.', { default: '*' }),
    recursive: sBool(undefined, { default: false }),
    show_hidden: sBool(undefined, { default: false }),
    max_depth: sInt(undefined, { default: 3 }),
  },
)

export const COPY_FILE_DEFINITION: ToolDefinition = toolDef(
  'copy_file',
  'Copy an existing workspace file or directory tree to the exact destination path, creating missing parents. An identical path is refused. overwrite defaults to false and rejects existing destinations. With overwrite=true, files can be replaced and directories merge: unrelated destination entries are not removed.',
  { source: sStr('Workspace-relative source path.'), destination: sStr('Workspace-relative destination path.'), overwrite: sBool(undefined, { default: false }) },
  ['source', 'destination'],
)

export const MOVE_FILE_DEFINITION: ToolDefinition = toolDef(
  'move_file',
  'Move an existing workspace file or directory tree to a different destination path, creating missing parents. Existing destinations are refused unless overwrite=true. Unlike copy_file, overwrite removes the entire destination BEFORE moving, even if the move later fails; directories do not merge. Cross-device moves copy then delete.',
  { source: sStr('Workspace-relative source path.'), destination: sStr('Workspace-relative destination path.'), overwrite: sBool(undefined, { default: false }) },
  ['source', 'destination'],
)

export const DELETE_FILE_DEFINITION: ToolDefinition = toolDef(
  'delete_file',
  'Permanently delete an existing workspace path. Files and directories with up to 10 descendants are removed without force, including their contents. Larger trees require force=true (default false). force does not ignore a missing path or permit deleting the workspace root. List or read the path first; there is no undo.',
  { path: sStr('Workspace-relative path to delete.'), force: sBool(undefined, { default: false }) },
  ['path'],
)

export const GIT_STATUS_DEFINITION: ToolDefinition = toolDef(
  'git_status',
  'Run git status --porcelain=v1 -b from repo_path (default .), an existing workspace directory. Returns a Branch line and human-readable change labels, not raw porcelain; a clean repository normally still has a branch line. Git may refresh its index. Git commands time out after 30 seconds; stdout is capped at 200000 characters.',
  { repo_path: sStr(undefined, { default: '.' }) },
)

export const GIT_DIFF_DEFINITION: ToolDefinition = toolDef(
  'git_diff',
  'Show unstaged tracked changes by default, or staged changes with staged=true. Run in repo_path (default .); optional file_path resolves from the workspace, not repo_path, and must be inside it. context_lines is 0–100 (default 3). Empty output returns No changes detected. Git may use configured diff helpers; output is capped at 200000 characters.',
  {
    repo_path: sStr(undefined, { default: '.' }),
    file_path: sStr('Optional file inside repo_path.'),
    staged: sBool(undefined, { default: false }),
    context_lines: sInt(undefined, { default: 3 }),
  },
)

export const GIT_APPLY_PATCH_DEFINITION: ToolDefinition = toolDef(
  'git_apply_patch',
  'Pass patch_content (the patch text, not a filename) to git apply in repo_path, an existing workspace directory (default .). By default this changes working-tree files without staging them. Set check_only=true to check applicability without applying. Symlink mode changes are refused; Git failures are errors, not success messages.',
  { patch_content: sStr(), repo_path: sStr(undefined, { default: '.' }), check_only: sBool(undefined, { default: false }) },
  ['patch_content'],
)

export const GIT_LOG_DEFINITION: ToolDefinition = toolDef(
  'git_log',
  'List commits from HEAD in repo_path (default .), up to max_commits (default 10, range 1–100). oneline defaults to true; false includes abbreviated hash, author, relative age and subject, not the full message. Optional file_path is workspace-relative and must be inside repo_path. A Git error such as an unborn HEAD is not an empty history.',
  {
    repo_path: sStr(undefined, { default: '.' }),
    max_commits: sInt(undefined, { default: 10 }),
    oneline: sBool(undefined, { default: true }),
    file_path: sStr('Optional file inside repo_path.'),
  },
)

export const GIT_ADD_DEFINITION: ToolDefinition = toolDef(
  'git_add',
  'Stage changes with git add in repo_path (default .). files must contain at least one path; paths are resolved from the workspace and must be within repo_path. Directory arguments can stage a whole subtree, including deletions. The reported count is supplied paths, not changed files. Does not commit; Git errors are reported.',
  { files: sArr(sStr(), undefined, { minItems: 1 }), repo_path: sStr(undefined, { default: '.' }) },
  ['files'],
)

export const CREATE_DIFF_DEFINITION: ToolDefinition = toolDef(
  'create_diff',
  'Compare original and modified text in memory, not files. file_name (default file.txt) labels both sides unless from_file or to_file overrides that side. Identical inputs return an empty string. Each side is limited to 1000 newline-separated elements (including a trailing empty element) and 500000 UTF-16 code units; excess is an error.',
  {
    original: sStr(),
    modified: sStr(),
    file_name: sStr(undefined, { default: 'file.txt' }),
    from_file: sStr('Optional old-side display filename.'),
    to_file: sStr('Optional new-side display filename.'),
  },
  ['original', 'modified'],
)

export const APPLY_DIFF_DEFINITION: ToolDefinition = toolDef(
  'apply_diff',
  'Apply a single-file unified diff to the supplied original text and return the resulting text; header filenames are not opened and no file is written. Requires at least one hunk. Overlap, bad counts, or mismatched context or removals are errors. CRLF is accepted on either side; if original contains CRLF, output uses CRLF.',
  { original: sStr(), diff: sStr() },
  ['original', 'diff'],
)

export const FIND_AND_REPLACE_DEFINITION: ToolDefinition = toolDef(
  'find_and_replace',
  'Replace literal text (default) or JavaScript regular-expression matches in one workspace file. Read the file first: search must match what is on disk right now, with the "   12 | " line-number prefix that read_file adds stripped off. Unlike an exact-edit tool this replaces EVERY occurrence and never refuses an ambiguous match, so include enough surrounding text to select only what you meant. replace is inserted literally in both modes — $&, $1, and friends are not expanded. Matching is case-sensitive unless case_sensitive=false. Regex mode limits search to 256 characters and content to 1000000 UTF-16 code units. Zero matches returns a count of 0. Only changed content creates or overwrites the adjacent .bak copy, unless backup=false. file_path must be an existing regular file inside the workspace; a missing file is a normal recoverable outcome, so confirm the path with list_directory rather than retrying.',
  {
    file_path: sStr(),
    search: sStr(),
    replace: sStr(),
    regex: sBool('Treat search as a JavaScript regex. Nested or adjacent unbounded quantifiers (catastrophic-backtracking risk) and patterns over 256 characters are rejected.', { default: false }),
    case_sensitive: sBool(undefined, { default: true }),
    backup: sBool(undefined, { default: true }),
  },
  ['file_path', 'search', 'replace'],
)

export const ANALYZE_CODE_STRUCTURE_DEFINITION: ToolDefinition = toolDef(
  'analyze_code_structure',
  'Analyze one existing workspace file_path, not a directory. Reads the entire file as text, infers language from the extension and uses line heuristics, not a syntax tree. Python, JS/TS and Java have symbol rules; other languages get generic line counts. Reports up to 10 imports and 20 functions, plus recognized classes.',
  { file_path: sStr('Workspace-relative source file.') },
  ['file_path'],
)

export const CODING_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  CODING_READ_FILE_DEFINITION, CODING_WRITE_FILE_DEFINITION, LIST_DIRECTORY_DEFINITION, COPY_FILE_DEFINITION,
  MOVE_FILE_DEFINITION, DELETE_FILE_DEFINITION, GIT_STATUS_DEFINITION, GIT_DIFF_DEFINITION,
  GIT_APPLY_PATCH_DEFINITION, GIT_LOG_DEFINITION, GIT_ADD_DEFINITION, CREATE_DIFF_DEFINITION,
  APPLY_DIFF_DEFINITION, FIND_AND_REPLACE_DEFINITION, ANALYZE_CODE_STRUCTURE_DEFINITION,
]

const CODING_READ_ONLY_CAPABILITIES: Partial<ToolCapabilities> = Object.freeze({
  concurrencySafe: true, defer: true, destructive: false, openWorld: false, readOnly: true,
})
const CODING_WRITE_CAPABILITIES: Partial<ToolCapabilities> = Object.freeze({
  concurrencySafe: false, defer: true, destructive: true, interruptBehavior: 'block', openWorld: false, readOnly: false,
})

export function registerCodingTools(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  const ro = CODING_READ_ONLY_CAPABILITIES, rw = CODING_WRITE_CAPABILITIES
  registry.register(CODING_READ_FILE_DEFINITION, (i, c) => readFile(i, paths, c), 'default', ro)
  registry.register(CODING_WRITE_FILE_DEFINITION, (i, c) => writeFile(i, paths, c), 'default', rw)
  registry.register(LIST_DIRECTORY_DEFINITION, i => listDirectory(i, paths), 'default', ro)
  registry.register(COPY_FILE_DEFINITION, i => copyFile(i, paths), 'default', rw)
  registry.register(MOVE_FILE_DEFINITION, (i, c) => moveFile(i, paths, c), 'default', rw)
  registry.register(DELETE_FILE_DEFINITION, (i, c) => deleteFile(i, paths, c), 'default', rw)
  registry.register(GIT_STATUS_DEFINITION, i => gitStatus(i, paths), 'default', ro)
  registry.register(GIT_DIFF_DEFINITION, i => gitDiff(i, paths), 'default', ro)
  registry.register(GIT_APPLY_PATCH_DEFINITION, (i, c) => gitApplyPatch(i, paths, c), 'default', rw)
  registry.register(GIT_LOG_DEFINITION, i => gitLog(i, paths), 'default', ro)
  registry.register(GIT_ADD_DEFINITION, i => gitAdd(i, paths), 'default', rw)
  registry.register(CREATE_DIFF_DEFINITION, createDiff, 'default', ro)
  registry.register(APPLY_DIFF_DEFINITION, applyDiff, 'default', ro)
  registry.register(FIND_AND_REPLACE_DEFINITION, (i, c) => findAndReplace(i, paths, c), 'default', rw)
  registry.register(ANALYZE_CODE_STRUCTURE_DEFINITION, i => analyzeCodeStructure(i, paths), 'default', ro)
}

export async function readFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const startLine = Math.max(1, optionalNullableInteger(inputs, 'start_line', 1))
  const requestedEnd = optionalNullableInteger(inputs, 'end_line', Number.NaN)
  if (!Number.isNaN(requestedEnd) && requestedEnd !== -1 && requestedEnd < startLine) {
    throw new ValidationError('end_line', 'must be -1 or at least start_line', requestedEnd)
  }

  const target = await paths.resolve(filePath)
  const fileInfo = await requireRegularFile(target, filePath)
  const tooLarge = readSizeRefusal(fileInfo.size, requestedEnd === -1, { tool: 'read_file', window: 'start_line and end_line' })
  if (tooLarge) throw new ValidationError('file_path', tooLarge, filePath)
  const text = await Bun.file(target).text()
  const lines = splitTextLines(text)
  const fullFile = requestedEnd === -1
  const endLine = fullFile ? lines.length : Number.isNaN(requestedEnd) ? Math.min(startLine + DEFAULT_READ_LINE_LIMIT - 1, lines.length) : Math.min(requestedEnd, lines.length)
  const output = lines.slice(startLine - 1, endLine).map((line, i) => `${String(startLine + i).padStart(6)} | ${line.text}`).join('\n')
  if (!output) return 'No content in specified range'
  enforceReadWindowCeiling(output, { filePath, lineParameter: 'end_line', lineParameterBase: startLine - 1, toolName: 'read_file' })
  recordFileRead(context, target, text, { mtimeMs: fileInfo.mtimeMs, partialView: startLine > 1 || endLine < lines.length, size: fileInfo.size })
  if (!fullFile && endLine < lines.length) {
    return `${output}\n\n[read_file] Showing lines ${startLine}-${endLine} of ${lines.length}. Continue with start_line=${endLine + 1}. Pass end_line=-1 only when the whole file is intentionally required.`
  }
  return output
}

export async function writeFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const content = requiredText(inputs, 'content')
  const createDirs = optionalBoolean(inputs, 'create_dirs', true)
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const target = await paths.resolve(filePath)
  const exists = await pathExists(target)
  if (exists && !overwrite) throw new ValidationError('file_path', 'already exists; pass overwrite=true to replace it', filePath)
  if (exists) await requireRegularFile(target, filePath)
  if (createDirs) await mkdir(dirname(target), { recursive: true })
  else if (!(await isDirectory(dirname(target)))) throw new ValidationError('file_path', 'parent directory does not exist and create_dirs is false', filePath)

  const relativePath = await paths.relative(target)
  const checkedTarget = await paths.recheck(target)
  let previous = ''
  if (!exists) {
    await guardedCreateAsync({ absolutePath: checkedTarget, content, displayPath: filePath, sessionId: context?.sessionId })
  } else {
    previous = (await guardedWriteAsync({
      absolutePath: checkedTarget, displayPath: filePath, mode: 'overwrite', sessionId: context?.sessionId, toolName: 'write_file', transform: () => content,
    })).previous
  }
  const lineCount = content.length === 0 ? 0 : content.split('\n').length
  const summary = `Successfully wrote ${content.length} characters (${lineCount} lines) to ${relativePath}`
  if (previous === content) return summary
  if (exceedsDiffLimits(previous, content)) {
    return `${summary} (diff skipped: input exceeds the ${MAX_DIFF_LINES}-line or ${MAX_DIFF_BYTES}-byte diff limit)`
  }
  const diff = createUnifiedDiff(previous, content, basename(target), basename(target))
  const lines = diff.split('\n')
  const capped = lines.length > 60 ? `${lines.slice(0, 60).join('\n')}\n... (${lines.length - 60} more lines)` : diff
  return `${summary}:\n\n${capped}`
}

export async function listDirectory(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const directory = optionalString(inputs, 'directory') ?? '.'
  const pattern = optionalString(inputs, 'pattern') ?? '*'
  const recursive = optionalBoolean(inputs, 'recursive', false)
  const showHidden = optionalBoolean(inputs, 'show_hidden', false)
  const maxDepth = requireRange(optionalInteger(inputs, 'max_depth', 3), 'max_depth', 0, MAX_DIRECTORY_DEPTH)
  const root = await paths.resolve(directory)
  if (!(await isDirectory(root))) throw new ValidationError('directory', 'must refer to an existing directory', directory)

  const entries: string[] = []
  const matcher = globMatcher(pattern)
  let truncated = false
  const collect = async (current: string, depth: number, rel: string): Promise<void> => {
    const children = (await readdir(current, { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))
    for (const child of children) {
      if (entries.length >= MAX_DIRECTORY_RESULTS) { truncated = true; return }
      if (!showHidden && child.name.startsWith('.')) continue
      const childRel = rel ? `${rel}/${child.name}` : child.name
      const visible = recursive ? childRel : child.name
      const childAbs = resolve(current, child.name)
      if (paths.isPrivatePath(childAbs)) continue
      if (child.isDirectory()) {
        if (matcher(visible)) entries.push(`${'  '.repeat(depth)}📁 ${childRel}/`)
        if (recursive && depth < maxDepth) await collect(childAbs, depth + 1, childRel)
        continue
      }
      if (!matcher(visible)) continue
      try {
        const fileInfo = await stat(await paths.resolve(childAbs))
        entries.push(`${'  '.repeat(depth)}📄 ${childRel} (${formatSize(fileInfo.size)})`)
      } catch (error) {
        entries.push(`${'  '.repeat(depth)}❌ ${childRel}: ${errorMessage(error)}`)
      }
    }
  }
  await collect(root, 0, '')
  if (!entries.length) return `No items matching pattern '${pattern}' in ${directory}`
  const header = `Directory listing for: ${root}\nPattern: ${pattern} | Recursive: ${recursive} | Hidden: ${showHidden}\n${'-'.repeat(60)}\n`
  return header + entries.join('\n') + (truncated ? `\n… (${MAX_DIRECTORY_RESULTS} result limit reached)` : '')
}

export async function copyFile(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const source = requiredString(inputs, 'source'), destination = requiredString(inputs, 'destination')
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const sourcePath = await paths.resolve(source), destinationPath = await paths.resolve(destination)
  paths.assertPublicTree(sourcePath)
  paths.assertPublicTree(destinationPath)
  const sourceInfo = await requireExistingPath(sourcePath, source)
  if (sourcePath === destinationPath) throw new ValidationError('destination', 'must differ from source', destination)
  if ((await pathExists(destinationPath)) && !overwrite) throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
  await mkdir(dirname(destinationPath), { recursive: true })
  await cp(await paths.recheck(sourcePath), await paths.recheck(destinationPath), {
    dereference: false, errorOnExist: !overwrite, force: overwrite, preserveTimestamps: true, recursive: sourceInfo.isDirectory(),
  })
  return `Successfully copied ${sourceInfo.isDirectory() ? 'directory' : 'file'} ${await paths.relative(sourcePath)} to ${await paths.relative(destinationPath)}`
}

export async function moveFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const source = requiredString(inputs, 'source'), destination = requiredString(inputs, 'destination')
  const overwrite = optionalBoolean(inputs, 'overwrite', false)
  const sourcePath = await paths.resolve(source), destinationPath = await paths.resolve(destination)
  paths.assertPublicTree(sourcePath)
  paths.assertPublicTree(destinationPath)
  const sourceInfo = await requireExistingPath(sourcePath, source)
  if (sourcePath === destinationPath) throw new ValidationError('destination', 'must differ from source', destination)
  if (await pathExists(destinationPath)) {
    if (!overwrite) throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
    await rm(destinationPath, { force: true, recursive: true })
  }
  await mkdir(dirname(destinationPath), { recursive: true })
  const checkedSource = await paths.recheck(sourcePath), checkedDest = await paths.recheck(destinationPath)
  let reserved = false
  if (!overwrite) {
    try {
      if (sourceInfo.isDirectory()) await mkdir(checkedDest)
      else await writeFileAsync(checkedDest, '', { flag: 'wx' })
      reserved = true
    } catch (error) {
      if (isAlreadyExistsError(error)) throw new ValidationError('destination', 'already exists; pass overwrite=true to replace it', destination)
      throw error
    }
  }
  try {
    await rename(checkedSource, checkedDest)
  } catch (error) {
    if (reserved) await rm(checkedDest, { force: true, recursive: true })
    if (!(typeof error === 'object' && error !== null && 'code' in error && error.code === 'EXDEV')) throw error
    await cp(checkedSource, checkedDest, { dereference: false, errorOnExist: true, force: false, preserveTimestamps: true, recursive: sourceInfo.isDirectory() })
    await rm(checkedSource, { force: true, recursive: sourceInfo.isDirectory() })
  }
  if (context?.sessionId) {
    fileStateTracker.forget(context.sessionId, checkedSource)
    fileStateTracker.forget(context.sessionId, checkedDest)
  }
  return `Successfully moved ${await paths.relative(sourcePath)} to ${await paths.relative(destinationPath)}`
}

export async function deleteFile(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const candidate = requiredString(inputs, 'path'), force = optionalBoolean(inputs, 'force', false)
  const target = await paths.resolve(candidate), relativePath = await paths.relative(target)
  if (relativePath === '.') throw new ValidationError('path', 'refuses to delete the workspace root', candidate)
  paths.assertPublicTree(target)
  const targetInfo = await requireExistingPath(target, candidate)
  if (targetInfo.isDirectory() && !force) {
    const count = await countDescendants(target, 11)
    if (count > 10) throw new ValidationError('path', `directory contains ${count}+ items; pass force=true to delete it`, candidate)
  }
  const checkedTarget = await paths.recheck(target)
  if (targetInfo.isDirectory()) await rm(checkedTarget, { force: false, recursive: true })
  else await unlink(checkedTarget)
  if (context?.sessionId) fileStateTracker.forget(context.sessionId, checkedTarget)
  return `Successfully deleted ${targetInfo.isDirectory() ? 'directory' : 'file'}: ${relativePath}`
}

const GIT_STATUS_LABELS: Readonly<Record<string, string>> = {
  ' M': 'Modified (unstaged)', 'A ': 'Added', 'D ': 'Deleted', 'M ': 'Modified (staged)',
  '??': 'Untracked', '!!': 'Ignored', 'C ': 'Copied', 'MM': 'Modified (staged and unstaged)', 'R ': 'Renamed',
}

export async function gitStatus(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const output = await runGit(await resolveRepository(inputs, paths), ['status', '--porcelain=v1', '-b'])
  const lines = output.trimEnd().split('\n').filter(Boolean)
  if (!lines.length) return 'Working directory clean'
  return lines.map(l => (l.startsWith('##') ? `Branch: ${l.slice(3)}` : `  ${GIT_STATUS_LABELS[l.slice(0, 2)] ?? l.slice(0, 2)}: ${l.slice(3)}`)).join('\n')
}

export async function gitDiff(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repo = await resolveRepository(inputs, paths)
  const staged = optionalBoolean(inputs, 'staged', false)
  const contextLines = requireRange(optionalInteger(inputs, 'context_lines', 3), 'context_lines', 0, 100)
  const args = ['diff', `-U${contextLines}`, ...(staged ? ['--staged'] : [])]
  const filePath = optionalString(inputs, 'file_path')
  if (filePath !== undefined) args.push('--', await repositoryRelativePath(filePath, repo, paths))
  return (await runGit(repo, args)) || 'No changes detected'
}

export async function gitApplyPatch(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const patch = requiredText(inputs, 'patch_content'), repo = await resolveRepository(inputs, paths)
  const checkOnly = optionalBoolean(inputs, 'check_only', false)
  const resolvedTargets = await Promise.all(extractPatchFilePaths(patch).map(p => paths.resolve(join(repo, p))))
  await runGit(repo, checkOnly ? ['apply', '--check'] : ['apply'], patch)
  if (!checkOnly && context?.sessionId) for (const target of resolvedTargets) fileStateTracker.forget(context.sessionId, target)
  return checkOnly ? 'Patch can be applied cleanly' : 'Patch applied successfully'
}

function extractPatchFilePaths(patch: string): string[] {
  const lines = patch.split('\n'), result: string[] = []
  let inHunk = false, remOld = 0, remNew = 0
  for (let i = 0; i < lines.length; i += 1) {
    const line = (lines[i] ?? '').replace(/\r$/, '')
    if (inHunk) {
      if (remOld === 0 && remNew === 0) inHunk = false
      else {
        const p = line[0]
        if (p === ' ') { remOld = Math.max(0, remOld - 1); remNew = Math.max(0, remNew - 1); continue }
        if (p === '-') { remOld = Math.max(0, remOld - 1); continue }
        if (p === '+') { remNew = Math.max(0, remNew - 1); continue }
        if (line === '\\ No newline at end of file') continue
        inHunk = false
      }
    }
    const hh = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line)
    if (hh) { remOld = hh[2] === undefined ? 1 : Number(hh[2]); remNew = hh[4] === undefined ? 1 : Number(hh[4]); inHunk = remOld > 0 || remNew > 0; continue }
    if (/^(?:new file mode|deleted file mode|old mode|new mode)\s+120000$/.test(line) || /^index\s+[0-9a-f]+\.\.[0-9a-f]+\s+120000$/i.test(line)) {
      throw new ValidationError('patch_content', 'cannot create or modify symbolic links (mode 120000)', line)
    }
    if (line.startsWith('diff --git ')) { result.push(...parseDiffGitHeaderPaths(line.slice(11))); continue }
    for (const prefix of ['rename from ', 'rename to ', 'copy from ', 'copy to '] as const) {
      if (line.startsWith(prefix)) { const n = normalizePatchHeaderPath(line.slice(prefix.length), false); if (n !== undefined) result.push(n); break }
    }
    const next = (lines[i + 1] ?? '').replace(/\r$/, '')
    if (line.startsWith('--- ') && next.startsWith('+++ ')) {
      for (const raw of [line.slice(4), next.slice(4)]) {
        const n = normalizePatchHeaderPath(raw.split('\t')[0] ?? raw, true)
        if (n !== undefined) result.push(n)
      }
      i += 1
    }
  }
  return result
}

function parseDiffGitHeaderPaths(rest: string): string[] {
  if (rest.includes('"')) throw new ValidationError('patch_content', 'contains a quoted file path that cannot be containment-checked; apply it manually', rest)
  if (!rest.startsWith('a/')) return []
  if (rest.length >= 7 && (rest.length - 5) % 2 === 0) {
    const candidate = rest.slice(2, 2 + (rest.length - 5) / 2)
    if (`a/${candidate} b/${candidate}` === rest) {
      const n = normalizePatchHeaderPath(candidate, false)
      return n === undefined ? [] : [n]
    }
  }
  const split = rest.indexOf(' b/')
  if (split < 2) return []
  return [normalizePatchHeaderPath(rest.slice(2, split), false), normalizePatchHeaderPath(rest.slice(split + 3), false)].filter((v): v is string => v !== undefined)
}

function normalizePatchHeaderPath(raw: string, stripAb: boolean): string | undefined {
  if (raw.startsWith('"')) throw new ValidationError('patch_content', 'contains a quoted file path that cannot be containment-checked; apply it manually', raw)
  if (raw === '/dev/null') return undefined
  const name = stripAb && (raw.startsWith('a/') || raw.startsWith('b/')) ? raw.slice(2) : raw
  if (name === '/dev/null') return undefined
  if (name.startsWith('/')) throw new ValidationError('patch_content', 'must use repository-relative paths, not absolute paths', raw)
  return name
}

export async function gitLog(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repo = await resolveRepository(inputs, paths)
  const maxCommits = requireRange(optionalInteger(inputs, 'max_commits', 10), 'max_commits', 1, 100)
  const oneline = optionalBoolean(inputs, 'oneline', true)
  const args = ['log', `-${maxCommits}`, oneline ? '--oneline' : '--pretty=format:%h - %an, %ar : %s']
  const filePath = optionalString(inputs, 'file_path')
  if (filePath !== undefined) args.push('--', await repositoryRelativePath(filePath, repo, paths))
  return (await runGit(repo, args)) || 'No commit history found'
}

export async function gitAdd(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const files = optionalStringArray(inputs, 'files')
  if (!files.length) throw new ValidationError('files', 'must include at least one path', files)
  const repo = await resolveRepository(inputs, paths)
  await runGit(repo, ['add', '--', ...(await Promise.all(files.map(f => repositoryRelativePath(f, repo, paths))))])
  return `Successfully staged ${files.length} file(s)`
}

async function resolveRepository(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const repoPath = optionalString(inputs, 'repo_path') ?? '.'
  const repo = await paths.resolve(repoPath)
  if (!(await isDirectory(repo))) throw new ValidationError('repo_path', 'must refer to an existing workspace directory', repoPath)
  // Git accepts pathspecs and discovers repositories above -C. A path-only
  // filter on the supplied filenames cannot safely fence an overlapping tree.
  // Keep actual sibling/nested repositories usable without invoking git here.
  // An enclosing repository may also include private siblings outside the
  // selected workspace. Probe only the marker, never read its contents.
  paths.assertPublicTree(repo)
  for (let current = repo; ; current = dirname(current)) {
    if (await pathExists(join(current, '.git'))) { paths.assertPublicTree(current); break }
    if (current === dirname(current)) break
  }
  return repo
}

async function repositoryRelativePath(candidate: string, repository: string, paths: WorkspacePathResolver): Promise<string> {
  const target = await paths.resolve(candidate)
  if (!isWithinRoot(repository, target)) throw new ValidationError('file_path', 'must be inside repo_path', candidate)
  return relative(repository, target) || '.'
}

export async function runGit(
  repository: string,
  arguments_: readonly string[],
  input?: string,
  timeoutMs: number = DEFAULT_GIT_TIMEOUT,
  executable = 'git',
): Promise<string> {
  let child: Bun.PipedSubprocess
  try {
    child = Bun.spawn([executable, ...arguments_], {
      cwd: repository, stdin: 'pipe', stderr: 'pipe', stdout: 'pipe', maxBuffer: MAX_GIT_OUTPUT * 4,
      ...(process.platform !== 'win32' ? { detached: true } : {}),
    })
  } catch (error) { throw new ValidationError('git', errorMessage(error)) }
  child.stdin.write(input ?? '')
  child.stdin.end()
  const collected = await collectChildOutput(child, {
    capacityChars: MAX_GIT_OUTPUT * 4, timeoutMs,
    ...(process.platform !== 'win32' ? { processGroupLeader: true } : {}),
  })
  if (collected.timedOut) throw new ValidationError('git', `command timed out after ${timeoutMs}ms`)
  if (collected.exitCode !== 0) throw new ValidationError('git', collected.stderr.trim() || `git exited with code ${collected.exitCode}`)
  return collected.stdout.length > MAX_GIT_OUTPUT ? `${collected.stdout.slice(0, MAX_GIT_OUTPUT)}\n…[truncated]…` : collected.stdout
}

export function createDiff(inputs: JsonObject): string {
  const original = requiredText(inputs, 'original'), modified = requiredText(inputs, 'modified')
  const fileName = optionalString(inputs, 'file_name') || 'file.txt'
  return createUnifiedDiff(original, modified, optionalString(inputs, 'from_file') || fileName, optionalString(inputs, 'to_file') || fileName)
}

export function applyDiff(inputs: JsonObject): string {
  const original = requiredText(inputs, 'original'), diff = requiredText(inputs, 'diff')
  const originalEol = original.includes('\r\n') ? '\r\n' : '\n'
  const source = splitTextLines(original.replaceAll('\r\n', '\n'))
  const hunks = parseUnifiedDiff(diff.replaceAll('\r\n', '\n'))
  const output: SourceLine[] = []
  let srcIdx = 0
  for (const hunk of hunks) {
    const start = hunk.oldStart === 0 ? 0 : hunk.oldStart - 1
    if (start < srcIdx || start > source.length) throw new ValidationError('diff', 'contains overlapping or out-of-range hunks')
    output.push(...source.slice(srcIdx, start))
    srcIdx = start
    let oldCount = 0, newCount = 0
    for (const line of hunk.lines) {
      if (line.prefix === '+') { output.push({ hasNewline: line.hasNewline, text: line.text }); newCount += 1; continue }
      const srcLine = source[srcIdx]
      if (!srcLine || srcLine.text !== line.text || srcLine.hasNewline !== line.hasNewline) {
        throw new ValidationError('diff', 'hunk context does not match original content')
      }
      srcIdx += 1; oldCount += 1
      if (line.prefix === ' ') { output.push(srcLine); newCount += 1 }
    }
    if (oldCount !== hunk.oldCount || newCount !== hunk.newCount) throw new ValidationError('diff', 'hunk line counts do not match its header')
  }
  output.push(...source.slice(srcIdx))
  const result = output.map(l => l.text + (l.hasNewline ? '\n' : '')).join('')
  return originalEol === '\r\n' ? result.replaceAll('\n', '\r\n') : result
}

const exceedsDiffLimits = (a: string, b: string): boolean =>
  a.length > MAX_DIFF_BYTES || b.length > MAX_DIFF_BYTES || (a ? a.split('\n').length : 0) > MAX_DIFF_LINES || (b ? b.split('\n').length : 0) > MAX_DIFF_LINES

export function createUnifiedDiff(original: string, modified: string, fromFile = 'file.txt', toFile = fromFile): string {
  if (exceedsDiffLimits(original, modified)) {
    throw new ValidationError('diff', `inputs exceed the ${MAX_DIFF_LINES}-line or ${MAX_DIFF_BYTES}-byte diff limit; refusing to build an in-memory line diff`)
  }
  const ops = myersDiff(splitTextLines(original), splitTextLines(modified))
  if (ops.every(op => op.kind === ' ')) return ''
  const norm = (v: string) => v.replaceAll('\\', '/').replace(/^\/+/, '') || 'file.txt'
  const fmt = (s: number, c: number) => (c === 0 ? `${Math.max(0, s)},0` : c === 1 ? String(s) : `${s},${c}`)
  const body = [`--- a/${norm(fromFile)}\n+++ b/${norm(toFile)}\n`]
  for (const h of createDiffHunks(ops)) {
    body.push(`@@ -${fmt(h.oldStart, h.oldCount)} +${fmt(h.newStart, h.newCount)} @@\n`)
    for (const op of h.operations) {
      body.push(`${op.kind}${op.line.text}\n`)
      if (!op.line.hasNewline) body.push('\\ No newline at end of file\n')
    }
  }
  return body.join('')
}

interface SourceLine { readonly hasNewline: boolean; readonly text: string }
interface DiffOperation { readonly kind: ' ' | '+' | '-'; readonly line: SourceLine }
interface ParsedPatchLine { hasNewline: boolean; readonly prefix: ' ' | '+' | '-'; readonly text: string }
interface DiffHunk { readonly newCount: number; readonly newStart: number; readonly oldCount: number; readonly oldStart: number; readonly operations: readonly DiffOperation[] }
interface ParsedHunk { readonly lines: ParsedPatchLine[]; readonly newCount: number; readonly oldCount: number; readonly oldStart: number }

function splitTextLines(value: string): SourceLine[] {
  if (!value.length) return []
  const parts = value.split('\n'), ends = value.endsWith('\n')
  if (ends) parts.pop()
  return parts.map((text, i) => ({ hasNewline: ends || i < parts.length - 1, text }))
}

const sameLine = (a: SourceLine | undefined, b: SourceLine | undefined): boolean =>
  a !== undefined && b !== undefined && a.text === b.text && a.hasNewline === b.hasNewline

function myersDiff(before: readonly SourceLine[], after: readonly SourceLine[]): DiffOperation[] {
  const maxD = before.length + after.length, trace: Map<number, number>[] = []
  const frontier = new Map<number, number>([[1, 0]])
  for (let d = 0; d <= maxD; d += 1) {
    trace.push(new Map(frontier))
    for (let k = -d; k <= d; k += 2) {
      const down = k === -d || (k !== d && (frontier.get(k - 1) ?? -Infinity) < (frontier.get(k + 1) ?? -Infinity))
      let x = down ? (frontier.get(k + 1) ?? 0) : (frontier.get(k - 1) ?? 0) + 1
      let y = x - k
      while (x < before.length && y < after.length && sameLine(before[x], after[y])) { x += 1; y += 1 }
      frontier.set(k, x)
      if (x >= before.length && y >= after.length) return backtrackMyers(trace, before, after)
    }
  }
  throw new ValidationError('diff', 'could not construct a line diff')
}

function backtrackMyers(trace: readonly Map<number, number>[], before: readonly SourceLine[], after: readonly SourceLine[]): DiffOperation[] {
  let x = before.length, y = after.length
  const out: DiffOperation[] = []
  for (let d = trace.length - 1; d > 0; d -= 1) {
    const f = trace[d]
    if (!f) throw new ValidationError('diff', 'diff trace is incomplete')
    const k = x - y
    const prevK = k === -d || (k !== d && (f.get(k - 1) ?? -Infinity) < (f.get(k + 1) ?? -Infinity)) ? k + 1 : k - 1
    const prevX = f.get(prevK) ?? 0, prevY = prevX - prevK
    while (x > prevX && y > prevY) { out.push({ kind: ' ', line: before[--x]! }); y -= 1 }
    out.push(x === prevX ? { kind: '+', line: after[--y]! } : { kind: '-', line: before[--x]! })
  }
  while (x > 0 && y > 0) { out.push({ kind: ' ', line: before[--x]! }); y -= 1 }
  while (x > 0) out.push({ kind: '-', line: before[--x]! })
  while (y > 0) out.push({ kind: '+', line: after[--y]! })
  return out.reverse()
}

function parseUnifiedDiff(value: string): ParsedHunk[] {
  const rows = value.split('\n'), hunks: ParsedHunk[] = []
  let i = 0, sawHunk = false
  while (i < rows.length) {
    const row = rows[i] ?? ''
    if (!row.startsWith('@@')) {
      if (sawHunk && (row.startsWith('diff --git ') || row.startsWith('--- ') || row.startsWith('+++ '))) {
        throw new ValidationError('diff', 'must contain only one file')
      }
      i += 1; continue
    }
    sawHunk = true
    const m = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(row)
    if (!m) throw new ValidationError('diff', 'contains an invalid unified-diff hunk header', row)
    const oldStart = Number(m[1]), oldCount = m[2] === undefined ? 1 : Number(m[2]), newCount = m[4] === undefined ? 1 : Number(m[4])
    const lines: ParsedPatchLine[] = []
    i += 1
    while (i < rows.length) {
      const body = rows[i] ?? ''
      if (body.startsWith('@@')) break
      if (body === '' && i === rows.length - 1) { i += 1; break }
      if (body === '\\ No newline at end of file') {
        const prev = lines[lines.length - 1]
        if (!prev) throw new ValidationError('diff', 'has a newline marker without a preceding patch line')
        prev.hasNewline = false; i += 1; continue
      }
      const prefix = body[0]
      if (prefix !== ' ' && prefix !== '+' && prefix !== '-') throw new ValidationError('diff', 'contains an invalid unified-diff body line', body)
      lines.push({ hasNewline: true, prefix, text: body.slice(1) })
      i += 1
    }
    hunks.push({ lines, newCount, oldCount, oldStart })
  }
  if (!hunks.length) throw new ValidationError('diff', 'does not contain a unified-diff hunk')
  return hunks
}

function createDiffHunks(operations: readonly DiffOperation[], context = 3): DiffHunk[] {
  let oldLine = 1, newLine = 1
  const annotated = operations.map(op => {
    const item = { oldLine, newLine, op }
    if (op.kind !== '+') oldLine += 1
    if (op.kind !== '-') newLine += 1
    return item
  })
  const ranges: Array<{ start: number; end: number }> = []
  for (let i = 0; i < annotated.length; i += 1) {
    if (annotated[i]!.op.kind === ' ') continue
    const start = Math.max(0, i - context), end = Math.min(annotated.length, i + context + 1)
    const last = ranges[ranges.length - 1]
    if (last && start <= last.end) last.end = Math.max(last.end, end)
    else ranges.push({ start, end })
  }
  return ranges.map(r => {
    const members = annotated.slice(r.start, r.end), first = members[0]!
    const hunkOps = members.map(m => m.op)
    const oldCount = hunkOps.filter(o => o.kind !== '+').length
    const newCount = hunkOps.filter(o => o.kind !== '-').length
    return { oldCount, newCount, oldStart: oldCount ? first.oldLine : first.oldLine - 1, newStart: newCount ? first.newLine : first.newLine - 1, operations: hunkOps }
  })
}

export async function findAndReplace(inputs: JsonObject, paths: WorkspacePathResolver, context?: FileToolContext): Promise<string> {
  const filePath = requiredString(inputs, 'file_path'), search = requiredString(inputs, 'search')
  const replacement = requiredText(inputs, 'replace'), regex = optionalBoolean(inputs, 'regex', false)
  const caseSensitive = optionalBoolean(inputs, 'case_sensitive', true), backup = optionalBoolean(inputs, 'backup', true)
  const target = await paths.resolve(filePath)
  await requireRegularFile(target, filePath)

  let pattern: RegExp | undefined
  if (regex) {
    try { pattern = new RegExp(search, caseSensitive ? 'g' : 'gi') } catch (error) {
      throw new ValidationError('search', `must be a valid JavaScript regular expression: ${errorMessage(error)}`, search)
    }
    assertSafeRegexPattern(search)
  }

  const backupPath = backup ? await paths.resolve(`${filePath}.bak`) : undefined
  const relativePath = await paths.relative(target)
  const checkedTarget = await paths.recheck(target)
  const checkedBackup = backupPath === undefined ? undefined : await paths.recheck(backupPath)

  let count = 0, backupWritten = false
  const written = await guardedWriteAsync({
    absolutePath: checkedTarget, displayPath: filePath, mode: 'targeted', sessionId: context?.sessionId, toolName: 'find_and_replace',
    ...(checkedBackup === undefined ? {} : {
      beforeCommit: async previous => { await writeFileAsync(checkedBackup, previous); backupWritten = true },
    }),
    transform: content => {
      if (pattern !== undefined && content.length > MAX_REGEX_SUBJECT_BYTES) {
        throw new ValidationError('file_path', `is ${content.length} characters, exceeding the ${MAX_REGEX_SUBJECT_BYTES}-character regex subject limit; use literal mode or a smaller file`, filePath)
      }
      if (pattern !== undefined) {
        count = [...content.matchAll(pattern)].length
        return content.replace(pattern, () => replacement)
      }
      const fileEol = content.includes('\r\n') ? '\r\n' : '\n'
      const effSearch = fileEol === '\r\n' && search.includes('\n') && !content.includes(search) ? search.replaceAll('\r\n', '\n').replaceAll('\n', fileEol) : search
      const effReplace = fileEol === '\r\n' ? replacement.replaceAll('\r\n', '\n').replaceAll('\n', fileEol) : replacement
      if (caseSensitive) {
        count = content.split(effSearch).length - 1
        return content.replaceAll(effSearch, () => effReplace)
      }
      return content.replace(new RegExp(escapeRegex(effSearch), 'gi'), () => { count += 1; return effReplace })
    },
  })
  const backupMsg = !backupWritten || checkedBackup === undefined ? '' : ` (backup saved as ${basename(checkedBackup)})`
  return withStaleNotice(written.staleNotice, `Replaced ${count} occurrence(s) in ${relativePath}${backupMsg}`)
}

function assertSafeRegexPattern(pattern: string): void {
  if (pattern.length > MAX_REGEX_PATTERN_CHARS) {
    throw new ValidationError('search', `must be at most ${MAX_REGEX_PATTERN_CHARS} characters in regex mode`, pattern)
  }
  const groupStack: boolean[] = []
  let prevDotUnbounded = false, i = 0
  const mark = (): void => { if (groupStack.length) groupStack[groupStack.length - 1] = true }
  while (i < pattern.length) {
    const ch = pattern[i] ?? ''
    if (ch === '\\' || ch === '[') {
      i = ch === '\\' ? i + 2 : skipCharClass(pattern, i)
      prevDotUnbounded = false
      const q = readQuantifier(pattern, i)
      if (q) { mark(); i = q.next }
      continue
    }
    if (ch === '(') { groupStack.push(false); prevDotUnbounded = false; i += 1; continue }
    if (ch === ')') {
      const inner = groupStack.pop() ?? false
      i += 1
      const q = readQuantifier(pattern, i)
      if (q) {
        if (inner && q.unbounded) {
          throw new ValidationError('search', 'must not apply an unbounded quantifier to a group that already contains a quantifier (catastrophic-backtracking risk)', pattern)
        }
        mark(); i = q.next
      }
      prevDotUnbounded = false; continue
    }
    const isDot = ch === '.'
    i += 1
    const q = readQuantifier(pattern, i)
    if (q) {
      mark()
      if (isDot && q.unbounded) {
        if (prevDotUnbounded) throw new ValidationError('search', 'must not place adjacent unbounded wildcard quantifiers (catastrophic-backtracking risk)', pattern)
        prevDotUnbounded = true
      } else prevDotUnbounded = false
      i = q.next
    } else prevDotUnbounded = false
  }
}

function readQuantifier(pattern: string, i: number): { readonly next: number; readonly unbounded: boolean } | undefined {
  const ch = pattern[i]
  if (ch === '*' || ch === '+' || ch === '?') return { next: i + 1 + (pattern[i + 1] === '?' ? 1 : 0), unbounded: ch !== '?' }
  if (ch === '{') {
    const m = /^\{(\d+)(?:,(\d*))?\}/.exec(pattern.slice(i))
    if (!m) return undefined
    return { next: i + m[0].length + (pattern[i + m[0].length] === '?' ? 1 : 0), unbounded: m[0].includes(',') && m[2] === '' }
  }
  return undefined
}

function skipCharClass(pattern: string, start: number): number {
  let i = start + 1
  if (pattern[i] === '^') i += 1
  if (pattern[i] === ']') i += 1
  while (i < pattern.length && pattern[i] !== ']') i += pattern[i] === '\\' ? 2 : 1
  return Math.min(i + 1, pattern.length)
}

const LANGUAGES: Readonly<Record<string, string>> = {
  '.bash': 'Bash', '.c': 'C', '.cc': 'C++', '.cpp': 'C++', '.cs': 'C#', '.css': 'CSS', '.go': 'Go',
  '.h': 'C/C++ Header', '.html': 'HTML', '.java': 'Java', '.jl': 'Julia', '.js': 'JavaScript',
  '.jsx': 'JavaScript', '.json': 'JSON', '.kt': 'Kotlin', '.m': 'MATLAB', '.md': 'Markdown',
  '.php': 'PHP', '.py': 'Python', '.r': 'R', '.rb': 'Ruby', '.rs': 'Rust', '.scala': 'Scala',
  '.scss': 'SCSS', '.sh': 'Shell', '.sql': 'SQL', '.swift': 'Swift', '.ts': 'TypeScript',
  '.tsx': 'TypeScript', '.xml': 'XML', '.yaml': 'YAML', '.yml': 'YAML',
}

export function detectLanguage(fileNameOrExtension: string): string {
  const ext = fileNameOrExtension.startsWith('.') && !fileNameOrExtension.includes('/')
    ? fileNameOrExtension.toLowerCase()
    : extname(fileNameOrExtension).toLowerCase()
  return LANGUAGES[ext] ?? 'Unknown'
}

export async function analyzeCodeStructure(inputs: JsonObject, paths: WorkspacePathResolver): Promise<string> {
  const filePath = requiredString(inputs, 'file_path')
  const target = await paths.resolve(filePath)
  await requireRegularFile(target, filePath)
  const text = await Bun.file(target).text()
  const lines = text.split('\n')
  if (text.endsWith('\n')) lines.pop()
  const language = detectLanguage(filePath)
  const classes: string[] = [], functions: string[] = [], imports: string[] = []
  let blankLines = 0, comments = 0

  if (language === 'Python') {
    let doc: '"' | "'" | undefined
    for (const line of lines) {
      const s = line.trim()
      if (!s) { blankLines += 1; continue }
      if (doc) { comments += 1; if (s.includes(doc.repeat(3))) doc = undefined; continue }
      if (s.startsWith('#')) { comments += 1; continue }
      if (s.startsWith('"""') || s.startsWith("'''")) {
        comments += 1; const q = s[0] as '"' | "'"; if (s.indexOf(q.repeat(3), 3) < 0) doc = q; continue
      }
      if (s.startsWith('import ') || s.startsWith('from ')) { imports.push(s); continue }
      const cm = /^class\s+([A-Za-z_]\w*)/.exec(s)
      if (cm?.[1]) { classes.push(cm[1]); continue }
      const fm = /^(?:async\s+)?def\s+([A-Za-z_]\w*)/.exec(s)
      if (fm?.[1]) functions.push(fm[1])
    }
  } else if (language === 'JavaScript' || language === 'TypeScript' || language === 'Java') {
    const isJava = language === 'Java', skipKw = new Set(['catch', 'for', 'if', 'switch', 'while'])
    let inBlock = false
    for (const line of lines) {
      const s = line.trim()
      if (!s) { blankLines += 1; continue }
      if (inBlock || s.startsWith('/*') || s.startsWith('*')) { comments += 1; inBlock = !s.includes('*/'); continue }
      if (s.startsWith('//')) { comments += 1; continue }
      if (isJava ? s.startsWith('import ') : (/^(?:import|export\s+[^=]+\s+from)\b/.test(s) || /\brequire\s*\(/.test(s))) imports.push(s)
      const cm = (isJava ? /\bclass\s+([A-Za-z_$][\w$]*)/ : /(?:^|\s)class\s+([A-Za-z_$][\w$]*)/).exec(s)
      if (cm?.[1]) classes.push(cm[1])
      const fm = isJava
        ? /(?:public|private|protected|static|final|synchronized|\s)+[\w<>\[\], ?]+\s+([A-Za-z_$][\w$]*)\s*\(/.exec(s)
        : (/(?:^|\s)(?:async\s+)?function\s+([A-Za-z_$][\w$]*)/.exec(s)
          ?? /(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>/.exec(s)
          ?? /(?:^|\s)([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{/.exec(s))
      if (fm?.[1] && !skipKw.has(fm[1])) functions.push(fm[1])
    }
  } else {
    for (const line of lines) {
      const s = line.trim()
      if (!s) blankLines += 1
      else if (s.startsWith('#') || s.startsWith('//') || s.startsWith('/*')) comments += 1
    }
  }

  const out = [
    `Code Structure Analysis: ${basename(target)}`,
    `Language: ${language}`, `Total Lines: ${lines.length}`,
    `Blank Lines: ${blankLines}`, `Comment Lines: ${comments}`, `Code Lines: ${lines.length - blankLines - comments}`,
  ]
  for (const [title, vals, lim] of [['Imports', imports, 10], ['Classes', classes, Infinity], ['Functions', functions, 20]] as const) {
    if (!vals.length) continue
    out.push(`\n${title} (${vals.length}):`, ...vals.slice(0, lim).map(v => `  • ${v}`))
  }
  return out.join('\n')
}

async function requireRegularFile(path: string, input: string) {
  const info = await requireExistingPath(path, input)
  if (!info.isFile()) throw new ValidationError('file_path', 'must refer to an existing regular file', input)
  return info
}

async function requireExistingPath(path: string, input: string) {
  try { return await lstat(path) } catch (error) {
    if (isEnoent(error)) throw new ValidationError('path', 'was not found in the workspace', input)
    throw error
  }
}

async function countDescendants(directory: string, maximum: number): Promise<number> {
  let count = 0
  const walk = async (cur: string): Promise<void> => {
    if (count >= maximum) return
    for (const entry of await readdir(cur, { withFileTypes: true })) {
      if (++count >= maximum) return
      if (entry.isDirectory()) await walk(resolve(cur, entry.name))
    }
  }
  await walk(directory)
  return count
}

function globMatcher(pattern: string): (candidate: string) => boolean {
  const norm = pattern.replaceAll('\\', '/')
  let src = '^'
  for (let i = 0; i < norm.length; i += 1) {
    const ch = norm[i]!
    if (ch === '*') {
      if (norm[i + 1] === '*') { i += 1; src += norm[i + 1] === '/' ? (i += 1, '(?:.*/)?') : '.*' }
      else src += '[^/]*'
    } else if (ch === '?') src += '[^/]'
    else src += escapeRegex(ch)
  }
  const re = new RegExp(`${src}$`)
  return candidate => re.test(candidate.replaceAll('\\', '/'))
}

const escapeRegex = (value: string): string => value.replace(/[\\^$.|?*+()[\]{}]/g, '\\$&')

function formatSize(size: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let n = size
  for (const u of units) { if (n < 1024 || u === 'TB') return `${n.toFixed(1)}${u}`; n /= 1024 }
  return `${n.toFixed(1)}TB`
}
