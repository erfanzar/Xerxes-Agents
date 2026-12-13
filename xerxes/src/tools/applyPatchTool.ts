// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'

import { atomicWriteText, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import type { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import type { FileStateTracker, FileToolContext } from './fileState.js'
import { assertTrackedFileFresh, fileStateTracker } from './fileState.js'
import { optionalBoolean, requiredString } from './inputs.js'
import type { WorkspacePathResolver } from './pathSafety.js'
import { sBool, sStr, toolDef } from './schemaKit.js'
import { discoverRelatedTests } from './testDiscovery.js'

export interface PatchHunkLine { readonly kind: 'context' | 'del' | 'add'; readonly text: string }

export interface PatchHunk {
  readonly header: string
  readonly anchorHeader?: string
  readonly oldStartHint?: number
  readonly eofAnchored?: boolean
  readonly noNewlineAtEnd?: boolean
  readonly lines: readonly PatchHunkLine[]
}

export type PatchOperation =
  | { readonly kind: 'add'; readonly filePath: string; readonly content: string }
  | { readonly kind: 'delete'; readonly filePath: string; readonly hunks?: readonly PatchHunk[] }
  | { readonly kind: 'update'; readonly filePath: string; readonly moveTo?: string; readonly hunks: readonly PatchHunk[] }

export interface ParsedPatch { readonly format: 'v4a' | 'unified'; readonly operations: readonly PatchOperation[] }
export interface PatchTargetPaths { readonly allPaths: readonly string[]; readonly readPaths: readonly string[]; readonly writePaths: readonly string[] }

const PATCH_WRITE_CAPABILITIES = Object.freeze({
  concurrencySafe: false, defer: false, destructive: true, interruptBehavior: 'block', openWorld: false, readOnly: false,
} as const)

const PATCH_WRITE_GUIDANCE = 'ApplyPatchTool executes multi-hunk and multi-file edits atomically: if any path or hunk fails, zero files are modified on disk and a pinpoint line diagnostic is returned. Tracked files that changed externally since your last read are refused rather than overwritten, and all committed paths refresh the session read state automatically.'

export const APPLY_PATCH_TOOL_DEFINITION: ToolDefinition = toolDef(
  'ApplyPatchTool',
  'Apply an atomic multi-hunk or multi-file patch inside the workspace. Accepts V4A patches (*** Begin Patch / *** Update File: <path> / *** Add File: <path> / *** Delete File: <path> / *** Move to: <path> with @@ context-anchored space/-/+ lines and *** End Patch) as well as standard unified diffs (--- a/path, +++ b/path, @@ -l,s +l,s @@). All target paths, freshness guards, and hunks are validated in memory first; if any hunk fails, zero files are modified on disk and the exact file, hunk header, whitespace hint, and closest line number are reported.',
  {
    patch: sStr('Complete V4A or unified diff patch text.', { minLength: 1 }),
    dry_run: sBool('Validate all paths and hunks in memory without writing to disk.', { default: false }),
  },
  ['patch'],
)

export function registerApplyPatchTool(registry: ToolRegistry, paths: WorkspacePathResolver): void {
  registry.register(APPLY_PATCH_TOOL_DEFINITION, (inputs, context) => applyPatch(inputs, paths, context), 'default', PATCH_WRITE_CAPABILITIES, PATCH_WRITE_GUIDANCE)
}

export function inspectPatchTargets(patchText: string): PatchTargetPaths {
  const readSet = new Set<string>(), writeSet = new Set<string>()
  const addBoth = (p: string): void => { readSet.add(p); writeSet.add(p) }
  try {
    for (const op of parsePatch(patchText).operations) {
      if (op.kind === 'add') writeSet.add(op.filePath)
      else {
        addBoth(op.filePath)
        if (op.kind === 'update' && op.moveTo !== undefined) addBoth(op.moveTo)
      }
    }
  } catch {
    for (const rawLine of unwrapOptionalCodeFence(patchText.replaceAll('\r\n', '\n')).split('\n')) {
      const m1 = /^\*\*\*\s+(?:Update|Delete)\s+File:\s*(.+)$/.exec(rawLine)
      if (m1?.[1]) { const c = cleanHeaderPath(m1[1]); if (c) addBoth(c); continue }
      const m2 = /^\*\*\*\s+(?:Add\s+File|Move\s+to):\s*(.+)$/.exec(rawLine)
      if (m2?.[1]) { const c = cleanHeaderPath(m2[1]); if (c) writeSet.add(c); continue }
      const m3 = /^rename\s+(?:from|to)\s+(.+)$/.exec(rawLine)
      if (m3?.[1]) { const c = cleanHeaderPath(m3[1]); if (c) addBoth(c); continue }
      const m4 = /^(?:---|\+\+\+)\s+(.+)$/.exec(rawLine)
      if (m4?.[1]) {
        const raw = stripUnifiedTimestamp(m4[1].trim())
        if (raw && raw !== '/dev/null') {
          const stripped = (rawLine.startsWith('--- ') && raw.startsWith('a/')) || (rawLine.startsWith('+++ ') && raw.startsWith('b/')) ? raw.slice(2) : raw
          const c = cleanHeaderPath(stripped)
          if (c) addBoth(c)
        }
      }
    }
  }
  const readPaths = [...readSet], writePaths = [...writeSet]
  return { allPaths: [...new Set([...readPaths, ...writePaths])], readPaths, writePaths }
}

export function parsePatch(rawPatch: string): ParsedPatch {
  const normalized = unwrapOptionalCodeFence(rawPatch.replaceAll('\r\n', '\n'))
  if (!normalized.trim()) throw new ValidationError('patch', 'must not be empty', rawPatch)
  const lines = normalized.split('\n')
  if (normalized.endsWith('\n') && lines[lines.length - 1] === '') lines.pop()
  const first = lines.find(line => line.trim().length > 0)?.trim() ?? ''
  if (first === '*** Begin Patch' || first.startsWith('*** Update File:') || first.startsWith('*** Add File:') || first.startsWith('*** Delete File:')) {
    return { format: 'v4a', operations: parseV4aPatch(lines) }
  }
  return { format: 'unified', operations: parseUnifiedPatch(lines) }
}

const isV4aDirective = (line: string): boolean =>
  line.startsWith('*** Update File:') || line.startsWith('*** Add File:') || line.startsWith('*** Delete File:') || line.trim() === '*** End Patch'

const isHunkStart = (line: string): boolean =>
  line === '@@' || line.startsWith('@@ ') || line.startsWith('@@\t') || /^@@\s*-\d+/.test(line)

function hasNonBlankBeforeV4aDirective(lines: readonly string[], start: number): boolean {
  for (let i = start; i < lines.length; i += 1) {
    if (isV4aDirective(lines[i]!)) return false
    if (lines[i]!.trim() !== '') return true
  }
  return false
}

function parseV4aPatch(lines: readonly string[]): readonly PatchOperation[] {
  const ops: PatchOperation[] = []
  let i = 0, sawBegin = false, sawEnd = false
  while (i < lines.length && lines[i]!.trim() === '') i += 1
  if (i < lines.length && lines[i]!.trim() === '*** Begin Patch') { sawBegin = true; i += 1 }

  while (i < lines.length) {
    const line = lines[i]!, trimmed = line.trim()
    if (!trimmed) { i += 1; continue }
    if (trimmed === '*** End Patch') { sawEnd = true; i += 1; break }

    if (line.startsWith('*** Add File:')) {
      const filePath = requirePatchPath(line.slice(13), 'Add File')
      i += 1
      const added: string[] = []
      let noNewline = false
      while (i < lines.length && !isV4aDirective(lines[i]!)) {
        const cur = lines[i]!
        if (cur.startsWith('\\ No newline at end of file')) { noNewline = true; i += 1; continue }
        if (cur === '' && !hasNonBlankBeforeV4aDirective(lines, i + 1)) { i += 1; continue }
        if (!cur.startsWith('+')) {
          throw new ValidationError('patch', `invalid line in "*** Add File: ${filePath}" at patch line ${i + 1}: expected '+' prefix, got ${JSON.stringify(cur.slice(0, 60))}`, filePath)
        }
        added.push(cur.slice(1))
        i += 1
      }
      ops.push({ kind: 'add', filePath, content: added.length ? added.join('\n') + (noNewline ? '' : '\n') : '' })
      continue
    }

    if (line.startsWith('*** Delete File:')) {
      const filePath = requirePatchPath(line.slice(16), 'Delete File')
      i += 1
      while (i < lines.length && lines[i]!.trim() === '' && !isV4aDirective(lines[i]!)) i += 1
      if (i < lines.length && !isV4aDirective(lines[i]!)) {
        throw new ValidationError('patch', `unexpected content under "*** Delete File: ${filePath}" at patch line ${i + 1}`, filePath)
      }
      ops.push({ kind: 'delete', filePath })
      continue
    }

    if (line.startsWith('*** Update File:')) {
      const filePath = requirePatchPath(line.slice(16), 'Update File')
      i += 1
      let moveTo: string | undefined
      if (i < lines.length && lines[i]!.startsWith('*** Move to:')) {
        moveTo = requirePatchPath(lines[i]!.slice(12), 'Move to')
        i += 1
      }
      const hunks: PatchHunk[] = []
      while (i < lines.length && !isV4aDirective(lines[i]!)) {
        const cur = lines[i]!
        if (cur.trim() === '' && !hasNonBlankBeforeV4aDirective(lines, i + 1)) { i += 1; continue }
        let header = '@@', anchorHeader: string | undefined, oldStartHint: number | undefined
        if (isHunkStart(cur)) {
          header = cur
          ;({ anchorHeader, oldStartHint } = parseHunkHeaderMetadata(cur))
          i += 1
        } else if (!cur.startsWith(' ') && !cur.startsWith('-') && !cur.startsWith('+')) {
          throw new ValidationError('patch', `invalid hunk header in "*** Update File: ${filePath}" at patch line ${i + 1}: expected "@@", got ${JSON.stringify(cur.slice(0, 60))}`, filePath)
        }
        const hunkLines: PatchHunkLine[] = []
        let eofAnchored = false, noNewlineAtEnd = false
        while (i < lines.length && !isV4aDirective(lines[i]!)) {
          const item = lines[i]!
          if (isHunkStart(item)) break
          if (item.trim() === '*** End of File') { eofAnchored = true; i += 1; break }
          if (item.startsWith('\\ No newline at end of file')) { noNewlineAtEnd = true; i += 1; continue }
          if (item === '') {
            if (hasContinuationInV4aHunk(lines, i + 1)) { hunkLines.push({ kind: 'context', text: '' }); i += 1; continue }
            i += 1; break
          }
          const kind = prefixToKind(item[0])
          if (!kind) {
            throw new ValidationError('patch', `invalid hunk line in "${filePath}" (${header}) at patch line ${i + 1}: expected ' ', '-', or '+' prefix, got ${JSON.stringify(item.slice(0, 60))}`, filePath)
          }
          hunkLines.push({ kind, text: item.slice(1) })
          i += 1
        }
        if (!hunkLines.length) throw new ValidationError('patch', `empty hunk (${header}) in "${filePath}"`, filePath)
        hunks.push({
          header, lines: hunkLines,
          ...(anchorHeader === undefined ? {} : { anchorHeader }),
          ...(oldStartHint === undefined ? {} : { oldStartHint }),
          ...(eofAnchored ? { eofAnchored: true } : {}),
          ...(noNewlineAtEnd ? { noNewlineAtEnd: true } : {}),
        })
      }
      if (!hunks.length && moveTo === undefined) throw new ValidationError('patch', `"*** Update File: ${filePath}" contains no hunks`, filePath)
      ops.push({ kind: 'update', filePath, ...(moveTo === undefined ? {} : { moveTo }), hunks })
      continue
    }

    throw new ValidationError('patch', `unrecognized V4A patch directive at line ${i + 1}: ${JSON.stringify(line.slice(0, 80))}`, line)
  }

  if (sawBegin && !sawEnd) throw new ValidationError('patch', 'missing "*** End Patch" terminator (patch may be truncated)')
  if (!ops.length) throw new ValidationError('patch', 'patch contains no file operations')
  return ops
}

function parseUnifiedPatch(lines: readonly string[]): readonly PatchOperation[] {
  const ops: PatchOperation[] = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]!
    if (!line.trim()) { i += 1; continue }
    let gitUsedAb = false, gitOld: string | undefined, gitNew: string | undefined
    let renameFrom: string | undefined, renameTo: string | undefined
    let newFileMode = false, deletedFileMode = false

    if (line.startsWith('diff --git ')) {
      const m = /^diff --git "?a\/(.+?)"? "?b\/(.+?)"?$/.exec(line)
      if (m?.[1] && m[2]) { gitUsedAb = true; gitOld = m[1]; gitNew = m[2] }
      i += 1
      while (i < lines.length && !lines[i]!.startsWith('diff --git ') && !lines[i]!.startsWith('--- ')) {
        const meta = lines[i]!
        if (meta.startsWith('rename from ')) renameFrom = requirePatchPath(meta.slice(12), 'rename from')
        else if (meta.startsWith('rename to ')) renameTo = requirePatchPath(meta.slice(10), 'rename to')
        else if (meta.startsWith('new file mode ')) newFileMode = true
        else if (meta.startsWith('deleted file mode ')) deletedFileMode = true
        i += 1
      }
      if (i >= lines.length || !lines[i]!.startsWith('--- ')) {
        if (renameFrom !== undefined && renameTo !== undefined) { ops.push({ kind: 'update', filePath: renameFrom, moveTo: renameTo, hunks: [] }); continue }
        if (newFileMode && gitNew !== undefined) { ops.push({ kind: 'add', filePath: gitNew, content: '' }); continue }
        if (deletedFileMode && gitOld !== undefined) { ops.push({ kind: 'delete', filePath: gitOld }); continue }
        throw new ValidationError('patch', `incomplete diff --git section starting with ${JSON.stringify(line)}`)
      }
    } else if (line.startsWith('Index: ') || line.startsWith('===') || line.startsWith('index ')) {
      i += 1; continue
    } else if (line.startsWith('rename from ')) {
      renameFrom = requirePatchPath(line.slice(12), 'rename from'); i += 1
      if (i < lines.length && lines[i]!.startsWith('rename to ')) { renameTo = requirePatchPath(lines[i]!.slice(10), 'rename to'); i += 1 }
      if ((i >= lines.length || !lines[i]!.startsWith('--- ')) && renameFrom !== undefined && renameTo !== undefined) {
        ops.push({ kind: 'update', filePath: renameFrom, moveTo: renameTo, hunks: [] }); continue
      }
    }

    const oldHeader = lines[i], newHeader = lines[i + 1]
    if (!oldHeader?.startsWith('--- ')) {
      throw new ValidationError('patch', `expected unified diff file header ("--- <path>") at patch line ${i + 1}, got ${JSON.stringify((oldHeader ?? '').slice(0, 80))}`)
    }
    if (!newHeader?.startsWith('+++ ')) {
      throw new ValidationError('patch', `expected "+++ <path>" immediately after "${oldHeader}" at patch line ${i + 2}`)
    }
    i += 2

    const rawOld = stripUnifiedTimestamp(oldHeader.slice(4).trim())
    const rawNew = stripUnifiedTimestamp(newHeader.slice(4).trim())
    const stripAb = gitUsedAb || (rawOld === '/dev/null' && rawNew.startsWith('b/')) || (rawNew === '/dev/null' && rawOld.startsWith('a/')) || (rawOld.startsWith('a/') && rawNew.startsWith('b/'))
    const oldPath = rawOld === '/dev/null' ? undefined : requirePatchPath(stripAb && rawOld.startsWith('a/') ? rawOld.slice(2) : rawOld, '---')
    const newPath = rawNew === '/dev/null' ? undefined : requirePatchPath(stripAb && rawNew.startsWith('b/') ? rawNew.slice(2) : rawNew, '+++')

    const hunks: PatchHunk[] = []
    while (i < lines.length) {
      const cur = lines[i]!
      if (cur.startsWith('diff --git ') || cur.startsWith('--- ') || cur.startsWith('Index: ') || cur.startsWith('rename from ')) break
      if (!cur.trim()) { i += 1; continue }
      const hm = /^@@\s*-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s*@@(.*)$/.exec(cur)
      if (!hm) throw new ValidationError('patch', `invalid unified diff hunk header at patch line ${i + 1}: ${JSON.stringify(cur.slice(0, 80))}`)
      const oldStartHint = Number.parseInt(hm[1]!, 10)
      const declaredOld = hm[2] === undefined ? 1 : Number.parseInt(hm[2], 10)
      const declaredNew = hm[4] === undefined ? 1 : Number.parseInt(hm[4], 10)
      const anchorHeader = hm[5]?.trim() || undefined
      i += 1
      const hunkLines: PatchHunkLine[] = []
      let seenOld = 0, seenNew = 0, noNewlineAtEnd = false
      while (i < lines.length) {
        const item = lines[i]!
        if (item.startsWith('\\ No newline at end of file')) { noNewlineAtEnd = true; i += 1; continue }
        const satisfied = seenOld >= declaredOld && seenNew >= declaredNew
        if (item.startsWith('diff --git ') || item.startsWith('@@ ') || item === '@@'
          || (satisfied && (item.startsWith('--- ') || item.startsWith('Index: ') || item.startsWith('rename from ')))) break
        if (item === '') {
          if (satisfied) { i += 1; break }
          hunkLines.push({ kind: 'context', text: '' }); seenOld += 1; seenNew += 1; i += 1; continue
        }
        const kind = prefixToKind(item[0])
        if (!kind) {
          if (satisfied) break
          throw new ValidationError('patch', `invalid unified diff line in "${newPath ?? oldPath ?? 'unknown'}" (${cur}) at patch line ${i + 1}: ${JSON.stringify(item.slice(0, 60))}`)
        }
        hunkLines.push({ kind, text: item.slice(1) })
        if (kind !== 'add') seenOld += 1
        if (kind !== 'del') seenNew += 1
        i += 1
      }
      hunks.push({
        header: cur, oldStartHint, lines: hunkLines,
        ...(anchorHeader === undefined ? {} : { anchorHeader }),
        ...(noNewlineAtEnd ? { noNewlineAtEnd: true } : {}),
      })
    }

    if (oldPath === undefined && newPath !== undefined) {
      const added: string[] = []
      let noNewline = false
      for (const hunk of hunks) {
        for (const l of hunk.lines) {
          if (l.kind !== 'add') throw new ValidationError('patch', `new file diff for "${newPath}" may only contain '+' lines (${hunk.header})`, newPath)
          added.push(l.text)
        }
        if (hunk.noNewlineAtEnd) noNewline = true
      }
      ops.push({ kind: 'add', filePath: newPath, content: added.length ? added.join('\n') + (noNewline ? '' : '\n') : '' })
    } else if (oldPath !== undefined && newPath === undefined) {
      ops.push({ kind: 'delete', filePath: oldPath, ...(hunks.length ? { hunks } : {}) })
    } else if (oldPath !== undefined && newPath !== undefined) {
      const src = renameFrom ?? oldPath, dst = renameTo ?? newPath
      const moveTo = dst !== src ? dst : undefined
      if (!hunks.length && moveTo === undefined) throw new ValidationError('patch', `unified diff for "${src}" contains no hunks`, src)
      ops.push({ kind: 'update', filePath: src, ...(moveTo === undefined ? {} : { moveTo }), hunks })
    } else {
      throw new ValidationError('patch', 'unified diff cannot have both --- /dev/null and +++ /dev/null')
    }
  }
  if (!ops.length) throw new ValidationError('patch', 'patch contains no recognizable V4A or unified diff operations')
  return ops
}

interface VirtualFile {
  readonly absolutePath: string
  readonly displayPath: string
  readonly exists: boolean
  readonly content: string
  readonly mode: number
  readonly originalExists: boolean
  readonly originalContent: string | undefined
  readonly originalMode: number | undefined
}

interface ResolvedOpPaths {
  readonly sourceAbs: string
  readonly sourceRel: string
  readonly destAbs?: string
  readonly destRel?: string
}

export async function applyPatch(
  inputs: JsonObject,
  paths: WorkspacePathResolver,
  context?: FileToolContext,
  tracker: FileStateTracker = fileStateTracker,
): Promise<string> {
  const patchText = requiredString(inputs, 'patch')
  const dryRun = optionalBoolean(inputs, 'dry_run', false)
  const parsed = parsePatch(patchText)

  const allTargets = new Set<string>()
  const resolvedOps: ResolvedOpPaths[] = await Promise.all(parsed.operations.map(async op => {
    const sourceAbs = await paths.resolve(op.filePath)
    const sourceRel = (await paths.relative(sourceAbs)).replaceAll('\\', '/')
    allTargets.add(sourceAbs)
    if (op.kind === 'update' && op.moveTo !== undefined) {
      const destAbs = await paths.resolve(op.moveTo)
      const destRel = (await paths.relative(destAbs)).replaceAll('\\', '/')
      allTargets.add(destAbs)
      return { sourceAbs, sourceRel, destAbs, destRel }
    }
    return { sourceAbs, sourceRel }
  }))

  const recheckedMap = new Map<string, string>()
  await Promise.all([...allTargets].map(async target => { recheckedMap.set(target, await paths.recheck(target)) }))

  const virtualFs = new Map<string, VirtualFile>()
  const sessionId = context?.sessionId

  const loadVirtualFile = async (rawAbs: string, displayPath: string, verifyFreshness: boolean): Promise<VirtualFile> => {
    const abs = recheckedMap.get(rawAbs) ?? rawAbs
    const existing = virtualFs.get(abs)
    if (existing !== undefined) return existing
    let linkStats
    try { linkStats = await lstat(abs) } catch (error) {
      if (!isMissingFileError(error)) throw error
      const missing: VirtualFile = {
        absolutePath: abs, displayPath, exists: false, content: '', mode: 0o644,
        originalExists: false, originalContent: undefined, originalMode: undefined,
      }
      virtualFs.set(abs, missing)
      return missing
    }
    if (linkStats.isDirectory()) throw new ValidationError('patch', `"${displayPath}" is a directory, not a regular file`, displayPath)
    const fileStats = linkStats.isSymbolicLink() ? await stat(abs) : linkStats
    if (!fileStats.isFile()) throw new ValidationError('patch', `"${displayPath}" must refer to a regular file`, displayPath)
    const currentContent = await readFile(abs, 'utf8')
    if (currentContent.includes('\0')) throw new ValidationError('patch', `"${displayPath}" appears to be a binary file and cannot be patched`, displayPath)
    if (verifyFreshness) {
      assertTrackedFileFresh({
        absolutePath: abs, currentContent, displayPath, mtimeMs: fileStats.mtimeMs, sessionId, size: fileStats.size, toolName: 'ApplyPatchTool',
      }, tracker)
    }
    const loaded: VirtualFile = {
      absolutePath: abs, displayPath, exists: true, content: currentContent, mode: fileStats.mode,
      originalExists: true, originalContent: currentContent, originalMode: fileStats.mode,
    }
    virtualFs.set(abs, loaded)
    return loaded
  }

  const summaryActions: string[] = []
  const editedSourceRelPaths: string[] = []
  let totalHunksApplied = 0, indentFallbackCount = 0

  for (let opIndex = 0; opIndex < parsed.operations.length; opIndex += 1) {
    const op = parsed.operations[opIndex]!, resolved = resolvedOps[opIndex]!
    if (op.kind === 'add') {
      const target = await loadVirtualFile(resolved.sourceAbs, op.filePath, false)
      if (target.exists) {
        throw new ValidationError('patch', `cannot add "${op.filePath}": file already exists (use "*** Update File: ${op.filePath}" to modify an existing file)`, op.filePath)
      }
      await ensureNoFileBlockingParent(target.absolutePath, op.filePath, virtualFs)
      virtualFs.set(target.absolutePath, { ...target, displayPath: resolved.sourceRel, exists: true, content: op.content, mode: 0o644 })
      summaryActions.push(`A ${resolved.sourceRel}`)
      editedSourceRelPaths.push(resolved.sourceRel)
      continue
    }

    if (op.kind === 'delete') {
      const target = await loadVirtualFile(resolved.sourceAbs, op.filePath, true)
      if (!target.exists) throw new ValidationError('patch', `cannot delete "${op.filePath}": file does not exist`, op.filePath)
      if (op.hunks?.length) {
        if (applyHunksToContent(target.content, op.hunks, op.filePath).content.trim() !== '') {
          throw new ValidationError('patch', `deletion diff for "${op.filePath}" did not match the complete file contents on disk`, op.filePath)
        }
      }
      virtualFs.set(target.absolutePath, { ...target, displayPath: resolved.sourceRel, exists: false, content: '' })
      summaryActions.push(`D ${resolved.sourceRel}`)
      continue
    }

    const src = await loadVirtualFile(resolved.sourceAbs, op.filePath, true)
    if (!src.exists) throw new ValidationError('patch', `cannot update "${op.filePath}": file does not exist`, op.filePath)
    const applied = op.hunks.length ? applyHunksToContent(src.content, op.hunks, op.filePath) : { content: src.content, indentMatches: 0 }
    totalHunksApplied += op.hunks.length
    indentFallbackCount += applied.indentMatches

    if (resolved.destAbs !== undefined && resolved.destRel !== undefined) {
      const destChecked = recheckedMap.get(resolved.destAbs) ?? resolved.destAbs
      if (destChecked !== src.absolutePath) {
        const destLabel = op.moveTo ?? resolved.destRel
        const dest = await loadVirtualFile(resolved.destAbs, destLabel, false)
        if (dest.exists) throw new ValidationError('patch', `cannot move "${op.filePath}" to "${destLabel}": destination already exists`, destLabel)
        await ensureNoFileBlockingParent(dest.absolutePath, destLabel, virtualFs)
        virtualFs.set(src.absolutePath, { ...src, displayPath: resolved.sourceRel, exists: false, content: '' })
        virtualFs.set(dest.absolutePath, { ...dest, displayPath: resolved.destRel, exists: true, content: applied.content, mode: src.mode })
        summaryActions.push(`R ${resolved.sourceRel} -> ${resolved.destRel}`)
        editedSourceRelPaths.push(resolved.destRel)
        continue
      }
    }

    virtualFs.set(src.absolutePath, { ...src, displayPath: resolved.sourceRel, exists: true, content: applied.content })
    summaryActions.push(`M ${resolved.sourceRel}`)
    editedSourceRelPaths.push(resolved.sourceRel)
  }

  if (dryRun) {
    return `Dry run succeeded: ${summaryActions.length} operation(s), ${totalHunksApplied} hunk(s) verified (${summaryActions.join(', ')}).`
  }

  // Re-validate containment immediately before mutating disk.
  await Promise.all([...virtualFs.keys()].map(target => paths.recheck(target)))

  const committed: VirtualFile[] = []
  try {
    for (const entry of virtualFs.values()) {
      if (entry.originalExists && !entry.exists) { await rm(entry.absolutePath); committed.push(entry) }
    }
    for (const entry of virtualFs.values()) {
      if (!entry.exists || (entry.originalExists && entry.content === entry.originalContent)) continue
      await mkdir(dirname(entry.absolutePath), { recursive: true })
      if (entry.originalExists) await atomicWriteText(entry.absolutePath, entry.content, { mode: entry.mode })
      else await writeFile(entry.absolutePath, entry.content, { flag: 'wx', mode: entry.mode })
      committed.push(entry)
    }
  } catch (commitError) {
    for (const entry of committed.reverse()) {
      try {
        if (entry.originalExists && entry.originalContent !== undefined) {
          await mkdir(dirname(entry.absolutePath), { recursive: true })
          await atomicWriteText(entry.absolutePath, entry.originalContent, { mode: entry.originalMode ?? 0o644 })
        } else if (!entry.originalExists) {
          await rm(entry.absolutePath, { force: true })
        }
      } catch { /* preserve original commit error */ }
    }
    throw commitError
  }

  if (sessionId) {
    await Promise.all([...virtualFs.values()].map(async entry => {
      if (!entry.exists) { tracker.forget(sessionId, entry.absolutePath); return }
      const st = await stat(entry.absolutePath)
      tracker.record(sessionId, entry.absolutePath, entry.content, { mtimeMs: st.mtimeMs, partialView: false, size: st.size })
    }))
  }

  const indentNote = indentFallbackCount > 0
    ? ` (${indentFallbackCount} hunk${indentFallbackCount === 1 ? '' : 's'} matched via uniform indentation normalization)`
    : ''
  const related = editedSourceRelPaths.length ? discoverRelatedTests(paths.root, editedSourceRelPaths) : undefined
  const relatedSuffix = related?.hint ? `\n${related.hint}` : ''
  return `Applied patch across ${summaryActions.length} operation(s), ${totalHunksApplied} hunk(s)${indentNote}: ${summaryActions.join(', ')}.${relatedSuffix}`
}

function splitFileLines(content: string): { readonly lines: string[]; readonly hasTrailingNewline: boolean; readonly lineEnding: '\n' | '\r\n' } {
  const lineEnding: '\n' | '\r\n' = content.includes('\r\n') && !/(^|[^\r])\n/.test(content) ? '\r\n' : '\n'
  const normalized = lineEnding === '\r\n' ? content.replaceAll('\r\n', '\n') : content
  if (normalized === '') return { lines: [], hasTrailingNewline: false, lineEnding }
  const hasTrailingNewline = normalized.endsWith('\n')
  const body = hasTrailingNewline ? normalized.slice(0, -1) : normalized
  return { lines: body === '' ? [''] : body.split('\n'), hasTrailingNewline, lineEnding }
}

function applyHunksToContent(
  originalContent: string,
  hunks: readonly PatchHunk[],
  displayPath: string,
): { readonly content: string; readonly indentMatches: number } {
  const state = splitFileLines(originalContent)
  const working = [...state.lines]
  let hasTrailingNewline = state.hasTrailingNewline, cursor = 0, lineDelta = 0, indentMatches = 0

  for (let idx = 0; idx < hunks.length; idx += 1) {
    const hunk = hunks[idx]!
    const oldLines = hunk.lines.filter(l => l.kind !== 'add').map(l => l.text)
    const rawNewLines = hunk.lines.filter(l => l.kind !== 'del').map(l => l.text)

    if (!oldLines.length) {
      let insertAt: number
      if (!working.length) { insertAt = 0; hasTrailingNewline = !hunk.noNewlineAtEnd }
      else if (hunk.oldStartHint !== undefined) insertAt = Math.max(cursor, Math.min(working.length, hunk.oldStartHint === 0 ? 0 : hunk.oldStartHint - 1 + lineDelta))
      else if (hunk.eofAnchored) insertAt = working.length
      else throw new ValidationError('patch', `failed to apply ${displayPath} hunk #${idx + 1} (${hunk.header}): pure insertion hunk has no surrounding context lines on a non-empty file`, displayPath)
      working.splice(insertAt, 0, ...rawNewLines)
      cursor = insertAt + rawNewLines.length
      lineDelta += rawNewLines.length
      if (cursor === working.length && hunk.noNewlineAtEnd) hasTrailingNewline = false
      continue
    }

    const match = locateHunkMatch(working, oldLines, rawNewLines, hunk, cursor, lineDelta)
    if (!match.ok) throw new ValidationError('patch', formatHunkFailureDiagnostic(displayPath, idx + 1, hunk, working, oldLines, match.reason), displayPath)
    if (match.viaUniformIndent) indentMatches += 1
    const touchesEof = match.startIndex + oldLines.length === working.length
    working.splice(match.startIndex, oldLines.length, ...match.adaptedNewLines)
    cursor = match.startIndex + match.adaptedNewLines.length
    lineDelta += match.adaptedNewLines.length - oldLines.length
    if (touchesEof) {
      if (hunk.noNewlineAtEnd) hasTrailingNewline = false
      else if (working.length && originalContent === '') hasTrailingNewline = true
    }
  }

  const content = !working.length ? '' : working.join(state.lineEnding) + (hasTrailingNewline ? state.lineEnding : '')
  return { content, indentMatches }
}

type HunkFailReason =
  | { readonly kind: 'ambiguous_exact' | 'ambiguous_indent'; readonly candidateLines: readonly number[] }
  | { readonly kind: 'overlap_prior_hunk'; readonly matchedLine: number; readonly cursorLine: number }
  | { readonly kind: 'not_found' }

type HunkMatchResult =
  | { readonly ok: true; readonly startIndex: number; readonly adaptedNewLines: readonly string[]; readonly viaUniformIndent: boolean }
  | { readonly ok: false; readonly reason: HunkFailReason }

function locateHunkMatch(
  fileLines: readonly string[],
  oldLines: readonly string[],
  newLines: readonly string[],
  hunk: PatchHunk,
  cursor: number,
  lineDelta: number,
): HunkMatchResult {
  const len = oldLines.length
  if (len > fileLines.length) return { ok: false, reason: { kind: 'not_found' } }

  const exactAt: number[] = []
  for (let s = cursor; s <= fileLines.length - len; s += 1) {
    if (hunk.eofAnchored && s + len !== fileLines.length) continue
    if (windowMatchesExact(fileLines, s, oldLines)) exactAt.push(s)
  }
  if (exactAt.length === 1) return { ok: true, startIndex: exactAt[0]!, adaptedNewLines: newLines, viaUniformIndent: false }
  if (exactAt.length > 1) {
    const picked = disambiguateCandidates(fileLines, exactAt, hunk, lineDelta)
    if (picked !== undefined) return { ok: true, startIndex: picked, adaptedNewLines: newLines, viaUniformIndent: false }
    return { ok: false, reason: { kind: 'ambiguous_exact', candidateLines: exactAt.map(i => i + 1) } }
  }

  for (let s = 0; s < Math.min(cursor, fileLines.length - len + 1); s += 1) {
    if (windowMatchesExact(fileLines, s, oldLines)) {
      return { ok: false, reason: { kind: 'overlap_prior_hunk', matchedLine: s + 1, cursorLine: cursor + 1 } }
    }
  }

  const indentMatches: Array<{ readonly startIndex: number; readonly adaptedNewLines: readonly string[] }> = []
  const allMatches: number[] = []
  for (let s = 0; s <= fileLines.length - len; s += 1) {
    if (hunk.eofAnchored && s + len !== fileLines.length) continue
    const adapted = tryUniformLeadingIndentationMatch(fileLines, s, oldLines, newLines)
    if (adapted) {
      allMatches.push(s)
      if (s >= cursor) indentMatches.push({ startIndex: s, adaptedNewLines: adapted })
    }
  }
  if (allMatches.length === 1 && indentMatches.length === 1) {
    return { ok: true, ...indentMatches[0]!, viaUniformIndent: true }
  }
  if (allMatches.length > 1) return { ok: false, reason: { kind: 'ambiguous_indent', candidateLines: allMatches.map(i => i + 1) } }
  return { ok: false, reason: { kind: 'not_found' } }
}

function windowMatchesExact(fileLines: readonly string[], start: number, oldLines: readonly string[]): boolean {
  for (let o = 0; o < oldLines.length; o += 1) if (fileLines[start + o] !== oldLines[o]) return false
  return true
}

function disambiguateCandidates(fileLines: readonly string[], candidates: readonly number[], hunk: PatchHunk, lineDelta: number): number | undefined {
  const anchor = hunk.anchorHeader?.trim()
  if (anchor) {
    const hits: number[] = []
    for (let i = 0; i < fileLines.length; i += 1) if (fileLines[i]!.includes(anchor)) hits.push(i)
    if (hits.length === 1) {
      const after = candidates.find(c => c >= hits[0]!)
      if (after !== undefined) return after
    }
  }
  if (hunk.oldStartHint !== undefined && hunk.oldStartHint > 0) {
    const expected = hunk.oldStartHint - 1 + lineDelta
    const exact = candidates.filter(c => c === expected)
    if (exact.length === 1) return exact[0]
    const nearby = candidates.filter(c => Math.abs(c - expected) <= 3)
    if (nearby.length === 1) return nearby[0]
  }
  return undefined
}

function tryUniformLeadingIndentationMatch(
  fileLines: readonly string[],
  start: number,
  oldLines: readonly string[],
  newLines: readonly string[],
): readonly string[] | undefined {
  const nonBlank: number[] = []
  for (let o = 0; o < oldLines.length; o += 1) {
    const dTrim = fileLines[start + o]!.trimStart(), pTrim = oldLines[o]!.trimStart()
    if (dTrim !== pTrim) return undefined
    if (pTrim.length) nonBlank.push(o)
  }
  if (!nonBlank.length) return undefined
  const diskIndents = nonBlank.map(o => /^[ \t]*/.exec(fileLines[start + o]!)?.[0] ?? '')
  const patchIndents = nonBlank.map(o => /^[ \t]*/.exec(oldLines[o]!)?.[0] ?? '')
  const minDisk = commonPrefix(diskIndents), minPatch = commonPrefix(patchIndents)
  for (let i = 0; i < nonBlank.length; i += 1) {
    if (diskIndents[i]!.slice(minDisk.length) !== patchIndents[i]!.slice(minPatch.length)) return undefined
  }
  for (const line of newLines) {
    if (line.trimStart().length && !line.startsWith(minPatch)) return undefined
  }
  return newLines.map(l => (l.trimStart().length ? minDisk + l.slice(minPatch.length) : ''))
}

function formatHunkFailureDiagnostic(
  displayPath: string,
  hunkNumber: number,
  hunk: PatchHunk,
  fileLines: readonly string[],
  oldLines: readonly string[],
  reason: HunkFailReason,
): string {
  const base = `ApplyPatchTool failed on "${displayPath}" at hunk #${hunkNumber} (${hunk.header}) — zero files were modified.`
  if (!fileLines.length) return `${base} File "${displayPath}" is currently empty (0 lines).`
  if (reason.kind === 'ambiguous_exact') {
    return `${base} Hunk context is ambiguous and matches ${reason.candidateLines.length} locations (lines ${reason.candidateLines.join(', ')}); include more surrounding context lines or a specific @@ header.`
  }
  if (reason.kind === 'ambiguous_indent') {
    return `${base} Whitespace/indentation mismatch: matches ${reason.candidateLines.length} locations when leading indentation is normalized (lines ${reason.candidateLines.join(', ')}); match exact on-disk indentation and add context.`
  }
  if (reason.kind === 'overlap_prior_hunk') {
    return `${base} Hunk matched at line ${reason.matchedLine}, which overlaps or precedes an earlier hunk ending at line ${reason.cursorLine}; order hunks top-to-bottom without overlapping context.`
  }

  const trimmedNeedles = oldLines.map(l => l.trim())
  if (oldLines.length && oldLines.length <= fileLines.length && trimmedNeedles.some(Boolean)) {
    for (let s = 0; s <= fileLines.length - oldLines.length; s += 1) {
      let ok = true
      for (let o = 0; o < oldLines.length; o += 1) if (fileLines[s + o]!.trim() !== trimmedNeedles[o]) { ok = false; break }
      if (ok) {
        return `${base} Indentation/whitespace mismatch near line ${s + 1} (non-uniform indentation or trailing whitespace differs from disk). On-disk lines:\n${renderPreview(fileLines, s, Math.min(oldLines.length, 6))}`
      }
    }
  }

  const closest = findClosestCandidateWindow(fileLines, trimmedNeedles, hunk.oldStartHint)
  return `${base} Context/deletion lines did not match disk; closest candidate near line ${closest + 1}:\n${renderPreview(fileLines, closest, Math.min(Math.max(oldLines.length, 3), 6))}`
}

function findClosestCandidateWindow(fileLines: readonly string[], needles: readonly string[], oldStartHint: number | undefined): number {
  const len = Math.min(Math.max(needles.length, 1), fileLines.length)
  let bestStart = oldStartHint && oldStartHint > 0 ? Math.min(Math.max(0, oldStartHint - 1), Math.max(0, fileLines.length - len)) : 0
  let bestScore = -1
  for (let s = 0; s <= fileLines.length - len; s += 1) {
    let score = 0
    for (let o = 0; o < len; o += 1) {
      const n = needles[o] ?? '', c = fileLines[s + o]!.trim()
      if (!n && !c) score += 0.1
      else if (n && c === n) score += 3
      else if (n.length >= 4 && c.length >= 4 && (c.includes(n) || n.includes(c))) score += 1.5
      else if (n && c) score += tokenOverlap(n, c)
    }
    if (oldStartHint && oldStartHint > 0) score += Math.max(0, 0.25 - Math.abs(s - (oldStartHint - 1)) * 0.005)
    if (score > bestScore) { bestScore = score; bestStart = s }
  }
  return bestStart
}

function tokenOverlap(left: string, right: string): number {
  const lt = left.split(/[^A-Za-z0-9_]+/).filter(t => t.length >= 2)
  if (!lt.length) return 0
  const rs = new Set(right.split(/[^A-Za-z0-9_]+/).filter(t => t.length >= 2))
  let shared = 0
  for (const t of lt) if (rs.has(t)) shared += 1
  return shared / lt.length
}

function renderPreview(lines: readonly string[], start: number, count: number): string {
  const out: string[] = []
  for (let i = start; i < Math.min(lines.length, start + count); i += 1) {
    const raw = lines[i] ?? ''
    out.push(`  ${i + 1} | ${raw.length <= 140 ? raw : `${raw.slice(0, 140)}…`}`)
  }
  return out.join('\n')
}

async function ensureNoFileBlockingParent(targetAbs: string, displayPath: string, virtualFs: ReadonlyMap<string, VirtualFile>): Promise<void> {
  for (let current = dirname(targetAbs); ;) {
    const virtual = virtualFs.get(current)
    if (virtual !== undefined) {
      if (virtual.exists) {
        throw new ValidationError('patch', `cannot create "${displayPath}" because ancestor "${virtual.displayPath}" is a regular file`, displayPath)
      }
    } else {
      try {
        if (!(await stat(current)).isDirectory()) {
          throw new ValidationError('patch', `cannot create "${displayPath}" because parent path "${current}" is not a directory`, displayPath)
        }
        return
      } catch (error) {
        if (!isMissingFileError(error)) throw error
      }
    }
    const parent = dirname(current)
    if (parent === current) return
    current = parent
  }
}

function commonPrefix(values: readonly string[]): string {
  if (!values.length) return ''
  let p = values[0]!
  for (let i = 1; i < values.length && p.length; i += 1) {
    let k = 0
    while (k < p.length && k < values[i]!.length && p[k] === values[i]![k]) k += 1
    p = p.slice(0, k)
  }
  return p
}

function unwrapOptionalCodeFence(text: string): string {
  const t = text.trim()
  if (!t.startsWith('```') || !t.endsWith('```')) return text
  const nl = t.indexOf('\n')
  if (nl < 0) return text
  const inner = t.slice(nl + 1, -3), first = inner.trimStart()
  return first.startsWith('*** ') || first.startsWith('diff --git ') || first.startsWith('--- ') || first.startsWith('rename from ') ? inner : text
}

function hasContinuationInV4aHunk(lines: readonly string[], start: number): boolean {
  for (let i = start; i < lines.length; i += 1) {
    const l = lines[i]!
    if (isV4aDirective(l) || isHunkStart(l)) return false
    if (l.trim() === '*** End of File') return true
    if (l === '') continue
    return l.startsWith(' ') || l.startsWith('-') || l.startsWith('+')
  }
  return false
}

function parseHunkHeaderMetadata(header: string): { readonly anchorHeader?: string; readonly oldStartHint?: number } {
  const m = /^@@\s*-(\d+)(?:,\d+)?\s+\+\d+(?:,\d+)?\s*@@(.*)$/.exec(header)
  if (m) {
    const anchor = m[2]?.trim()
    return { oldStartHint: Number.parseInt(m[1]!, 10), ...(anchor ? { anchorHeader: anchor } : {}) }
  }
  const rest = header.slice(2).trim()
  return rest ? { anchorHeader: rest } : {}
}

const prefixToKind = (ch: string | undefined): PatchHunkLine['kind'] | undefined =>
  ch === ' ' ? 'context' : ch === '-' ? 'del' : ch === '+' ? 'add' : undefined

const stripUnifiedTimestamp = (raw: string): string => { const tab = raw.indexOf('\t'); return tab >= 0 ? raw.slice(0, tab).trim() : raw }

function cleanHeaderPath(raw: string): string {
  const t = raw.trim()
  return (t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'")) ? t.slice(1, -1).trim() : t
}

function requirePatchPath(raw: string, directive: string): string {
  const cleaned = cleanHeaderPath(raw)
  if (!cleaned || cleaned.includes('\0')) throw new ValidationError('patch', `invalid or empty path in "${directive}" header`, raw)
  return cleaned
}
