// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, mkdtemp, readdir, realpath, rm, unlink } from 'node:fs/promises'
import { devNull, tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'

import type { SubagentWorktree, SubagentWorktreePort } from '../agents/subagentManager.js'
import { parseWorktreeRef, parseWorktreeSource, WorktreeSetupError } from '../agents/worktreeOptions.js'
import { atomicWriteJson, isMissingFileError } from '../core/atomicFs.js'
import { GIT_NO_HOOKS_ARGS, sanitizedGitEnv } from '../core/git.js'
import { errorMessage } from '../core/parse.js'
import { captureWorkingTree } from './workingTreeCapture.js'
import { applyWorkspacePatch, inspectDestination, inspectWorkspaceIntegration, listWorkspaceIntegrations, recoverWorkspaceApply, type WorkspaceApplyResult } from './workspaceApply.js'
import { loadWorkspaceSetup, runWorkspaceSetup } from './workspaceSetup.js'

interface Ownership { id: string; taskId: string; path: string; branch: string; base: string; snapshotTree?: string }

const UUID_RE = /^[a-f0-9-]{36}$/, SHA_RE = /^[a-f0-9]{40,64}$/, SHA256_RE = /^[a-f0-9]{64}$/
const STATUS_ARGS = ['status', '--porcelain', '--untracked-files=all', '--ignored'] as const
const worktreeRegistryMutations = new Map<string, Promise<void>>()

async function mutateWorktreeRegistry<Value>(root: string, operation: () => Promise<Value>): Promise<Value> {
  const pending = (worktreeRegistryMutations.get(root) ?? Promise.resolve()).then(operation)
  const settled = pending.then(() => undefined, () => undefined)
  worktreeRegistryMutations.set(root, settled)
  try { return await pending } finally { if (worktreeRegistryMutations.get(root) === settled) worktreeRegistryMutations.delete(root) }
}

export interface AgentWorkspaceRecord { readonly id: string; readonly taskId?: string; readonly path: string; readonly branch: string; readonly error?: string }
export interface AgentWorkspaceReview extends AgentWorkspaceRecord { readonly setup?: string; readonly reviewId: string; readonly base: string; readonly snapshotTree?: string; readonly head: string; readonly status: string; readonly diff: string }
export interface AgentWorkspaceApplyCheck { readonly destinationState?: string; readonly reviewId: string; readonly destination: string; readonly destinationHead: string; readonly canApply: boolean; readonly checkedAt: string; readonly error?: string }

export interface ManagedAgentWorktrees extends SubagentWorktreePort {
  list(after?: string): Promise<{ records: readonly AgentWorkspaceRecord[]; next?: string }>
  inspect(id: string): Promise<AgentWorkspaceReview>
  checkApply(id: string, reviewId: string, options?: { requireOriginal: boolean }): Promise<AgentWorkspaceApplyCheck>
  apply(id: string, reviewId: string, destinationState: string): Promise<WorkspaceApplyResult>
  recoverIntegration(id: string): ReturnType<typeof recoverWorkspaceApply>
  integrations(after?: string): ReturnType<typeof listWorkspaceIntegrations>
  inspectIntegration(id: string): ReturnType<typeof inspectWorkspaceIntegration>
}

const unlinkQuiet = (path: string): Promise<void> => unlink(path).catch(error => { if (!isMissingFileError(error)) throw error })
const withDeadline = (signal?: AbortSignal): AbortSignal => signal ? AbortSignal.any([signal, AbortSignal.timeout(60_000)]) : AbortSignal.timeout(60_000)
const treeFor = (root: string, id: string): SubagentWorktree => ({ path: join(root, id), branch: `xerxes/agent-${id}` })

async function collectBounded(stream: ReadableStream<Uint8Array>): Promise<string> {
  const reader = stream.getReader(), decoder = new TextDecoder()
  let bytes = 0, text = ''
  try {
    for (;;) {
      const chunk = await reader.read()
      if (chunk.done) return text + decoder.decode()
      if ((bytes += chunk.value.byteLength) > 1_048_576) throw new Error('Agent worktree Git output exceeds 1 MiB; preserve the checkout for inspection')
      text += decoder.decode(chunk.value, { stream: true })
    }
  } finally { reader.releaseLock() }
}

interface WorktreeOptions { setupConfigPath?: string; setupPolicy?: 'configured' | 'disabled' }
type FrozenStart = Pick<Ownership, 'id' | 'taskId' | 'base' | 'snapshotTree'>

/** Git-only isolation adapter. No shared-checkout fallback and no automatic commits. */
export function nativeSubagentWorktrees(repository: string, options: WorktreeOptions = {}): ManagedAgentWorktrees {
  return worktreeHost(repository, options).service
}

/** A trusted offline callback gets a path only. No managed branch, setup, review or Apply record. */
export function withAgentReplayWorktree<T>(repository: string, start: FrozenStart, signal: AbortSignal, use: (path: string) => Promise<T>): Promise<T> {
  return worktreeHost(repository, { setupPolicy: 'disabled' }, signal).replay(start, use)
}

function worktreeHost(repository: string, options: WorktreeOptions, replaySignal?: AbortSignal) {
  const cwd = resolve(repository)
  const gitEnv = replaySignal ? sanitizedGitEnv({ PATH: Bun.env.PATH, SystemRoot: Bun.env.SystemRoot }, {
    GIT_OPTIONAL_LOCKS: '0', GIT_CONFIG_GLOBAL: devNull, GIT_CONFIG_NOSYSTEM: '1', GIT_NO_REPLACE_OBJECTS: '1',
    GIT_NO_LAZY_FETCH: '1', GIT_ALLOW_PROTOCOL: '', GIT_ATTR_NOSYSTEM: '1',
  }) : sanitizedGitEnv(Bun.env, { GIT_OPTIONAL_LOCKS: '0' })

  const git = async (args: readonly string[], directory = cwd, environment: Record<string, string> = {}, raw = false, signal = replaySignal): Promise<string> => {
    signal?.throwIfAborted()
    const proc = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, ...args], { cwd: directory, env: { ...gitEnv, ...environment }, stdout: 'pipe', stderr: 'pipe', signal: withDeadline(signal) })
    let result: [number, string, string]
    try { result = await Promise.all([proc.exited, collectBounded(proc.stdout), collectBounded(proc.stderr)]) }
    catch (error) { proc.kill(); await proc.exited; throw error }
    if (result[0] !== 0) throw new Error(`Agent worktree Git operation failed: ${result[2].trim().slice(0, 4000) || `exit ${result[0]}`}`)
    return raw ? result[1] : result[1].trim()
  }

  const toplevel = () => git(['rev-parse', '--show-toplevel'])
  const storage = async (create = true): Promise<string> => {
    const commonDir = await git(['rev-parse', '--path-format=absolute', '--git-common-dir'])
    // realpath('') is the process cwd: an empty answer would scatter manifests into whatever folder the daemon or test runner started in.
    if (!/^(?:\/|[A-Za-z]:[\\/])/.test(commonDir)) throw new Error('Git did not report an absolute common directory; refusing to place agent worktrees')
    const root = join(await realpath(commonDir), 'xerxes-agent-worktrees')
    if (create) await mkdir(root, { recursive: true, mode: 0o700 })
    const canonical = await realpath(root).catch(error => { if (!create && isMissingFileError(error)) return root; throw error })
    if (canonical !== root) throw new Error('Agent worktree ownership directory must not be a symlink')
    return root
  }

  const ownership = async (tree: SubagentWorktree): Promise<{ record: Ownership; manifest: string }> => {
    const root = await storage(false), id = tree.branch.replace(/^xerxes\/agent-/, '')
    if (!UUID_RE.test(id) || tree.branch !== `xerxes/agent-${id}` || tree.path !== join(root, id)) throw new Error('Worktree is not owned by this agent host')
    const manifest = join(root, `${id}.json`), info = await lstat(manifest)
    if (!info.isFile() || info.size > 65536) throw new Error('Invalid agent worktree manifest file')
    const record = await Bun.file(manifest).json() as Partial<Ownership>
    if (record.id !== id || record.path !== tree.path || record.branch !== tree.branch || typeof record.taskId !== 'string' || typeof record.base !== 'string' || !SHA_RE.test(record.base)) throw new Error('Invalid agent worktree ownership record')
    if (record.snapshotTree !== undefined && (typeof record.snapshotTree !== 'string' || !SHA_RE.test(record.snapshotTree))) throw new Error('Invalid captured workspace tree')
    if (await realpath(tree.path) !== tree.path || await git(['rev-parse', '--show-toplevel'], tree.path) !== tree.path || await git(['branch', '--show-current'], tree.path) !== tree.branch) throw new Error('Agent worktree identity changed; preserve it for review')
    return { record: record as Ownership, manifest }
  }

  const replay = async <T>(start: FrozenStart, use: (path: string) => Promise<T>): Promise<T> => {
    if (!replaySignal || !UUID_RE.test(start.id)) throw new Error('Invalid replay workspace')
    const root = await storage(false), tree = treeFor(root, start.id)
    const verify = async () => {
      const { record } = await ownership(tree)
      if (record.taskId !== start.taskId || record.base !== start.base || record.snapshotTree !== start.snapshotTree
        || await git(['rev-parse', 'HEAD'], tree.path) !== start.base
        || await realpath(await git(['rev-parse', '--path-format=absolute', '--git-common-dir'], tree.path)) !== dirname(root)) {
        throw new Error('Original workspace or captured start changed')
      }
    }
    await verify()
    // A private Git worktree with its own config, HEAD, index and refs. Only immutable
    // objects are borrowed, never owner filters, setup, remotes, logs or live files.
    const objects = join(dirname(root), 'objects')
    if (/[\r\n]/.test(objects) || await realpath(objects) !== objects) throw new Error('Invalid replay object directory')
    const path = await mkdtemp(join(tmpdir(), 'xerxes-replay-'))
    try {
      const format = start.base.length === 40 ? 'sha1' : 'sha256'
      await git(['init', '--template=', `--object-format=${format}`], path)
      await Bun.write(join(path, '.git/objects/info/alternates'), `${objects}\n`, { mode: 0o600 })
      if (await git(['cat-file', '-t', start.base], path) !== 'commit' || (start.snapshotTree !== undefined
        && (start.snapshotTree.length !== start.base.length || await git(['cat-file', '-t', start.snapshotTree], path) !== 'tree'))) {
        throw new Error('Missing frozen replay objects')
      }
      await git(['update-ref', '--no-deref', 'HEAD', start.base], path)
      await git(['read-tree', '--reset', '-u', start.snapshotTree ?? start.base], path)
      await verify()
      replaySignal.throwIfAborted()
      return await use(path)
    } finally { await rm(path, { recursive: true, force: true }) }
  }

  const clean = async (tree: SubagentWorktree, record: Ownership): Promise<boolean> =>
    await git(['rev-parse', 'HEAD'], tree.path) === record.base && (await git(STATUS_ARGS, tree.path)) === ''

  const service: ManagedAgentWorktrees = {
    async list(after) {
      if (after !== undefined && !UUID_RE.test(after)) throw new Error('Invalid workspace cursor')
      const root = await storage(false)
      const names = await readdir(root).catch(error => { if (isMissingFileError(error)) return [] as string[]; throw error })
      if (names.length > 4096) throw new Error('Workspace inventory exceeds 4096 entries; inspect a specific workspace ID')
      const selected = names.filter(n => /^[a-f0-9-]{36}\.json$/.test(n) && (after === undefined || n.slice(0, -5) > after)).sort()
      const records: AgentWorkspaceRecord[] = []
      for (const name of selected.slice(0, 100)) {
        const id = name.slice(0, -5), tree = treeFor(root, id)
        try { records.push({ id, taskId: (await ownership(tree)).record.taskId, ...tree }) }
        catch (error) { records.push({ id, ...tree, error: errorMessage(error) }) }
      }
      return { records, ...(selected.length > 100 ? { next: records.at(-1)!.id } : {}) }
    },

    async inspect(id) {
      if (!UUID_RE.test(id)) throw new Error('Workspace ID must be the allocation UUID from /workspaces')
      const root = await storage(false), tree = treeFor(root, id), { record } = await ownership(tree), baseline = record.snapshotTree ?? record.base
      const head = await git(['rev-parse', 'HEAD'], tree.path), status = await git(STATUS_ARGS, tree.path)
      const index = join(root, `${id}.review-index-${crypto.randomUUID()}`), env = { GIT_INDEX_FILE: index }
      let diff: string
      try {
        await git(['read-tree', baseline], tree.path, env)
        await git(['add', '--intent-to-add', '-A', '--', '.'], tree.path, env)
        diff = await git(['diff', '--no-renames', '--binary', '--no-color', '--no-ext-diff', '--no-textconv', baseline, '--'], tree.path, env, true)
      } finally { await unlinkQuiet(index) }
      const reviewId = new Bun.CryptoHasher('sha256').update(JSON.stringify({ id, base: record.base, snapshotTree: record.snapshotTree, head, diff })).digest('hex')
      const setupFile = Bun.file(join(root, `${id}.setup.json`))
      let setup: string | undefined
      if (await setupFile.exists()) {
        if (setupFile.size > 65536) throw new Error('Workspace setup record exceeds 64 KiB')
        const res = await setupFile.json() as Record<string, unknown>
        setup = ['status', 'error', 'stdout', 'stderr'].filter(k => typeof res[k] === 'string')
          .map(k => `${k}: ${k === 'status' && res[k] === 'running' ? 'incomplete; completion not recorded' : String(res[k]).slice(0, 4000)}`).join('\n')
      }
      return { id, reviewId, taskId: record.taskId, ...tree, base: record.base, ...(record.snapshotTree ? { snapshotTree: record.snapshotTree } : {}), ...(setup === undefined ? {} : { setup }), head, status, diff }
    },

    async checkApply(id, reviewId, options) {
      if (!SHA256_RE.test(reviewId)) throw new Error('Refresh the workspace review before checking integration')
      const review = await service.inspect(id)
      if (review.reviewId !== reviewId) throw new Error('Agent changes changed since review; refresh before checking integration')
      const destination = await toplevel(), destinationHead = await git(['rev-parse', 'HEAD'])
      const base = { reviewId, destination, destinationHead, checkedAt: new Date().toISOString() }
      if (destination === review.path) throw new Error('Cannot integrate a workspace into itself')
      if (!review.diff) return { ...base, canApply: false, error: 'No changes from starting state' }
      const patch = join(await storage(false), `${id}.apply-check-${crypto.randomUUID()}.patch`)
      try {
        await Bun.write(patch, review.diff, { mode: 0o600 })
        try {
          await git(['apply', '--check', '--whitespace=nowarn', patch], destination)
          const snap = await inspectDestination(git, destination, patch)
          if (options?.requireOriginal) {
            // A clean `apply --check` can still merge untested edits outside a
            // hunk. Compare the touched files against the actual dirty start,
            // never the owner's index. New paths already passed apply --check.
            // A commit made meanwhile is fine: only the touched files' content matters.
            const index = `${patch}.index`, env = { GIT_INDEX_FILE: index }
            try {
              await git(['read-tree', review.snapshotTree ?? review.base], destination, env)
              await git(['--literal-pathspecs', 'diff', '--quiet', '--no-ext-diff', '--no-textconv', '--', ...snap.paths], destination, env)
            } finally { await unlinkQuiet(index) }
          }
          return { ...base, destinationHead: snap.head, destinationState: snap.state, canApply: true }
        } catch (error) { return { ...base, canApply: false, error: errorMessage(error) } }
      } finally { await unlinkQuiet(patch) }
    },

    async apply(id, reviewId, destinationState) {
      const review = await service.inspect(id)
      if (review.reviewId !== reviewId) throw new Error('Agent changes changed since review; refresh before applying')
      if (!SHA256_RE.test(destinationState)) throw new Error('Check integration before applying changes')
      const destination = await toplevel()
      if (destination === review.path) throw new Error('Cannot integrate a workspace into itself')
      return applyWorkspacePatch({ git, destination, storage: await storage(false), patch: review.diff, destinationState, reviewId })
    },

    async recoverIntegration(id) { return recoverWorkspaceApply({ git, destination: await toplevel(), storage: await storage(false), id }) },
    async integrations(after) { return listWorkspaceIntegrations(await storage(false), await toplevel(), after) },
    async inspectIntegration(id) { return inspectWorkspaceIntegration(git, await storage(false), await toplevel(), id) },

    async create(request) {
      request.signal?.throwIfAborted()
      const allocateGit = (args: readonly string[], dir = cwd, env: Record<string, string> = {}, raw = false) => git(args, dir, env, raw, request.signal)
      if (!request.taskId.trim()) throw new Error('Agent worktree requires a task identity')
      const selectedRef = parseWorktreeRef(request.config?._nativeSubagentWorktreeRef), source = parseWorktreeSource(request.config?._nativeSubagentWorktreeSource)
      if (source && selectedRef) throw new Error('worktree_source and worktree_ref are mutually exclusive')
      const base = await allocateGit(['rev-parse', '--verify', '--end-of-options', `${selectedRef ?? 'HEAD'}^{commit}`])
      if (!SHA_RE.test(base)) throw new Error('Git did not report a base commit; refusing to record an agent worktree')
      const setup = options.setupPolicy === 'disabled' ? undefined : await loadWorkspaceSetup(await allocateGit(['rev-parse', '--show-toplevel']), options.setupConfigPath)
      const root = await storage(), id = crypto.randomUUID(), record: Ownership = { id, taskId: request.taskId, ...treeFor(root, id), base }
      let flattened = false
      if (source) {
        const snapshot = await captureWorkingTree({
          git: allocateGit, directory: await allocateGit(['rev-parse', '--show-toplevel']), indexDirectory: root, base,
          importObjects: async (directory, tree, destination) => {
            const deadline = withDeadline(request.signal)
            const pack = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, 'pack-objects', '--stdout', '--revs'], { cwd: directory, env: gitEnv, stdin: new Blob([tree + '\n']), stdout: 'pipe', stderr: 'pipe', signal: deadline })
            try {
              const unpack = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, 'index-pack', '--stdin'], { cwd: destination, env: gitEnv, stdin: pack.stdout, stdout: 'ignore', stderr: 'pipe', signal: deadline })
              try {
                const [packed, unpacked] = await Promise.all([pack.exited, unpack.exited, new Response(pack.stderr).text(), new Response(unpack.stderr).text()])
                if (packed !== 0 || unpacked !== 0) throw new Error('Could not transfer captured nested repository objects; retry workspace creation')
              } finally { unpack.kill(); await unpack.exited }
            } finally { pack.kill(); await pack.exited }
          },
        })
        record.snapshotTree = snapshot.tree; flattened = snapshot.flattened
      }
      await atomicWriteJson(join(root, `${id}.json`), record, { mode: 0o600, spaces: 0 })
      await mutateWorktreeRegistry(root, () => allocateGit(['worktree', 'add', '-b', record.branch, record.path, base]))
      if (record.snapshotTree) {
        await allocateGit(['read-tree', '--reset', '-u', record.snapshotTree], record.path)
        if (!flattened) await allocateGit(['read-tree', base], record.path)
      }
      if (setup) {
        const setupPath = join(root, `${id}.setup.json`)
        try { await runWorkspaceSetup(setup, record.path, request.signal, result => atomicWriteJson(setupPath, result, { mode: 0o600, spaces: 0 })) }
        catch (error) { throw new WorktreeSetupError(`Workspace setup failed; retained checkout ${record.path}; details ${setupPath}`, { path: record.path, branch: record.branch }, error) }
      }
      return { path: record.path, branch: record.branch }
    },

    async isClean(tree) { return clean(tree, (await ownership(tree)).record) },
    async remove(tree) {
      const { record, manifest } = await ownership(tree)
      if (!await clean(tree, record)) throw new Error('Agent worktree has files or commits to review; refusing cleanup')
      await mutateWorktreeRegistry(dirname(manifest), () => git(['worktree', 'remove', tree.path]))
      await unlink(manifest)
    },
  }
  return { service, replay }
}
