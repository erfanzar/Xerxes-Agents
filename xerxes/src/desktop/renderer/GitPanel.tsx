// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Source control in the task rail. The preview opens only on a file request.
 * All repository access goes through the daemon's git.* methods.
 *
 * Remote actions (push, pull, fetch) run only when clicked. Discard asks
 * first. "Review with agent" does not review anything here: it asks the chat
 * agent to, in its own words, with its own tools.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactElement } from 'react'

import { menuDestination } from '../../client/menuNavigation.js'
import type { DiffLine } from '../../workspace/gitDiff.js'
import type { ScmBranch, ScmCommit, ScmCommitDetail, ScmFile, ScmStatus } from '../../workspace/gitScm.js'
import { desktopCall, text, type RpcRecord } from './desktopRpc.js'
import { highlightLines } from './codeHighlight.js'
import { grammarFor } from './syntax.js'
import { CopyButton } from './CopyButton.js'
import { Icon } from './Icon.js'
import { PanelDivider } from './layout.js'
import { pageIsInactive } from './pageVisibility.js'
import { reflowContextText } from './ContextInspector.js'
import { store, type Snapshot } from './store.js'

export type ScmGroupKey = 'conflicts' | 'staged' | 'unstaged' | 'untracked'

export interface ScmSelection {
  readonly path: string
  readonly group: ScmGroupKey | 'commit'
  /** Set when the file was picked from a commit in Recent commits. */
  readonly commit?: { readonly hash: string; readonly short: string; readonly origPath?: string }
}

const STATUS_LABEL: Record<string, string> = {
  M: 'Modified', A: 'Added', D: 'Deleted', R: 'Renamed', C: 'Copied', T: 'Type changed', U: 'Conflict', '?': 'Untracked',
}

/** Letter shown in the row badge; untracked reads as "U" like the editor, conflicts as "!". */
export function statusLetter(file: ScmFile, group: ScmGroupKey): string {
  if (group === 'conflicts') return '!'
  if (file.status === '?') return 'U'
  return file.status
}

export function statusLabel(file: ScmFile, group: ScmGroupKey): string {
  return group === 'conflicts' ? 'Merge conflict' : STATUS_LABEL[file.status] ?? 'Changed'
}

/**
 * The chat prompt behind "Review with agent". It names the exact diff to read
 * so the agent reviews what you are about to commit, not the whole repo, and
 * it asks for findings rather than edits.
 */
export const ANTIGRAVITY_PULL_REQUEST_PROMPT = 'Create a pull request for the current changes.'
export const ANTIGRAVITY_REVIEW_PROMPT = 'Review the current git changes.'
export const ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT = 'Commit and push the current changes.'

/** True when the active session is connected to or saved for Google Antigravity (`agy acp`). */
export function isAntigravityAcpSession(
  snap: Pick<Snapshot, 'acpBinding'> & Partial<Pick<Snapshot, 'savedAcpBinding'>>,
): boolean {
  return Boolean(
    (snap.acpBinding?.connected && snap.acpBinding.provider === 'antigravity')
    || (snap.savedAcpBinding && snap.savedAcpBinding.provider === 'antigravity'),
  )
}

/** Pre-fill the chat composer with an editable plain prompt and focus it without auto-submitting. */
export function prefillComposerPrompt(prompt: string): void {
  if (typeof window === 'undefined') return
  window.dispatchEvent(new CustomEvent('xerxes:prefill-prompt', { detail: prompt }))
}

/**
 * The instruction behind "Create PR": the agent does the work — it can read
 * the repository's conventions, write the description and recover from a
 * missing `gh` login — instead of the app guessing a title and branch name.
 */
export function pullRequestPrompt(branch: string | null): string {
  return [
    `Open a pull request for the work in this repository${branch ? ` (current branch \`${branch}\`)` : ''}.`,
    '',
    '1. Check `gh auth status` and the remote. If `gh` is missing or not signed in, stop and tell me exactly what to run.',
    '2. Look at the uncommitted changes (respect .gitignore). If there are any, commit them in logical commits following this repository\'s commit-message conventions (read recent `git log` and any AGENTS.md or CONTRIBUTING notes).',
    '3. If the current branch is the default branch, create a new branch named after the change first, so the pull request has a head branch. Never force-push and never rewrite published history.',
    '4. Understand the whole change before writing about it: read `git log` and `git diff` from the merge base with the default branch. If it spans many files or areas and agents are available (not turned off for this conversation), summarize it with a Workflow: one agent per area, each returning what changed, why, user-visible effects and risks.',
    '5. Run the project\'s own checks that cover the change (its test, lint and type-check commands from the README, AGENTS.md or package scripts) and keep the exact commands and results. If something fails, say so in the pull request; do not hide it.',
    '6. Push the branch, then run `gh pr create` (not a draft). Title: the repository\'s commit convention if it has one, otherwise a short imperative summary. Follow the repository\'s pull request template if it has one; otherwise write the body with these sections:',
    '   - **Summary** — two or three sentences on what this does and why.',
    '   - **Changes** — grouped by area, with the key files and what changed in each.',
    '   - **Behaviour changes** — anything a user or caller will notice, including breaking changes, migrations and new settings or defaults.',
    '   - **How it was tested** — the commands you ran and their results, plus any manual checks.',
    '   - **Risks and rollback** — what could go wrong, what to watch after merging, and how to back it out.',
    '   - **Follow-ups** — known gaps left for later, if any.',
    '   Link related issues when the commits or branch name reference them. Keep it factual: only claim what you verified.',
    '7. Reply with the pull request URL and a one-line summary.',
  ].join('\n')
}

export function reviewPrompt(status: Pick<ScmStatus, 'branch' | 'hasHead'>): string {
  const read = status.hasHead
    ? '`git diff HEAD` (staged and unstaged together) plus the untracked files from `git ls-files --others --exclude-standard`'
    : '`git ls-files --others --exclude-standard` and the new files themselves (there is no commit yet)'
  return [
    `Do a deep code review of all uncommitted changes${status.branch ? ` on branch \`${status.branch}\`` : ''} — staged, unstaged and new files alike. Respect .gitignore: files it matches are not part of the change, so leave them out.`,
    '',
    `Start by sizing the change with ${read} (\`git diff HEAD --stat\` for the numbers).`,
    '',
    '- Small change (a handful of files): review it yourself. Open the surrounding code wherever a change\'s correctness depends on it, and check the callers of anything whose behavior changed.',
    '- Larger change (roughly more than 8 files or 400 changed lines), when agents are available and not turned off for this conversation: run the review as a Workflow so it is faster and more thorough. Phase "Review": split the change into slices by module or directory (about 10 files each) and give each slice to a reviewer agent with a findings schema (file, line, severity, problem, when it goes wrong, fix); tell each reviewer to read surrounding code and callers, not just the diff. Phase "Verify": give every finding of medium severity or above to an independent skeptic agent told to refute it by reading the code; keep only findings the skeptic confirms. Use a fast model for slicing and a strong model for reviewing and verifying.',
    '',
    'Report findings most severe first: correctness bugs, regressions, security problems, races, unhandled errors, and missing or weakened tests. For each, give file:line, what goes wrong and when, and a concrete fix. Skip style nits. If you find nothing serious, say so plainly. If a workflow ran, say how many findings were raised and how many survived verification.',
    '',
    'Do not modify any files.',
  ].join('\n')
}

export type PrimaryAction =
  | { readonly kind: 'commit'; readonly label: string; readonly title: string; readonly stagedOnly?: boolean }
  | { readonly kind: 'push' | 'pull' | 'sync' | 'publish'; readonly label: string; readonly title: string }

/**
 * The main button follows the next useful step, like the editor: when files
 * are explicitly staged, commit ONLY staged files so unstaged/untracked work
 * is never silently swept in; otherwise commit all changes. Once clean, push,
 * pull, sync or publish the branch.
 */
export function primaryAction(
  repo: Pick<ScmStatus, 'upstream' | 'ahead' | 'behind' | 'branch' | 'hasHead' | 'detached'> & {
    readonly counts?: Pick<ScmStatus['counts'], 'staged'>
  },
  total: number,
): PrimaryAction {
  const staged = repo.counts?.staged ?? 0
  if (staged > 0) {
    return {
      kind: 'commit',
      stagedOnly: true,
      label: `Commit staged (${staged})`,
      title: `Commit ${staged} staged file${staged === 1 ? '' : 's'} without sweeping in unstaged changes`,
    }
  }
  if (total > 0 || !repo.hasHead || repo.detached || !repo.branch) {
    return { kind: 'commit', stagedOnly: false, label: 'Commit all', title: `Commit all ${total} changed file${total === 1 ? '' : 's'} (.gitignore respected)` }
  }
  const plural = (n: number) => `${n} commit${n === 1 ? '' : 's'}`
  if (!repo.upstream) return { kind: 'publish', label: 'Publish branch', title: `Push ${repo.branch} to the remote and track it` }
  if (repo.ahead > 0 && repo.behind > 0) return { kind: 'sync', label: `Sync ↓${repo.behind} ↑${repo.ahead}`, title: `Pull ${plural(repo.behind)} (fast-forward), then push ${plural(repo.ahead)} to ${repo.upstream}` }
  if (repo.ahead > 0) return { kind: 'push', label: `Push ${repo.ahead}`, title: `Push ${plural(repo.ahead)} to ${repo.upstream}` }
  if (repo.behind > 0) return { kind: 'pull', label: `Pull ${repo.behind}`, title: `Pull ${plural(repo.behind)} from ${repo.upstream} (fast-forward only)` }
  return { kind: 'commit', stagedOnly: false, label: 'Commit all', title: 'Nothing to commit' }
}

function basename(path: string): string {
  return path.split('/').pop() || path
}

function dirname(path: string): string {
  const at = path.lastIndexOf('/')
  return at > 0 ? path.slice(0, at) : ''
}

const DRAFT_KEY = 'xerxes.git.draft.'

function useScm(snap: Snapshot) {
  const [repo, setRepo] = useState<ScmStatus | null | undefined>(undefined)
  const [reason, setReason] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState('')
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, params), [snap.sessionKey])
  const refresh = useCallback(async () => {
    try {
      const result = await call('git.status')
      if (!alive.current) return
      const repository = result.repository as ScmStatus | null
      setRepo(repository ?? null)
      store.syncBranch(repository?.branch ?? '')
      setReason(text(result.reason))
    } catch (failure) {
      if (alive.current) setError(failure instanceof Error ? failure.message : String(failure))
    }
  }, [call])
  /** Run one action; its fresh status replaces the list, its failure is shown verbatim. */
  const act = useCallback(async (label: string, method: string, params: RpcRecord = {}): Promise<RpcRecord | null> => {
    setBusy(label); setError('')
    try {
      const result = await call(method, params)
      if (alive.current && result.status) {
        const nextStatus = result.status as ScmStatus
        setRepo(nextStatus)
        store.syncBranch(nextStatus.branch ?? '')
      }
      return result
    } catch (failure) {
      if (alive.current) setError(failure instanceof Error ? failure.message : String(failure))
      return null
    } finally { if (alive.current) setBusy('') }
  }, [call])
  return { repo, reason, error, setError, busy, call, refresh, act }
}

/** Keep the same path through staging, and leave the preview closed if
 * the file disappears. Polling should never pick a new file for the user. */
export function reconcilePreview(
  repo: Pick<ScmStatus, ScmGroupKey>, current: ScmSelection | null, requestedPath = '',
): ScmSelection | null {
  if (!requestedPath && (!current || current.group === 'commit')) return current
  const path = requestedPath || current?.path
  if (!path) return null
  if (!requestedPath && current && current.group !== 'commit' && repo[current.group].some(file => file.path === path)) return current
  for (const group of ['conflicts', 'unstaged', 'untracked', 'staged'] as const) {
    if (repo[group].some(file => file.path === path)) return { path, group }
  }
  return null
}

const SPLIT_KEY = 'xerxes.git.fileListWidth'
/** Leave at least 320px for the preview and one pixel for the divider. */
export function reviewSplit(width: number, preferred: number | null) {
  const min = 264
  const max = Math.max(min, width - 321)
  const initial = Math.min(332, Math.round(width * 0.28))
  const value = preferred !== null && Number.isFinite(preferred) && preferred > 0 ? preferred : initial
  return { min, max, value: Math.max(min, Math.min(max, value)) }
}

/** Keep pointer moves local to the split so resizing never rebuilds the file
 * list or a long syntax-highlighted diff. Only the size survives remounts. */
export function ChangesSplit({ children, preview, onClose }: {
  children: ReactElement
  preview: ReactElement | null
  onClose: () => void
}): ReactElement {
  const root = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [preferred, setPreferred] = useState<number | null>(() => {
    if (typeof window === 'undefined') return null
    try { return Number(window.localStorage.getItem(SPLIT_KEY)) || null } catch { return null }
  })
  const reading = Boolean(preview)
  useLayoutEffect(() => {
    const element = root.current
    if (!reading || !element) return
    const measure = (): void => setWidth(element.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [reading])
  const split = reviewSplit(width, preferred)
  const resize = (size: number): void => {
    setPreferred(size)
    try { window.localStorage.setItem(SPLIT_KEY, String(size)) } catch { /* Still resizable in this window. */ }
  }
  return (
    <div ref={root} className={reading ? 'scm scm--reading' : 'scm'} style={{ '--scm-list-width': `${split.value}px` } as CSSProperties}
      onKeyDown={event => {
        if (!reading || event.key !== 'Escape' || event.defaultPrevented || event.nativeEvent.isComposing) return
        if ((event.target as HTMLElement).closest('textarea,input,.scm-branches,[role="alertdialog"]')) return
        event.preventDefault()
        event.stopPropagation()
        onClose()
      }}
    >
      {children}
      {reading && <PanelDivider label="Resize file preview" {...split} onChange={resize} />}
      {preview}
    </div>
  )
}

export function GitPanel({ snap, initialPath = '', onPreviewChange, onSnapshots, onReviewSent }: {
  snap: Snapshot
  initialPath?: string
  onPreviewChange?: (open: boolean) => void
  onSnapshots?: () => void
  onReviewSent?: () => void
}): ReactElement {
  const scm = useScm(snap)
  const { repo, refresh } = scm
  const [selected, setSelected] = useState<ScmSelection | null>(null)
  const [message, setMessage] = useState('')
  const [notice, setNotice] = useState('')
  const [branchesOpen, setBranchesOpen] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)
  const [filter, setFilter] = useState('')
  const [pendingDiscard, setPendingDiscard] = useState<{ readonly files: readonly ScmFile[]; readonly prompt: string } | null>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const branchBtnRef = useRef<HTMLButtonElement>(null)

  // Refresh on open, on window focus, when a turn settles or the agent edits a
  // file, and on a slow poll while visible — outside edits (your editor, a
  // terminal) have no event to listen for.
  useEffect(() => { void refresh() }, [refresh, snap.cwd, snap.branch])
  useEffect(() => { if (!snap.turnActive) void refresh() }, [snap.turnActive, snap.changes.length, refresh])
  useEffect(() => {
    const onFocus = () => { void refresh() }
    window.addEventListener('focus', onFocus)
    const timer = setInterval(() => { if (!pageIsInactive()) void refresh() }, 12_000)
    return () => { window.removeEventListener('focus', onFocus); clearInterval(timer) }
  }, [refresh])

  // The draft survives closing the rail and switching tabs, per repository.
  const draftKey = repo ? DRAFT_KEY + repo.root : ''
  useEffect(() => { if (draftKey) setMessage(sessionStorage.getItem(draftKey) ?? '') }, [draftKey])
  useEffect(() => { if (draftKey) { if (message) sessionStorage.setItem(draftKey, message); else sessionStorage.removeItem(draftKey) } }, [draftKey, message])

  const groups = useMemo(() => repo ? ([
    ['conflicts', 'Merge conflicts', repo.conflicts],
    ['staged', 'Staged changes', repo.staged],
    ['unstaged', 'Unstaged', [...repo.unstaged, ...repo.untracked]],
  ] as const) : [], [repo])

  const previewOpen = Boolean(repo && selected)
  useLayoutEffect(() => {
    if (!previewOpen) return
    onPreviewChange?.(true)
    return () => onPreviewChange?.(false)
  }, [previewOpen, onPreviewChange])

  const closePreview = (): void => {
    const row = listRef.current?.querySelector<HTMLButtonElement>('.scm-file__open[aria-current="true"]')
    setSelected(null)
    requestAnimationFrame(() => {
      if (row?.isConnected) row.focus({ preventScroll: true })
      else listRef.current?.querySelector<HTMLButtonElement>('.scm-switch [aria-pressed=true]')?.focus()
    })
  }

  const linked = useRef('')
  useEffect(() => {
    if (!repo) { setSelected(null); return }
    if (!initialPath) linked.current = ''
    if (initialPath && linked.current !== initialPath) {
      linked.current = initialPath
      const hit = reconcilePreview(repo, null, initialPath)
      if (hit) { setFilter(''); setHistoryOpen(false); setSelected(hit); return }
    }
    setSelected(current => reconcilePreview(repo, current))
  }, [repo, initialPath])

  if (repo === undefined) {
    // A runtime started before this app version has no git.* methods at all.
    if (/Unknown method: git\./.test(scm.error)) {
      return <div className="scm scm--empty">
        <div className="scm-empty"><Icon name="branch" size={22} /><strong>Update the workspace runtime</strong><p>The running runtime is older than this app and has no Git support yet. Updating restarts it once your running work finishes.</p></div>
        <button type="button" className="btn" onClick={() => { void store.restartDaemon().then(() => refresh()) }}>Update runtime</button>
      </div>
    }
    return <div className="scm scm--empty"><p className="studio-muted" role="status">Reading the repository…</p>{scm.error && <p className="studio-error" role="alert">{scm.error}</p>}</div>
  }
  if (repo === null) {
    return <div className="scm scm--empty">
      <div className="scm-empty"><Icon name="branch" size={22} /><strong>No git repository</strong><p>{scm.reason || 'This folder is not a git repository.'}</p></div>
      {onSnapshots && <button type="button" className="btn" onClick={onSnapshots}>Snapshots &amp; restore</button>}
    </div>
  }

  const total = repo.counts.staged + repo.counts.unstaged + repo.counts.untracked + repo.counts.conflicts
  const unstagedTotal = repo.counts.unstaged + repo.counts.untracked
  const hasStaged = repo.counts.staged > 0
  const hasBothStagedAndUnstaged = hasStaged && unstagedTotal > 0
  const canCommit = Boolean(message.trim()) && !scm.busy && repo.counts.conflicts === 0 && total > 0
  const primary = primaryAction(repo, total)
  const query = filter.trim().toLowerCase()
  const showEditor = total > 0 || primary.kind !== 'commit'
  const showHistory = (open: boolean): void => {
    if (historyOpen === open) return
    setHistoryOpen(open)
    setSelected(null)
    setPendingDiscard(null)
  }
  const runPrimary = async (): Promise<void> => {
    if (primary.kind === 'commit') return commit(!primary.stagedOnly)
    if (primary.kind === 'sync') {
      const pulled = await scm.act('Pulling…', 'git.pull')
      if (!pulled) return
    }
    if (primary.kind === 'pull') { if (await scm.act('Pulling…', 'git.pull')) setNotice('Pulled.'); return }
    const pushed = await scm.act(primary.kind === 'publish' ? 'Publishing…' : 'Pushing…', 'git.push')
    if (pushed) setNotice(primary.kind === 'publish' ? 'Branch published.' : primary.kind === 'sync' ? 'Synced.' : `Pushed to ${repo.upstream}.`)
  }

  const commit = async (commitAll = !hasStaged): Promise<void> => {
    if (!canCommit) return
    const result = await scm.act('Committing…', 'git.commit', { message, all: commitAll })
    if (!result) return
    const done = result.commit as ScmCommit | undefined
    setMessage('')
    setNotice(done ? `Committed ${done.short} · ${done.subject}` : 'Committed')
  }

  const generate = async (): Promise<void> => {
    const result = await scm.act('Drafting a message…', 'git.commitMessage')
    if (result && typeof result.message === 'string') setMessage(result.message)
  }

  const review = (): void => {
    if (isAntigravityAcpSession(snap)) {
      prefillComposerPrompt(ANTIGRAVITY_REVIEW_PROMPT)
      setNotice('Review prompt pre-filled in the composer. Review and send when ready.')
      onReviewSent?.()
      return
    }
    void store.submit(reviewPrompt(repo))
    setNotice(snap.turnActive ? 'Review request queued for when the current step settles.' : 'Review request sent to the chat.')
    // The Git view covers the conversation; bring it back so the review is visible.
    onReviewSent?.()
  }

  const discard = (files: readonly ScmFile[]): void => {
    if (!files.length) return
    const untracked = files.filter(f => f.status === '?').length
    const what = files.length === 1 ? `“${files[0]!.path}”` : `${files.length} files`
    const prompt = untracked === files.length
      ? `Delete ${what}? ${files.length === 1 ? 'It is' : 'They are'} untracked, so this cannot be undone.`
      : `Discard your unstaged changes to ${what}? This cannot be undone.${untracked ? ` ${untracked} untracked file${untracked === 1 ? '' : 's'} will be deleted.` : ''}`
    setPendingDiscard({ files, prompt })
  }

  const confirmDiscard = (): void => {
    if (!pendingDiscard) return
    const paths = pendingDiscard.files.map(f => f.path)
    setPendingDiscard(null)
    void scm.act('Discarding…', 'git.discard', { paths })
  }

  const onMessageKey = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) { event.preventDefault(); void commit(!hasStaged) }
  }

  const sync = repo.upstream
    ? <>
        <button type="button" className="scm-tool" aria-label={repo.behind ? `Pull ${repo.behind} commit${repo.behind === 1 ? '' : 's'}` : 'Pull'} title={repo.behind ? `Pull ${repo.behind} commit${repo.behind === 1 ? '' : 's'} (fast-forward only)` : 'Pull'} disabled={Boolean(scm.busy)} onClick={() => void scm.act('Pulling…', 'git.pull').then(r => r && setNotice('Pulled.'))}>
          <Icon name="arrowDown" size={13} />{repo.behind > 0 && <span>{repo.behind}</span>}
        </button>
        <button type="button" className="scm-tool" aria-label={repo.ahead ? `Push ${repo.ahead} commit${repo.ahead === 1 ? '' : 's'} to ${repo.upstream}` : `Push to ${repo.upstream}`} title={repo.ahead ? `Push ${repo.ahead} commit${repo.ahead === 1 ? '' : 's'} to ${repo.upstream}` : `Push to ${repo.upstream}`} disabled={Boolean(scm.busy)} onClick={() => void scm.act('Pushing…', 'git.push').then(r => r && setNotice(`Pushed to ${repo.upstream}.`))}>
          <Icon name="arrowUp" size={13} />{repo.ahead > 0 && <span>{repo.ahead}</span>}
        </button>
      </>
    : repo.branch && repo.hasHead
      ? <button type="button" className="scm-tool scm-tool--label" title="Push this branch and track it on the remote" disabled={Boolean(scm.busy)} onClick={() => void scm.act('Publishing…', 'git.push').then(r => r && setNotice('Branch published.'))}><Icon name="cloud" size={13} /><span>Publish</span></button>
      : null

  return (
    <ChangesSplit
      onClose={closePreview}
      preview={selected && <FileDiff scm={scm} selection={selected} repo={repo} onClose={closePreview} />}
    >
      <div className="scm__side" ref={listRef}>
        <header className="scm__head">
          <button ref={branchBtnRef} type="button" className="scm-branch" aria-expanded={branchesOpen} title={repo.detached ? 'Detached HEAD · pick a branch' : 'Switch or create a branch'} onClick={() => setBranchesOpen(value => !value)}>
            <Icon name="branch" size={14} /><span>{repo.detached ? 'Detached HEAD' : repo.branch ?? 'No branch'}</span><Icon name="caretDown" size={11} />
          </button>
          <span className="scm__tools">
            {sync}
            <button type="button" className="scm-tool" aria-label="Fetch from remotes" title="Fetch from remotes" disabled={Boolean(scm.busy)} onClick={() => void scm.act('Fetching…', 'git.fetch')}><Icon name="retry" size={13} /></button>
          </span>
        </header>
        {branchesOpen && <BranchList scm={scm} triggerRef={branchBtnRef} onDone={() => setBranchesOpen(false)} />}

        <div className="scm-switch" role="group" aria-label="Repository view">
          <button type="button" aria-pressed={!historyOpen} onClick={() => showHistory(false)}><Icon name="changes" size={15} /> Files</button>
          <button type="button" aria-pressed={historyOpen} onClick={() => showHistory(true)}><Icon name="clock" size={15} /> History</button>
        </div>

        {pendingDiscard && (
          <div className="scm__confirm" role="alertdialog" aria-label="Confirm discard changes">
            <span>{pendingDiscard.prompt}</span>
            <div className="scm__confirm-actions">
              <button type="button" className="btn btn--ghost" disabled={Boolean(scm.busy)} onClick={() => setPendingDiscard(null)}>Cancel</button>
              <button type="button" className="btn btn--danger" disabled={Boolean(scm.busy)} onClick={confirmDiscard}>Discard</button>
            </div>
          </div>
        )}

        {(scm.busy || scm.error || notice) && (
          <div className="scm__status" role={scm.error ? 'alert' : 'status'}>
            {scm.busy ? <><span className="studio-spinner" /> {scm.busy}</> : scm.error ? <span className="scm__error">{scm.error}</span> : <span>{notice}</span>}
            {!scm.busy && (scm.error || notice) && <button type="button" className="scm-tool" aria-label="Dismiss" onClick={() => { scm.setError(''); setNotice('') }}><Icon name="close" size={11} /></button>}
          </div>
        )}

        {historyOpen ? (
          <section className="scm__history" aria-label="Recent commits">
            <History scm={scm} head={repo.hasHead ? `${repo.branch}:${repo.ahead}:${repo.behind}:${repo.counts.staged}` : ''} selected={selected} onSelect={setSelected} onToggleCommit={() => setSelected(null)} />
          </section>
        ) : <>
          {(total > 8 || filter) && <input className="scm-filter" type="search" aria-label="Filter files" placeholder="Filter files…" value={filter} onChange={event => setFilter(event.target.value)} />}
          <div className="scm__groups">
            {total === 0 && <div className="scm-clean"><Icon name="checkCircle" size={16} /> Nothing to commit. The working tree is clean.</div>}
            {groups.map(([key, title, files]) => files.length === 0 ? null : (
              <ScmGroup
                key={key}
                title={title}
                query={query}
                count={key === 'unstaged' ? repo.counts.unstaged + repo.counts.untracked : repo.counts[key]}
                files={files}
                group={key}
                selected={selected}
                busy={Boolean(scm.busy)}
                onSelect={setSelected}
                onStage={paths => void scm.act('Staging…', 'git.stage', { paths })}
                onUnstage={paths => void scm.act('Unstaging…', 'git.unstage', { paths })}
                onStageAll={() => void scm.act('Staging…', 'git.stage', { all: true })}
                onUnstageAll={() => void scm.act('Unstaging…', 'git.unstage', { all: true })}
                onDiscard={discard}
              />
            ))}
            {repo.truncated && <p className="studio-muted scm__more">Showing the first 2,000 files per group.</p>}
            {query && !groups.some(([, , files]) => files.some(f => f.path.toLowerCase().includes(query))) && <p className="scm__history-note studio-muted">No matching files.</p>}
          </div>
          {showEditor && <form className="scm__commit" onSubmit={event => { event.preventDefault(); void runPrimary() }}>
            {query && <div role="note" className="scm__commit-hint">The filter only affects the file list.</div>}
            {total > 0 && <>
              <div className="scm__label">
                <span>Commit message</span>
                <button type="button" className="scm-tool" disabled={Boolean(scm.busy)} title="Draft a message from your changes with your current model" onClick={() => void generate()}>
                  <Icon name="spark" size={14} /> {scm.busy === 'Drafting a message…' ? 'Drafting…' : 'Generate'}
                </button>
              </div>
              <textarea
                value={message}
                rows={Math.min(8, Math.max(2, message.split('\n').length))}
                placeholder="Describe the changes…"
                aria-label="Commit message"
                spellCheck
                onChange={event => setMessage(event.target.value)}
                onKeyDown={onMessageKey}
              />
            </>}
            <div className="scm__commit-row">
              {total > 0 && <button type="button" className="btn" title="Review all changes with the agent" aria-label="Review all changes with the agent" onClick={review}>
                <Icon name="agent" size={15} /> Review
              </button>}
              <button
                type="submit"
                aria-keyshortcuts={primary.kind === 'commit' ? 'Meta+Enter Control+Enter' : undefined}
                className="btn btn--solid"
                disabled={primary.kind === 'commit' ? !canCommit : Boolean(scm.busy)}
                title={primary.kind === 'commit' && repo.counts.conflicts ? 'Resolve merge conflicts first' : primary.kind === 'commit' ? primary.title + ' · ⌘/Ctrl + Enter' : primary.title}
              >
                <Icon name={primary.kind === 'commit' ? 'check' : primary.kind === 'pull' ? 'arrowDown' : primary.kind === 'publish' ? 'cloud' : primary.kind === 'sync' ? 'retry' : 'arrowUp'} size={13} /> {primary.label}
              </button>
            </div>
            {hasBothStagedAndUnstaged && (
              <div className="scm__commit-hint" role="note">
                <span>{repo.counts.staged} staged · {unstagedTotal} unstaged kept</span>
                <button
                  type="button"
                  className="scm-link"
                  disabled={!canCommit}
                  title={`Stage and commit all ${total} changed files`}
                  onClick={() => void commit(true)}
                >
                  Commit all ({total})
                </button>
              </div>
            )}
          </form>}
        </>}
        {onSnapshots && <button type="button" className="scm-link" onClick={onSnapshots}><Icon name="archive" size={14} /> Snapshots &amp; restore</button>}
      </div>
    </ChangesSplit>
  )
}

function ScmGroup({ title, count, query, files, group, selected, busy, onSelect, onStage, onUnstage, onStageAll, onUnstageAll, onDiscard }: {
  title: string; count: number; query: string; files: readonly ScmFile[]; group: ScmGroupKey; selected: ScmSelection | null; busy: boolean
  onSelect: (selection: ScmSelection) => void; onStage: (paths: string[]) => void; onUnstage: (paths: string[]) => void
  onStageAll: () => void; onUnstageAll: () => void; onDiscard: (files: readonly ScmFile[]) => void
}): ReactElement {
  const [open, setOpen] = useState(true)
  const staged = group === 'staged'
  const shown = query ? files.filter(f => f.path.toLowerCase().includes(query)) : files
  if (!shown.length) return <></>
  return (
    <section className="scm-group">
      <header className="scm-group__head">
        <button type="button" className="scm-group__toggle" aria-expanded={open} onClick={() => setOpen(value => !value)}>
          <Icon name="chevron" size={12} /><span>{title}</span><span className="scm-count">{query ? `${shown.length} of ${count}` : count}</span>
        </button>
        {!query && <span className="scm-group__actions">
          {group !== 'staged' && group !== 'conflicts' && <button type="button" className="scm-tool" aria-label="Discard all changes" title="Discard all changes" disabled={busy} onClick={() => onDiscard(files)}><Icon name="trash" size={12} /></button>}
          {staged
            ? <button type="button" className="scm-tool" aria-label="Unstage all" title="Unstage all" disabled={busy} onClick={onUnstageAll}>Unstage all</button>
            : <button type="button" className="scm-tool" aria-label="Stage all" title="Stage all" disabled={busy} onClick={onStageAll}><Icon name="plus" size={13} /> Stage all</button>}
        </span>}
      </header>
      {open && <ul className="scm-files">
        {shown.map(file => {
          const rowGroup: ScmGroupKey = file.status === '?' ? 'untracked' : group
          const isSelected = selected?.path === file.path && (selected.group === rowGroup)
          const dir = dirname(file.path)
          return (
            <li key={`${rowGroup}:${file.path}`} className={`scm-file${isSelected ? ' is-selected' : ''}`}>
              <Icon name="file" size={16} />
              <button type="button" className="scm-file__open" aria-current={isSelected ? 'true' : undefined} title={file.origPath ? `${file.origPath} → ${file.path}` : file.path} onClick={() => onSelect({ path: file.path, group: rowGroup })}>
                <span className="scm-file__name">{basename(file.path)}</span>
                {dir && <span className="scm-file__dir">{dir}</span>}
              </button>
              <span className="scm-file__actions">
                {!staged && group !== 'conflicts' && <button type="button" className="scm-tool" aria-description={file.path} aria-label={file.status === '?' ? 'Delete untracked file' : 'Discard changes'} title={file.status === '?' ? 'Delete untracked file' : 'Discard changes'} disabled={busy} onClick={() => onDiscard([file])}><Icon name="trash" size={12} /></button>}
                {staged
                  ? <button type="button" className="scm-tool" aria-description={file.path} aria-label="Unstage" title="Unstage" disabled={busy} onClick={() => onUnstage([file.path])}><Icon name="close" size={11} /></button>
                  : <button type="button" className="scm-tool" aria-description={file.path} aria-label={group === 'conflicts' ? 'Mark resolved (stage)' : 'Stage'} title={group === 'conflicts' ? 'Mark resolved (stage)' : 'Stage'} disabled={busy} onClick={() => onStage([file.path])}><Icon name={group === 'conflicts' ? 'check' : 'plus'} size={12} /></button>}
              </span>
              <span className={`scm-badge scm-badge--${statusLetter(file, rowGroup) === '!' ? 'conflict' : file.status === '?' ? 'untracked' : file.status}`} title={statusLabel(file, rowGroup)}>{file.status === '?' ? 'New' : statusLabel(file, rowGroup)}</span>
            </li>
          )
        })}
      </ul>}
    </section>
  )
}

/** Stable identity for the currently viewed diff; changing it resets scroll and clears stale lines. */
export function scmSelectionKey(selection: ScmSelection | null): string {
  if (!selection) return ''
  return `${selection.group}:${selection.commit?.hash ?? ''}:${selection.path}`
}

/** Only a complete, single-file addition can be read like source. Anything
 * partial, mixed, renamed or binary keeps its original patch and metadata. */
export function describePatch(lines: readonly DiffLine[], truncated: boolean) {
  const patch = lines.filter(line => line.kind !== 'file')
  const additions = patch.filter(line => line.kind === 'add')
  const deleted = patch.filter(line => line.kind === 'del').length
  const created = patch.some(line => line.kind === 'meta' && line.text === 'new file mode 100644')
  const complete = created && !truncated && additions.length > 0 && !deleted
    && lines.filter(line => line.kind === 'file').length <= 1
    && patch.every(line => line.kind === 'add' || line.kind === 'hunk' || (line.kind === 'meta' && /^(new file mode |index |\\ )/.test(line.text)))
    && additions.every((line, i) => line.newLine === i + 1 && line.text.startsWith('+'))
  return {
    patch, added: additions.length, deleted, truncated,
    source: complete ? additions.map(line => line.text.slice(1)) : null,
  }
}

export function FileSource({ path, rows }: { path: string; rows: readonly string[] }): ReactElement {
  const highlighted = useMemo(() => highlightLines(rows.join('\n'), grammarFor(path)), [rows, path])
  return <>{rows.map((row, i) => (
    <span key={i} className="scm-source-line">
      <span className="diff-gutter" aria-hidden="true">{i + 1}</span>
      <span className="diff-code">{highlighted?.[i]?.map((token, j) =>
        token.className ? <span key={j} className={token.className}>{token.text}</span> : token.text
      ) ?? row}</span>
    </span>
  ))}</>
}

export function FileDiff({ scm, selection, repo, onClose }: {
  scm: Pick<ReturnType<typeof useScm>, 'call'>
  selection: ScmSelection
  repo: Pick<ScmStatus, 'staged' | 'unstaged' | 'counts'>
  onClose: () => void
}): ReactElement {
  const [result, setResult] = useState<{ key: string; diff: ReturnType<typeof describePatch>; error?: string } | null>(null)
  const [wrap, setWrap] = useState(true)
  const [raw, setRaw] = useState(false)
  const sourceRef = useRef<HTMLPreElement>(null)
  const selectionKey = scmSelectionKey(selection)
  const currentResult = result?.key === selectionKey ? result : null
  const diff = currentResult?.diff
  const source = !raw && diff?.source
  // Reset scroll whenever the user picks a different file/commit so a prior
  // horizontal or vertical offset never clips the start of the next diff.
  useEffect(() => {
    const el = sourceRef.current
    if (!el) return
    el.scrollTop = 0
    el.scrollLeft = 0
  }, [selectionKey])
  // Re-read when the file's status changes (stage/unstage moves its diff).
  const version = JSON.stringify([repo.staged.find(f => f.path === selection.path), repo.unstaged.find(f => f.path === selection.path), repo.counts])
  useEffect(() => {
    let current = true
    const params = selection.commit
      ? { path: selection.path, commit: selection.commit.hash, ...(selection.commit.origPath ? { orig_path: selection.commit.origPath } : {}) }
      : { path: selection.path, staged: selection.group === 'staged', untracked: selection.group === 'untracked' }
    void scm.call('git.diff', params)
      .then(response => {
        if (!current) return
        const lines = Array.isArray(response.lines) ? response.lines as DiffLine[] : []
        setResult({ key: selectionKey, diff: describePatch(lines, response.truncated === true) })
      })
      .catch(failure => {
        if (current) setResult({ key: selectionKey, diff: describePatch([], false), error: failure instanceof Error ? failure.message : String(failure) })
      })
    return () => { current = false }
  }, [selectionKey, version, scm.call])
  const label = selection.commit ? `Commit ${selection.commit.short}` : selection.group === 'staged' ? 'Staged' : selection.group === 'untracked' ? 'New file' : selection.group === 'conflicts' ? 'Conflict' : 'Working tree'
  return (
    <section className="scm__diff change-review__preview" aria-label="Selected file diff">
      <header className="scm-inspect">
        <div className="scm-path" title={selection.path}>
          <div><strong>{basename(selection.path)}</strong><CopyButton key={selection.path} text={selection.path} label="Copy file path" icon /></div>
          <div className="scm-path__meta">
            {dirname(selection.path) && <span>{dirname(selection.path)}</span>}
            <span>{label}</span>
            {diff && diff.added > 0 && <span className="scm-plus">+{diff.added}</span>}
            {diff && diff.deleted > 0 && <span className="scm-minus">−{diff.deleted}</span>}
          </div>
        </div>
        {diff?.source && <div className="scm-mode" role="group" aria-label="File view">
          <button type="button" aria-pressed={!raw} onClick={() => setRaw(false)}>Source</button>
          <button type="button" aria-pressed={raw} onClick={() => setRaw(true)}>Diff</button>
        </div>}
        <button type="button" className="scm-tool scm-wrap" aria-label="Wrap lines" title="Wrap lines" aria-pressed={wrap} onClick={() => setWrap(value => !value)}>
          <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M2 4h16M2 9h12a3 3 0 0 1 0 6h-4m2.5-2.5L10 15l2.5 2.5M2 15h4"/></svg>
        </button>
        <button type="button" className="scm-tool scm-close" aria-label="Close file preview" title="Close file preview (Esc)" aria-keyshortcuts="Escape" onClick={onClose}>
          <Icon name="close" size={16} />
        </button>
      </header>
      {diff?.truncated && <div className="change-review__notice" role="status">Partial diff. Counts cover only the lines shown.</div>}
      <pre ref={sourceRef} className={`change-review__source${source ? ' scm-source md__code' : ''}`} data-wrap={wrap} tabIndex={0} role="region" aria-label={source ? 'File contents' : 'Diff contents'}>
        {!diff && <span className="change-review__state studio-muted" role="status">Loading…</span>}
        {currentResult?.error && <span className="change-review__state studio-error" role="alert">{currentResult.error}</span>}
        {diff && !currentResult?.error && !diff.patch.length && <span className="change-review__state studio-muted">No text changes to display.</span>}
        {source ? <FileSource path={selection.path} rows={source} /> : diff?.patch.map((line, index) => (
          <span key={index} className={`studio-diff-${line.kind}`}>
            <span className="diff-gutter" aria-hidden="true">{line.oldLine}</span>
            <span className="diff-gutter" aria-hidden="true">{line.newLine}</span>
            <span className="diff-code">{line.text}</span>
          </span>
        ))}
      </pre>
    </section>
  )
}

type BranchPickerProps = {
  snap: Snapshot; branch: string; className: string; children: React.ReactNode
}

/** Reuse the Changes list without opening the task rail or loading a diff. */
export function BranchPicker(props: BranchPickerProps): ReactElement {
  const { storageScope, sessionKey, cwd } = props.snap
  return <WorkspaceBranchPicker key={JSON.stringify([storageScope, sessionKey, cwd])} {...props} />
}

function WorkspaceBranchPicker({ snap, branch, className, children }: BranchPickerProps): ReactElement {
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const scm = useScm(snap)
  const close = useCallback(() => setOpen(false), [])
  const online = snap.connection === 'online'
  useEffect(() => { if (!online) close() }, [online, close])
  return <>
    <button type="button" ref={trigger} className={className} disabled={!online}
      title={online ? `Switch or create a branch · ${branch}` : 'Reconnect to switch branches'}
      aria-label={`Switch branch, current branch ${branch}`} aria-haspopup="dialog" aria-expanded={open}
      onClick={() => { scm.setError(''); setOpen(value => !value) }}>
      {children}
    </button>
    {open && online && <BranchList floating scm={scm} triggerRef={trigger} onDone={close} />}
  </>
}

function BranchList({ scm, triggerRef, onDone, floating = false }: {
  scm: ReturnType<typeof useScm>; triggerRef?: { readonly current: HTMLButtonElement | null }; onDone: () => void; floating?: boolean
}): ReactElement {
  const [branches, setBranches] = useState<ScmBranch[] | null>(null)
  const [name, setName] = useState('')
  const [filter, setFilter] = useState('')
  const listRef = useRef<HTMLDivElement>(null)
  // The composer and details card both clip overflow. Use Chromium's top
  // layer so scrolling either container never cuts off the branch list.
  useLayoutEffect(() => {
    const list = listRef.current
    const button = triggerRef?.current
    if (!floating || !list || !button) return
    list.showPopover()
    const place = () => {
      const rect = button.getBoundingClientRect()
      const above = rect.top - 20
      const below = window.innerHeight - rect.bottom - 20
      const up = above > below
      list.style.maxHeight = `${Math.max(80, up ? above : below)}px`
      list.style.top = `${Math.max(12, up ? rect.top - list.offsetHeight - 8 : rect.bottom + 8)}px`
      list.style.left = `${Math.max(12, Math.min(rect.right - list.offsetWidth, window.innerWidth - list.offsetWidth - 12))}px`
    }
    place()
    list.querySelector('input')?.focus({ preventScroll: true })
    const observer = new ResizeObserver(place)
    observer.observe(list)
    observer.observe(button)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
      list.hidePopover()
    }
  }, [floating, triggerRef])
  useEffect(() => {
    let current = true
    void scm.call('git.branches').then(result => { if (current) setBranches(Array.isArray(result.branches) ? result.branches as ScmBranch[] : []) }).catch(failure => { if (current) { setBranches([]); scm.setError(failure instanceof Error ? failure.message : String(failure)) } })
    return () => { current = false }
  }, [scm.call])
  useEffect(() => {
    if (typeof document === 'undefined' || typeof window === 'undefined') return
    const onOutside = (event: MouseEvent): void => {
      const target = event.target as Node | null
      if (!target) return
      if (listRef.current?.contains(target) || triggerRef?.current?.contains(target)) return
      onDone()
    }
    const onEscape = (event: globalThis.KeyboardEvent): void => {
      if (event.key === 'Escape') {
        event.preventDefault()
        event.stopPropagation()
        onDone()
        triggerRef?.current?.focus()
      }
    }
    document.addEventListener('mousedown', onOutside)
    window.addEventListener('keydown', onEscape, true)
    return () => {
      document.removeEventListener('mousedown', onOutside)
      window.removeEventListener('keydown', onEscape, true)
    }
  }, [onDone, triggerRef])
  const switchTo = async (branch: string, create = false): Promise<void> => {
    const result = await scm.act(create ? 'Creating branch…' : 'Switching branch…', 'git.switch', { branch, create })
    if (result?.repository === null) {
      scm.setError(text(result.reason) || 'This folder is no longer a Git repository.')
    } else if (result) {
      onDone()
      triggerRef?.current?.focus({ preventScroll: true })
    }
  }
  const shown = (branches ?? []).filter(branch => !filter || branch.name.toLowerCase().includes(filter.toLowerCase()))
  return (
    <div
      ref={listRef}
      className="scm-branches"
      popover={floating ? 'manual' : undefined}
      role="dialog"
      aria-label="Branches"
      onKeyDown={event => {
        if (event.key === 'Escape') {
          event.preventDefault()
          event.stopPropagation()
          onDone()
          triggerRef?.current?.focus()
        }
      }}
    >
      <div className="scm-branches__head">
        <input type="search" value={filter} placeholder="Filter branches…" aria-label="Filter branches" onChange={event => setFilter(event.target.value)}
          onKeyDown={event => {
            if (event.key === 'ArrowDown') {
              event.preventDefault()
              listRef.current?.querySelector<HTMLButtonElement>('li button:enabled')?.focus()
            }
          }} autoFocus />
        <button type="button" className="scm-tool" aria-label="Close branches" title="Close branches (Esc)" onClick={() => { onDone(); triggerRef?.current?.focus() }}>
          <Icon name="close" size={12} />
        </button>
      </div>
      <ul onKeyDown={event => {
        if (event.altKey || event.ctrlKey || event.metaKey) return
        const options = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:enabled'))
        const next = menuDestination(event.key, options.findIndex(item => item === event.target), options.length)
        if (next === undefined) return
        event.preventDefault()
        event.stopPropagation()
        options[next]?.focus()
      }}>
        {branches === null && <li className="studio-muted">Loading branches…</li>}
        {branches !== null && shown.length === 0 && !scm.error && <li className="studio-muted">No matching branches.</li>}
        {shown.map(branch => (
          <li key={branch.name}>
            <button type="button" title={branch.name} aria-current={branch.current || undefined} disabled={branch.current || Boolean(scm.busy)} onClick={() => void switchTo(branch.name)}>
              <Icon name={branch.current ? 'check' : 'branch'} size={12} />
              <span>{branch.name}</span>
              <small>{branch.updated}</small>
            </button>
          </li>
        ))}
      </ul>
      {floating && scm.error && <p role="alert" className="studio-error">{scm.error}</p>}
      {floating && scm.busy && <span role="status" className="studio-muted">{scm.busy}</span>}
      <form className="scm-branches__new" onSubmit={event => { event.preventDefault(); if (name.trim() && !scm.busy) void switchTo(name.trim(), true) }}>
        <input value={name} placeholder="New branch name" aria-label="New branch name" spellCheck={false} onChange={event => setName(event.target.value)} />
        <button type="submit" className="btn" disabled={!name.trim() || Boolean(scm.busy)}>Create</button>
      </form>
    </div>
  )
}

export function History({ scm, head, selected, onSelect, onToggleCommit }: { scm: ReturnType<typeof useScm>; head: string; selected: ScmSelection | null; onSelect: (selection: ScmSelection) => void; onToggleCommit: () => void }): ReactElement {
  const [commits, setCommits] = useState<ScmCommit[] | null>(null)
  const [open, setOpen] = useState('')
  const [detail, setDetail] = useState<{ commit: ScmCommitDetail; files: ScmFile[] } | null>(null)
  const [error, setError] = useState('')
  const requestEpoch = useRef(0)
  useEffect(() => () => { requestEpoch.current++ }, [head, scm.call])
  useEffect(() => {
    let current = true
    if (!head) { setCommits([]); return }
    void scm.call('git.log', { limit: 15 }).then(result => { if (current) setCommits(Array.isArray(result.commits) ? result.commits as ScmCommit[] : []) }).catch(() => { if (current) setCommits([]) })
    return () => { current = false }
  }, [head, scm.call])
  const toggle = (commit: ScmCommit): void => {
    onToggleCommit()
    const epoch = ++requestEpoch.current
    if (open === commit.hash) { setOpen(''); setDetail(null); setError(''); return }
    setOpen(commit.hash); setDetail(null); setError('')
    void scm.call('git.show', { commit: commit.hash })
      .then(result => {
        if (epoch !== requestEpoch.current) return
        const shown = { commit: result.commit as ScmCommitDetail, files: Array.isArray(result.files) ? result.files as ScmFile[] : [] }
        setDetail(shown)
      })
      .catch(failure => { if (epoch === requestEpoch.current) setError(failure instanceof Error ? failure.message : String(failure)) })
  }
  if (commits === null) return <p className="studio-muted scm__history-note">Loading…</p>
  if (commits.length === 0) return <p className="studio-muted scm__history-note">No commits yet.</p>
  return (
    <ul className="scm-log">
      {commits.map(commit => {
        const expanded = open === commit.hash
        return (
          <li key={commit.hash} className={expanded ? 'is-open' : ''}>
            <button type="button" className="scm-log__row" aria-expanded={expanded} title={`${commit.hash}\n${commit.author}, ${commit.when}`} onClick={() => toggle(commit)}>
              <span className="scm-log__subject">{commit.subject}</span>
              <span className="scm-log__meta"><code>{commit.short}</code> · {commit.author} · {commit.when}</span>
            </button>
            {expanded && <div className="scm-log__detail">
              {error && <p className="scm__error">{error}</p>}
              {!detail && !error && <p className="studio-muted scm__history-note">Loading…</p>}
              {detail?.commit.body && <p className="scm-log__body">{reflowContextText(detail.commit.body)}</p>}
              {detail && detail.files.length === 0 && <p className="studio-muted scm__history-note">{detail.commit.parents > 1 ? 'Merge commit with no changes against its first parent.' : 'No file changes.'}</p>}
              {detail && detail.files.length > 0 && <ul className="scm-files">
                {detail.files.map(file => {
                  const isSelected = selected?.group === 'commit' && selected.commit?.hash === commit.hash && selected.path === file.path
                  const dir = dirname(file.path)
                  return (
                    <li key={file.path} className={`scm-file${isSelected ? ' is-selected' : ''}`}>
                      <Icon name="file" size={16} />
                      <button className="scm-file__open" aria-current={isSelected ? 'true' : undefined} title={file.origPath ? `${file.origPath} → ${file.path}` : file.path} onClick={() => onSelect({ path: file.path, group: 'commit', commit: { hash: commit.hash, short: commit.short, ...(file.origPath ? { origPath: file.origPath } : {}) } })}>
                        <span className="scm-file__name">{basename(file.path)}</span>
                        {dir && <span className="scm-file__dir">{dir}</span>}
                      </button>
                      <span className={`scm-badge scm-badge--${file.status}`} title={STATUS_LABEL[file.status] ?? 'Changed'}>{STATUS_LABEL[file.status] ?? file.status}</span>
                    </li>
                  )
                })}
              </ul>}
            </div>}
          </li>
        )
      })}
    </ul>
  )
}
