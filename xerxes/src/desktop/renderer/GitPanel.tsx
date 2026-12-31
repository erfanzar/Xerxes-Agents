// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactElement, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { menuDestination } from '../../client/menuNavigation.js'
import type { DiffLine } from '../../workspace/gitDiff.js'
import type { ScmBranch, ScmCommit, ScmCommitDetail, ScmFile, ScmStatus } from '../../workspace/gitScm.js'
import { desktopCall, text, type RpcRecord } from './desktopRpc.js'
import { highlightLines } from './codeHighlight.js'
import { grammarFor } from './syntax.js'
import { CopyButton } from './CopyButton.js'
import { CodeCell, DiffLines } from './DiffLines.js'
import { Icon } from './Icon.js'
import { PanelDivider } from './layout.js'
import { pageIsInactive } from './pageVisibility.js'
import { readStorage, useAliveRef, writeStorage } from './panelPrimitives.js'
import { reflowContextText } from './ContextInspector.js'
import { store, type Snapshot } from './store.js'

export type ScmGroupKey = 'conflicts' | 'staged' | 'unstaged' | 'untracked'
export interface ScmSelection { readonly path: string; readonly group: ScmGroupKey | 'commit'; readonly commit?: { readonly hash: string; readonly short: string; readonly origPath?: string } }
const STATUS_LABEL: Record<string, string> = { M: 'Modified', A: 'Added', D: 'Deleted', R: 'Renamed', C: 'Copied', T: 'Type changed', U: 'Conflict', '?': 'Untracked' }
const DRAFT_KEY = 'xerxes.git.draft.', SPLIT_KEY = 'xerxes.git.fileListWidth'
const errText = (f: unknown): string => (f instanceof Error ? f.message : String(f))
const basename = (p: string): string => p.split('/').pop() || p
const dirname = (p: string): string => { const i = p.lastIndexOf('/'); return i > 0 ? p.slice(0, i) : '' }
export const statusLetter = (file: ScmFile, group: ScmGroupKey): string => group === 'conflicts' ? '!' : file.status === '?' ? 'U' : file.status
export const statusLabel = (file: ScmFile, group: ScmGroupKey): string => group === 'conflicts' ? 'Merge conflict' : STATUS_LABEL[file.status] ?? 'Changed'
export const ANTIGRAVITY_PULL_REQUEST_PROMPT = 'Create a pull request for the current changes.'
export const ANTIGRAVITY_REVIEW_PROMPT = 'Review the current git changes.'
export const ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT = 'Commit and push the current changes.'
export const isAntigravityAcpSession = (snap: Pick<Snapshot, 'acpBinding'> & Partial<Pick<Snapshot, 'savedAcpBinding'>>): boolean =>
  Boolean((snap.acpBinding?.connected && snap.acpBinding.provider === 'antigravity') || (snap.savedAcpBinding && snap.savedAcpBinding.provider === 'antigravity'))
export const prefillComposerPrompt = (prompt: string): void => { if (typeof window !== 'undefined') window.dispatchEvent(new CustomEvent('xerxes:prefill-prompt', { detail: prompt })) }

export const pullRequestPrompt = (branch: string | null): string =>
  `Open a pull request for the work in this repository${branch ? ` (current branch \`${branch}\`)` : ''}.\n\n`
  + "1. Check `gh auth status` and the remote. If `gh` is missing or not signed in, stop and tell me exactly what to run.\n2. Look at the uncommitted changes (respect .gitignore). If there are any, commit them in logical commits following this repository's commit-message conventions (read recent `git log` and any AGENTS.md or CONTRIBUTING notes).\n3. If the current branch is the default branch, create a new branch named after the change first, so the pull request has a head branch. Never force-push and never rewrite published history.\n4. Understand the whole change before writing about it: read `git log` and `git diff` from the merge base with the default branch. If it spans many files or areas and agents are available (not turned off for this conversation), summarize it with a Workflow: one agent per area, each returning what changed, why, user-visible effects and risks.\n5. Run the project's own checks that cover the change (its test, lint and type-check commands from the README, AGENTS.md or package scripts) and keep the exact commands and results. If something fails, say so in the pull request; do not hide it.\n6. Push the branch, then run `gh pr create` (not a draft). Title: the repository's commit convention if it has one, otherwise a short imperative summary. Follow the repository's pull request template if it has one; otherwise write the body with these sections:\n"
  + "   - **Summary** — two or three sentences on what this does and why.\n   - **Changes** — grouped by area, with the key files and what changed in each.\n   - **Behaviour changes** — anything a user or caller will notice, including breaking changes, migrations and new settings or defaults.\n   - **How it was tested** — the commands you ran and their results, plus any manual checks.\n   - **Risks and rollback** — what could go wrong, what to watch after merging, and how to back it out.\n   - **Follow-ups** — known gaps left for later, if any.\n   Link related issues when the commits or branch name reference them. Keep it factual: only claim what you verified.\n7. Reply with the pull request URL and a one-line summary."

export function reviewPrompt(status: Pick<ScmStatus, 'branch' | 'hasHead'>): string {
  const read = status.hasHead ? '`git diff HEAD` (staged and unstaged together) plus the untracked files from `git ls-files --others --exclude-standard`' : '`git ls-files --others --exclude-standard` and the new files themselves (there is no commit yet)'
  return `Do a deep code review of all uncommitted changes${status.branch ? ` on branch \`${status.branch}\`` : ''} — staged, unstaged and new files alike. Respect .gitignore: files it matches are not part of the change, so leave them out.\n\nStart by sizing the change with ${read} (\`git diff HEAD --stat\` for the numbers).\n\n- Small change (a handful of files): review it yourself. Open the surrounding code wherever a change's correctness depends on it, and check the callers of anything whose behavior changed.\n- Larger change (roughly more than 8 files or 400 changed lines), when agents are available and not turned off for this conversation: run the review as a Workflow so it is faster and more thorough. Phase "Review": split the change into slices by module or directory (about 10 files each) and give each slice to a reviewer agent with a findings schema (file, line, severity, problem, when it goes wrong, fix); tell each reviewer to read surrounding code and callers, not just the diff. Phase "Verify": give every finding of medium severity or above to an independent skeptic agent told to refute it by reading the code; keep only findings the skeptic confirms. Use a fast model for slicing and a strong model for reviewing and verifying.\n\nReport findings most severe first: correctness bugs, regressions, security problems, races, unhandled errors, and missing or weakened tests. For each, give file:line, what goes wrong and when, and a concrete fix. Skip style nits. If you find nothing serious, say so plainly. If a workflow ran, say how many findings were raised and how many survived verification.\n\nDo not modify any files.`
}

export type PrimaryAction = { readonly kind: 'commit'; readonly label: string; readonly title: string; readonly stagedOnly?: boolean } | { readonly kind: 'push' | 'pull' | 'sync' | 'publish'; readonly label: string; readonly title: string }
export function primaryAction(repo: Pick<ScmStatus, 'upstream' | 'ahead' | 'behind' | 'branch' | 'hasHead' | 'detached'> & { readonly counts?: Pick<ScmStatus['counts'], 'staged'> }, total: number): PrimaryAction {
  const staged = repo.counts?.staged ?? 0, plural = (n: number) => `${n} commit${n === 1 ? '' : 's'}`
  if (staged > 0) return { kind: 'commit', stagedOnly: true, label: `Commit staged (${staged})`, title: `Commit ${staged} staged file${staged === 1 ? '' : 's'} without sweeping in unstaged changes` }
  if (total > 0 || !repo.hasHead || repo.detached || !repo.branch) return { kind: 'commit', stagedOnly: false, label: 'Commit all', title: `Commit all ${total} changed file${total === 1 ? '' : 's'} (.gitignore respected)` }
  if (!repo.upstream) return { kind: 'publish', label: 'Publish branch', title: `Push ${repo.branch} to the remote and track it` }
  if (repo.ahead > 0 && repo.behind > 0) return { kind: 'sync', label: `Sync ↓${repo.behind} ↑${repo.ahead}`, title: `Pull ${plural(repo.behind)} (fast-forward), then push ${plural(repo.ahead)} to ${repo.upstream}` }
  if (repo.ahead > 0) return { kind: 'push', label: `Push ${repo.ahead}`, title: `Push ${plural(repo.ahead)} to ${repo.upstream}` }
  if (repo.behind > 0) return { kind: 'pull', label: `Pull ${repo.behind}`, title: `Pull ${plural(repo.behind)} from ${repo.upstream} (fast-forward only)` }
  return { kind: 'commit', stagedOnly: false, label: 'Commit all', title: 'Nothing to commit' }
}

function useScm(snap: Snapshot) {
  const [repo, setRepo] = useState<ScmStatus | null | undefined>(undefined), [reason, setReason] = useState(''), [error, setError] = useState(''), [busy, setBusy] = useState(''), alive = useAliveRef()
  const call = useCallback((method: string, params: RpcRecord = {}) => desktopCall(window.xerxes, snap.sessionKey, method, params), [snap.sessionKey])
  const refresh = useCallback(async () => {
    try { const r = await call('git.status'); if (!alive.current) return; const repository = r.repository as ScmStatus | null; setRepo(repository ?? null); store.syncBranch(repository?.branch ?? ''); setReason(text(r.reason)) }
    catch (f) { if (alive.current) setError(errText(f)) }
  }, [call, alive])
  const act = useCallback(async (label: string, method: string, params: RpcRecord = {}): Promise<RpcRecord | null> => {
    setBusy(label); setError('')
    try { const r = await call(method, params); if (alive.current && r.status) { const next = r.status as ScmStatus; setRepo(next); store.syncBranch(next.branch ?? '') }; return r }
    catch (f) { if (alive.current) setError(errText(f)); return null } finally { if (alive.current) setBusy('') }
  }, [call, alive])
  return { repo, reason, error, setError, busy, call, refresh, act }
}

/** Threads record absolute or project-relative paths; Git reports them from the repository root, which can sit above the project. */
export function repoRelativePath(root: string, cwd: string, path: string): string {
  const clean = (value: string): string => value.replace(/\\/g, '/').replace(/\/+$/, ''), base = clean(root), target = clean(path).replace(/^\.\//, '')
  const full = /^(?:\/|[a-z]:\/)/i.test(target) ? target : `${clean(cwd) || base}/${target}`
  return full.startsWith(`${base}/`) ? full.slice(base.length + 1) : target
}

export function reconcilePreview(repo: Pick<ScmStatus, ScmGroupKey>, current: ScmSelection | null, requestedPath = ''): ScmSelection | null {
  if (!requestedPath && (!current || current.group === 'commit')) return current
  const path = requestedPath || current?.path
  if (!path) return null
  if (!requestedPath && current && current.group !== 'commit' && repo[current.group].some(f => f.path === path)) return current
  for (const group of ['conflicts', 'unstaged', 'untracked', 'staged'] as const) if (repo[group].some(f => f.path === path)) return { path, group }
  return null
}

export function reviewSplit(width: number, preferred: number | null) {
  const min = 264, max = Math.max(min, width - 321), initial = Math.min(332, Math.round(width * 0.28))
  return { min, max, value: Math.max(min, Math.min(max, preferred !== null && Number.isFinite(preferred) && preferred > 0 ? preferred : initial)) }
}

export function ChangesSplit({ children, preview, onClose }: { children: ReactElement; preview: ReactElement | null; onClose: () => void }): ReactElement {
  const root = useRef<HTMLDivElement>(null), [width, setWidth] = useState(0), [preferred, setPreferred] = useState<number | null>(() => Number(readStorage(SPLIT_KEY)) || null), reading = Boolean(preview)
  useLayoutEffect(() => {
    const el = root.current
    if (!reading || !el) return
    const measure = () => setWidth(el.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(measure); observer.observe(el); return () => observer.disconnect()
  }, [reading])
  const split = reviewSplit(width, preferred)
  return (
    <div ref={root} className={reading ? 'scm scm--reading' : 'scm'} style={{ '--scm-list-width': `${split.value}px` } as CSSProperties}
      onKeyDown={e => { if (reading && e.key === 'Escape' && !e.defaultPrevented && !e.nativeEvent.isComposing && !(e.target as HTMLElement).closest('textarea,input,.scm-branches,[role="alertdialog"]')) { e.preventDefault(); e.stopPropagation(); onClose() } }}>
      {children}{reading && <PanelDivider label="Resize file preview" {...split} onChange={size => { setPreferred(size); writeStorage(SPLIT_KEY, String(size)) }} />}{preview}
    </div>
  )
}

export function GitPanel({ snap, initialPath = '', initialRequest = 0, actionSlot = null, onPreviewChange, onSnapshots, onReviewSent }: {
  snap: Snapshot; initialPath?: string; initialRequest?: number; actionSlot?: HTMLElement | null; onPreviewChange?: (open: boolean) => void; onSnapshots?: () => void; onReviewSent?: () => void
}): ReactElement {
  const scm = useScm(snap), { repo, refresh } = scm
  const [selected, setSelected] = useState<ScmSelection | null>(null), [message, setMessage] = useState(''), [notice, setNotice] = useState(''), [filter, setFilter] = useState('')
  const [branchesOpen, setBranchesOpen] = useState(false), [historyOpen, setHistoryOpen] = useState(false)
  const [pendingDiscard, setPendingDiscard] = useState<{ readonly files: readonly ScmFile[]; readonly prompt: string } | null>(null)
  const listRef = useRef<HTMLDivElement>(null), branchBtnRef = useRef<HTMLButtonElement>(null), [missing, setMissing] = useState(''), linked = useRef(''), previewed = useRef('')

  useEffect(() => { void refresh() }, [refresh, snap.cwd, snap.branch])
  useEffect(() => { if (!snap.turnActive) void refresh() }, [snap.turnActive, snap.changes.length, refresh])
  useEffect(() => {
    const onFocus = () => { void refresh() }
    window.addEventListener('focus', onFocus)
    const timer = setInterval(() => { if (!pageIsInactive()) void refresh() }, 12_000)
    return () => { window.removeEventListener('focus', onFocus); clearInterval(timer) }
  }, [refresh])
  const draftKey = repo ? DRAFT_KEY + repo.root : ''
  useEffect(() => { if (draftKey) setMessage(sessionStorage.getItem(draftKey) ?? '') }, [draftKey])
  useEffect(() => { if (draftKey) { if (message) sessionStorage.setItem(draftKey, message); else sessionStorage.removeItem(draftKey) } }, [draftKey, message])

  const groups = useMemo(() => repo ? ([['conflicts', 'Merge conflicts', repo.conflicts], ['staged', 'Staged changes', repo.staged], ['unstaged', 'Unstaged', [...repo.unstaged, ...repo.untracked]]] as const) : [], [repo])
  const previewOpen = Boolean(repo && selected)
  useLayoutEffect(() => { if (!previewOpen) return; onPreviewChange?.(true); return () => onPreviewChange?.(false) }, [previewOpen, onPreviewChange])
  const closePreview = () => {
    const row = listRef.current?.querySelector<HTMLButtonElement>('.scm-file__open[aria-current="true"]')
    previewed.current = repo?.root ?? ''
    setSelected(null)
    requestAnimationFrame(() => { (row?.isConnected ? row : listRef.current?.querySelector<HTMLButtonElement>('.scm-switch [aria-pressed=true]'))?.focus({ preventScroll: true }) })
  }
  useEffect(() => {
    if (!repo) { setSelected(null); return }
    if (!initialPath) linked.current = ''
    const link = initialPath ? `${initialRequest}:${initialPath}` : ''
    if (initialPath && linked.current !== link) {
      linked.current = link
      const hit = reconcilePreview(repo, null, initialPath) ?? reconcilePreview(repo, null, repoRelativePath(repo.root, snap.cwd, initialPath))
      setMissing(hit ? '' : initialPath)
      if (hit) { previewed.current = repo.root; setFilter(''); setHistoryOpen(false); setSelected(hit); return }
    }
    // With room for the list and a diff (640px, as in layout.css), open the first diff so the evidence is on screen without another click.
    const first = repo.conflicts[0] ?? repo.unstaged[0] ?? repo.untracked[0] ?? repo.staged[0], host = listRef.current?.closest('.desk')
    const openFirst = Boolean(first && host && previewed.current !== repo.root && (listRef.current?.parentElement?.clientWidth ?? 0) > 640)
    if (openFirst) previewed.current = repo.root
    setSelected(c => reconcilePreview(repo, c) ?? (openFirst && !c ? reconcilePreview(repo, null, first!.path) : null))
  }, [repo, initialPath, initialRequest])
  const threadEdit = missing && <button type="button" className="btn" onClick={() => { setMissing(''); store.openChange(missing) }}>Show the thread’s edit</button>

  if (repo === undefined) {
    if (/Unknown method: git\./.test(scm.error)) return <div className="scm scm--empty"><div className="scm-empty"><Icon name="branch" size={22} /><strong>Update the workspace runtime</strong><p>The running runtime is older than this app and has no Git support yet. Updating restarts it once your running work finishes.</p></div><button type="button" className="btn" onClick={() => { void store.restartDaemon().then(() => refresh()) }}>Update runtime</button></div>
    return <div className="scm scm--empty"><p className="studio-muted" role="status">Reading the repository…</p>{scm.error && <p className="studio-error" role="alert">{scm.error}</p>}</div>
  }
  if (repo === null) return <div className="scm scm--empty"><div className="scm-empty"><Icon name="branch" size={22} /><strong>No git repository</strong><p>{scm.reason || 'This folder is not a git repository.'}</p></div>{initialPath && <button type="button" className="btn" onClick={() => store.openChange(initialPath)}>Show the thread’s edit</button>}{onSnapshots && <button type="button" className="btn" onClick={onSnapshots}>Snapshots &amp; restore</button>}</div>

  const total = repo.counts.staged + repo.counts.unstaged + repo.counts.untracked + repo.counts.conflicts, unstagedTotal = repo.counts.unstaged + repo.counts.untracked
  const hasStaged = repo.counts.staged > 0, hasBothStagedAndUnstaged = hasStaged && unstagedTotal > 0, canCommit = Boolean(message.trim()) && !scm.busy && repo.counts.conflicts === 0 && total > 0
  const primary = primaryAction(repo, total), query = filter.trim().toLowerCase(), showEditor = total > 0 || primary.kind !== 'commit'
  const showHistory = (open: boolean) => { if (historyOpen !== open) { setHistoryOpen(open); setSelected(null); setPendingDiscard(null) } }
  const runSync = (label: string, method: string, done: string) => { void scm.act(label, method).then(r => r && setNotice(done)) }
  const commit = async (commitAll = !hasStaged) => {
    if (!canCommit) return
    const r = await scm.act('Committing…', 'git.commit', { message, all: commitAll })
    if (!r) return
    const done = r.commit as ScmCommit | undefined
    setMessage(''); setNotice(done ? `Committed ${done.short} · ${done.subject}` : 'Committed')
  }
  const runPrimary = async () => {
    if (primary.kind === 'commit') return commit(!primary.stagedOnly)
    if (primary.kind === 'sync' && !(await scm.act('Pulling…', 'git.pull'))) return
    if (primary.kind === 'pull') { if (await scm.act('Pulling…', 'git.pull')) setNotice('Pulled.'); return }
    if (await scm.act(primary.kind === 'publish' ? 'Publishing…' : 'Pushing…', 'git.push')) setNotice(primary.kind === 'publish' ? 'Branch published.' : primary.kind === 'sync' ? 'Synced.' : `Pushed to ${repo.upstream}.`)
  }
  // The next Git step sits in the sheet header, where it stays visible while a diff is open. An empty message sends focus to its field.
  const headerAction = () => {
    if (primary.kind !== 'commit' || canCommit) { void runPrimary(); return }
    setHistoryOpen(false)
    const field = (): HTMLTextAreaElement | null | undefined => listRef.current?.querySelector<HTMLTextAreaElement>('.scm__commit textarea')
    if (!field()?.offsetWidth) setSelected(null)
    requestAnimationFrame(() => field()?.focus())
  }
  const headerButton = actionSlot && showEditor ? createPortal(
    <button type="button" className="btn btn--solid work-commit" disabled={Boolean(scm.busy) || (primary.kind === 'commit' && repo.counts.conflicts > 0)}
      title={primary.kind === 'commit' && repo.counts.conflicts ? 'Resolve merge conflicts first' : primary.kind === 'commit' && !message.trim() ? 'Write a commit message first' : primary.title} onClick={headerAction}>{primary.label}</button>, actionSlot) : null
  const generate = async () => { const r = await scm.act('Drafting a message…', 'git.commitMessage'); if (r && typeof r.message === 'string') setMessage(r.message) }
  const review = () => {
    if (isAntigravityAcpSession(snap)) { prefillComposerPrompt(ANTIGRAVITY_REVIEW_PROMPT); setNotice('Review prompt pre-filled in the composer. Review and send when ready.') }
    else { void store.submit(reviewPrompt(repo)); setNotice(snap.turnActive ? 'Review request queued for when the current step settles.' : 'Review request sent to the chat.') }
    onReviewSent?.()
  }
  const discard = (files: readonly ScmFile[]) => {
    if (!files.length) return
    const untracked = files.filter(f => f.status === '?').length, what = files.length === 1 ? `“${files[0]!.path}”` : `${files.length} files`
    setPendingDiscard({ files, prompt: untracked === files.length ? `Delete ${what}? ${files.length === 1 ? 'It is' : 'They are'} untracked, so this cannot be undone.` : `Discard your unstaged changes to ${what}? This cannot be undone.${untracked ? ` ${untracked} untracked file${untracked === 1 ? '' : 's'} will be deleted.` : ''}` })
  }
  const confirmDiscard = () => { if (!pendingDiscard) return; const paths = pendingDiscard.files.map(f => f.path); setPendingDiscard(null); void scm.act('Discarding…', 'git.discard', { paths }) }
  const onMessageKey = (e: KeyboardEvent<HTMLTextAreaElement>) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); void commit(!hasStaged) } }
  const pullLabel = repo.behind ? `Pull ${repo.behind} commit${repo.behind === 1 ? '' : 's'}` : 'Pull', pushLabel = repo.ahead ? `Push ${repo.ahead} commit${repo.ahead === 1 ? '' : 's'} to ${repo.upstream}` : `Push to ${repo.upstream}`
  const sync = repo.upstream ? <>
    <button type="button" className="scm-tool" aria-label={pullLabel} title={repo.behind ? `${pullLabel} (fast-forward only)` : 'Pull'} disabled={Boolean(scm.busy)} onClick={() => runSync('Pulling…', 'git.pull', 'Pulled.')}><Icon name="arrowDown" size={13} />{repo.behind > 0 && <span>{repo.behind}</span>}</button>
    <button type="button" className="scm-tool" aria-label={pushLabel} title={pushLabel} disabled={Boolean(scm.busy)} onClick={() => runSync('Pushing…', 'git.push', `Pushed to ${repo.upstream}.`)}><Icon name="arrowUp" size={13} />{repo.ahead > 0 && <span>{repo.ahead}</span>}</button>
  </> : repo.branch && repo.hasHead && primary.kind !== 'publish' ? <button type="button" className="scm-tool scm-tool--label" title="Push this branch and track it on the remote" disabled={Boolean(scm.busy)} onClick={() => runSync('Publishing…', 'git.push', 'Branch published.')}><Icon name="cloud" size={13} /><span>Publish</span></button> : null

  return (
    <ChangesSplit onClose={closePreview} preview={selected && <FileDiff scm={scm} selection={selected} repo={repo} onClose={closePreview} />}>
      <div className="scm__side" ref={listRef}>
        {headerButton}
        <header className="scm__head">
          <button ref={branchBtnRef} type="button" className="scm-branch" aria-expanded={branchesOpen} title={repo.detached ? 'Detached HEAD · pick a branch' : 'Switch or create a branch'} onClick={() => setBranchesOpen(v => !v)}><Icon name="branch" size={14} /><span>{repo.detached ? 'Detached HEAD' : repo.branch ?? 'No branch'}</span><Icon name="caretDown" size={11} /></button>
          <span className="scm__tools">{sync}<button type="button" className="scm-tool" aria-label="Fetch from remotes" title="Fetch from remotes" disabled={Boolean(scm.busy)} onClick={() => void scm.act('Fetching…', 'git.fetch')}><Icon name="retry" size={13} /></button></span>
        </header>
        {branchesOpen && <BranchList scm={scm} triggerRef={branchBtnRef} onDone={() => setBranchesOpen(false)} />}
        <div className="scm-switch" data-clean={total === 0 || historyOpen || undefined} role="group" aria-label="Repository view">
          <button type="button" aria-pressed={!historyOpen} onClick={() => showHistory(false)}><Icon name="changes" size={15} /> Working tree</button>
          <button type="button" aria-pressed={historyOpen} onClick={() => showHistory(true)}><Icon name="clock" size={15} /> History</button>
        </div>
        {pendingDiscard && <div className="scm__confirm" role="alertdialog" aria-label="Confirm discard changes"><span>{pendingDiscard.prompt}</span><div className="scm__confirm-actions"><button type="button" className="btn btn--ghost" disabled={Boolean(scm.busy)} onClick={() => setPendingDiscard(null)}>Cancel</button><button type="button" className="btn btn--danger" disabled={Boolean(scm.busy)} onClick={confirmDiscard}>Discard</button></div></div>}
        {(scm.busy || scm.error || notice) && <div className="scm__status" role={scm.error ? 'alert' : 'status'}>{scm.busy ? <><span className="studio-spinner" /> {scm.busy}</> : scm.error ? <span className="scm__error">{scm.error}</span> : <span>{notice}</span>}{!scm.busy && (scm.error || notice) && <button type="button" className="scm-tool" aria-label="Dismiss" onClick={() => { scm.setError(''); setNotice('') }}><Icon name="close" size={11} /></button>}</div>}
        {missing && <div className="scm__status" role="status"><span>No uncommitted changes in {basename(missing)}.</span>{threadEdit}</div>}
        {historyOpen ? <section className="scm__history" aria-label="Recent commits"><History scm={scm} head={repo.hasHead ? `${repo.branch}:${repo.ahead}:${repo.behind}:${repo.counts.staged}` : ''} selected={selected} onSelect={setSelected} onToggleCommit={() => setSelected(null)} /></section> : <>
          {(total > 8 || filter) && <input className="scm-filter" type="search" aria-label="Filter files" placeholder="Filter files…" value={filter} onChange={e => setFilter(e.target.value)} />}
          <div className="scm__groups">
            {total === 0 && <div className="scm-clean"><Icon name="checkCircle" size={16} /> Nothing to commit. The working tree is clean.</div>}
            {groups.map(([key, title, files]) => files.length === 0 ? null : <ScmGroup key={key} title={title} query={query} count={key === 'unstaged' ? unstagedTotal : repo.counts[key]} files={files} group={key} selected={selected} busy={Boolean(scm.busy)} onSelect={setSelected} onStage={paths => void scm.act('Staging…', 'git.stage', { paths })} onUnstage={paths => void scm.act('Unstaging…', 'git.unstage', { paths })} onStageAll={() => void scm.act('Staging…', 'git.stage', { all: true })} onUnstageAll={() => void scm.act('Unstaging…', 'git.unstage', { all: true })} onDiscard={discard} />)}
            {repo.truncated && <p className="studio-muted scm__more">Showing the first 2,000 files per group.</p>}
            {query && !groups.some(([, , files]) => files.some(f => f.path.toLowerCase().includes(query))) && <p className="scm__history-note studio-muted">No matching files.</p>}
          </div>
          {showEditor && <form className="scm__commit" onSubmit={e => { e.preventDefault(); void runPrimary() }}>
            {query && <div role="note" className="scm__commit-hint">The filter only affects the file list.</div>}
            {total > 0 && <>
              <div className="scm__label"><span>Commit message</span><button type="button" className="scm-tool" disabled={Boolean(scm.busy)} title="Draft a message from your changes with your current model" onClick={() => void generate()}><Icon name="spark" size={14} /> {scm.busy === 'Drafting a message…' ? 'Drafting…' : 'Generate'}</button></div>
              <textarea value={message} rows={Math.min(8, Math.max(2, message.split('\n').length))} placeholder="Describe the changes…" aria-label="Commit message" spellCheck onChange={e => setMessage(e.target.value)} onKeyDown={onMessageKey} />
            </>}
            <div className="scm__commit-row">
              {total > 0 && <button type="button" className="btn" title="Review all changes with the agent" aria-label="Review all changes with the agent" onClick={review}><Icon name="agent" size={15} /> Review</button>}
              <button type="submit" aria-keyshortcuts={primary.kind === 'commit' ? 'Meta+Enter Control+Enter' : undefined} className="btn btn--solid" disabled={primary.kind === 'commit' ? !canCommit : Boolean(scm.busy)} title={primary.kind === 'commit' && repo.counts.conflicts ? 'Resolve merge conflicts first' : primary.kind === 'commit' ? `${primary.title} · ⌘/Ctrl + Enter` : primary.title}><Icon name={primary.kind === 'commit' ? 'check' : primary.kind === 'pull' ? 'arrowDown' : primary.kind === 'publish' ? 'cloud' : primary.kind === 'sync' ? 'retry' : 'arrowUp'} size={13} /> {primary.label}</button>
            </div>
            {hasBothStagedAndUnstaged && <div className="scm__commit-hint" role="note"><span>{repo.counts.staged} staged · {unstagedTotal} unstaged kept</span><button type="button" className="scm-link" disabled={!canCommit} title={`Stage and commit all ${total} changed files`} onClick={() => void commit(true)}>Commit all ({total})</button></div>}
          </form>}
        </>}
        {onSnapshots && <button type="button" className="scm-link" onClick={onSnapshots}><Icon name="archive" size={14} /> Snapshots &amp; restore</button>}
      </div>
    </ChangesSplit>
  )
}

function ScmFileRow({ file, isSelected, onOpen, actions, badgeClass, badgeTitle, badgeText }: {
  file: ScmFile; isSelected: boolean; onOpen: () => void; actions?: ReactNode; badgeClass: string; badgeTitle: string; badgeText: string
}): ReactElement {
  const dir = dirname(file.path)
  return (
    <li className={`scm-file${isSelected ? ' is-selected' : ''}`}>
      <Icon name="file" size={16} />
      <button type="button" className="scm-file__open" aria-current={isSelected ? 'true' : undefined} title={file.origPath ? `${file.origPath} → ${file.path}` : file.path} onClick={onOpen}><span className="scm-file__name">{basename(file.path)}</span>{dir && <span className="scm-file__dir">{dir}</span>}</button>
      {actions}
      <span className={`scm-badge scm-badge--${badgeClass}`} role="img" aria-label={badgeTitle} title={badgeTitle}>{badgeText}</span>
    </li>
  )
}

function ScmGroup({ title, count, query, files, group, selected, busy, onSelect, onStage, onUnstage, onStageAll, onUnstageAll, onDiscard }: {
  title: string; count: number; query: string; files: readonly ScmFile[]; group: ScmGroupKey; selected: ScmSelection | null; busy: boolean
  onSelect: (s: ScmSelection) => void; onStage: (p: string[]) => void; onUnstage: (p: string[]) => void; onStageAll: () => void; onUnstageAll: () => void; onDiscard: (f: readonly ScmFile[]) => void
}): ReactElement {
  const [open, setOpen] = useState(true), staged = group === 'staged', shown = query ? files.filter(f => f.path.toLowerCase().includes(query)) : files
  if (!shown.length) return <></>
  return (
    <section className="scm-group">
      <header className="scm-group__head">
        <button type="button" className="scm-group__toggle" aria-expanded={open} onClick={() => setOpen(v => !v)}><Icon name="chevron" size={12} /><span>{title}</span><span className="scm-count">{query ? `${shown.length} of ${count}` : count}</span></button>
        {!query && <span className="scm-group__actions">
          {!staged && group !== 'conflicts' && <button type="button" className="scm-tool" aria-label="Discard all changes" title="Discard all changes" disabled={busy} onClick={() => onDiscard(files)}><Icon name="trash" size={12} /></button>}
          {staged ? <button type="button" className="scm-tool" aria-label="Unstage all" title="Unstage all" disabled={busy} onClick={onUnstageAll}>Unstage all</button>
            : <button type="button" className="scm-tool" aria-label="Stage all" title="Stage all" disabled={busy} onClick={onStageAll}><Icon name="plus" size={13} /> Stage all</button>}
        </span>}
      </header>
      {open && <ul className="scm-files">{shown.map(file => {
        const rowGroup: ScmGroupKey = file.status === '?' ? 'untracked' : group, discardLbl = file.status === '?' ? 'Delete untracked file' : 'Discard changes', stageLbl = group === 'conflicts' ? 'Mark resolved (stage)' : 'Stage'
        return <ScmFileRow key={`${rowGroup}:${file.path}`} file={file} isSelected={selected?.path === file.path && selected.group === rowGroup} onOpen={() => onSelect({ path: file.path, group: rowGroup })}
          badgeClass={statusLetter(file, rowGroup) === '!' ? 'conflict' : file.status === '?' ? 'untracked' : file.status} badgeTitle={statusLabel(file, rowGroup)} badgeText={statusLetter(file, rowGroup)}
          actions={<span className="scm-file__actions">
            {!staged && group !== 'conflicts' && <button type="button" className="scm-tool" aria-description={file.path} aria-label={discardLbl} title={discardLbl} disabled={busy} onClick={() => onDiscard([file])}><Icon name="trash" size={12} /></button>}
            {staged ? <button type="button" className="scm-tool" aria-description={file.path} aria-label="Unstage" title="Unstage" disabled={busy} onClick={() => onUnstage([file.path])}><Icon name="close" size={11} /></button>
              : <button type="button" className="scm-tool" aria-description={file.path} aria-label={stageLbl} title={stageLbl} disabled={busy} onClick={() => onStage([file.path])}><Icon name={group === 'conflicts' ? 'check' : 'plus'} size={12} /></button>}
          </span>} />
      })}</ul>}
    </section>
  )
}

export const scmSelectionKey = (s: ScmSelection | null): string => s ? `${s.group}:${s.commit?.hash ?? ''}:${s.path}` : ''
export function describePatch(lines: readonly DiffLine[], truncated: boolean) {
  const patch = lines.filter(l => l.kind !== 'file'), additions = patch.filter(l => l.kind === 'add'), deleted = patch.filter(l => l.kind === 'del').length
  const complete = !truncated && additions.length > 0 && !deleted && patch.some(l => l.kind === 'meta' && l.text === 'new file mode 100644') && lines.filter(l => l.kind === 'file').length <= 1
    && patch.every(l => l.kind === 'add' || l.kind === 'hunk' || (l.kind === 'meta' && /^(new file mode |index |\\ )/.test(l.text))) && additions.every((l, i) => l.newLine === i + 1 && l.text.startsWith('+'))
  return { patch, added: additions.length, deleted, truncated, source: complete ? additions.map(l => l.text.slice(1)) : null }
}
export function FileSource({ path, rows }: { path: string; rows: readonly string[] }): ReactElement {
  const highlighted = useMemo(() => highlightLines(rows.join('\n'), grammarFor(path)), [rows, path])
  return <>{rows.map((row, i) => <span key={i} className="scm-source-line"><span className="diff-gutter" aria-hidden="true">{i + 1}</span><CodeCell text={row} spans={highlighted?.[i]} /></span>)}</>
}
export function FileDiff({ scm, selection, repo, onClose }: { scm: Pick<ReturnType<typeof useScm>, 'call'>; selection: ScmSelection; repo: Pick<ScmStatus, 'staged' | 'unstaged' | 'counts'>; onClose: () => void }): ReactElement {
  const [result, setResult] = useState<{ key: string; diff: ReturnType<typeof describePatch>; error?: string } | null>(null), [wrap, setWrap] = useState(true), [raw, setRaw] = useState(false), sourceRef = useRef<HTMLPreElement>(null)
  const selectionKey = scmSelectionKey(selection), currentResult = result?.key === selectionKey ? result : null, diff = currentResult?.diff, source = !raw && diff?.source
  useEffect(() => { const el = sourceRef.current; if (!el) return; el.scrollTop = 0; el.scrollLeft = 0 }, [selectionKey])
  const version = JSON.stringify([repo.staged.find(f => f.path === selection.path), repo.unstaged.find(f => f.path === selection.path), repo.counts])
  useEffect(() => {
    let current = true
    const params = selection.commit ? { path: selection.path, commit: selection.commit.hash, ...(selection.commit.origPath ? { orig_path: selection.commit.origPath } : {}) } : { path: selection.path, staged: selection.group === 'staged', untracked: selection.group === 'untracked' }
    void scm.call('git.diff', params).then(r => { if (current) setResult({ key: selectionKey, diff: describePatch(Array.isArray(r.lines) ? r.lines as DiffLine[] : [], r.truncated === true) }) }).catch(f => { if (current) setResult({ key: selectionKey, diff: describePatch([], false), error: errText(f) }) })
    return () => { current = false }
  }, [selectionKey, version, scm.call])
  const label = selection.commit ? `Commit ${selection.commit.short}` : selection.group === 'staged' ? 'Staged' : selection.group === 'untracked' ? 'New file' : selection.group === 'conflicts' ? 'Conflict' : 'Working tree'
  return (
    <section className="scm__diff change-review__preview" aria-label="Selected file diff">
      <header className="scm-inspect">
        <div className="scm-path" title={selection.path}>
          <div><strong>{basename(selection.path)}</strong><CopyButton key={selection.path} text={selection.path} label="Copy file path" icon /></div>
          <div className="scm-path__meta">{dirname(selection.path) && <span>{dirname(selection.path)}</span>}<span>{label}</span>{diff && diff.added > 0 && <span className="scm-plus">+{diff.added}</span>}{diff && diff.deleted > 0 && <span className="scm-minus">−{diff.deleted}</span>}</div>
        </div>
        {diff?.source && <div className="scm-mode" role="group" aria-label="File view"><button type="button" aria-pressed={!raw} onClick={() => setRaw(false)}>Source</button><button type="button" aria-pressed={raw} onClick={() => setRaw(true)}>Diff</button></div>}
        <button type="button" className="scm-tool scm-wrap" aria-label="Wrap lines" title="Wrap lines" aria-pressed={wrap} onClick={() => setWrap(v => !v)}><svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M2 4h16M2 9h12a3 3 0 0 1 0 6h-4m2.5-2.5L10 15l2.5 2.5M2 15h4" /></svg></button>
        <button type="button" className="scm-tool scm-close" aria-label="Close file preview" title="Close file preview (Esc)" aria-keyshortcuts="Escape" onClick={onClose}><Icon name="close" size={16} /></button>
      </header>
      {diff?.truncated && <div className="change-review__notice" role="status">Partial diff. Counts cover only the lines shown.</div>}
      <pre ref={sourceRef} className={`change-review__source${source ? ' scm-source' : ''}`} data-wrap={wrap} tabIndex={0} role="region" aria-label={source ? 'File contents' : 'Diff contents'}>
        {!diff && <span className="change-review__state studio-muted" role="status">Loading…</span>}
        {currentResult?.error && <span className="change-review__state studio-error" role="alert">{currentResult.error}</span>}
        {diff && !currentResult?.error && !diff.patch.length && <span className="change-review__state studio-muted">No text changes to display.</span>}
        {source ? <FileSource path={selection.path} rows={source} /> : diff && <DiffLines lines={diff.patch} path={selection.path} />}
      </pre>
    </section>
  )
}

type BranchPickerProps = { snap: Snapshot; branch: string; className: string; children: ReactNode }
export const BranchPicker = (props: BranchPickerProps): ReactElement => <WorkspaceBranchPicker key={JSON.stringify([props.snap.storageScope, props.snap.sessionKey, props.snap.cwd])} {...props} />
function WorkspaceBranchPicker({ snap, branch, className, children }: BranchPickerProps): ReactElement {
  const [open, setOpen] = useState(false), trigger = useRef<HTMLButtonElement>(null), scm = useScm(snap), close = useCallback(() => setOpen(false), []), online = snap.connection === 'online'
  useEffect(() => { if (!online) close() }, [online, close])
  return <>
    <button type="button" ref={trigger} className={className} disabled={!online} title={online ? `Switch or create a branch · ${branch}` : 'Reconnect to switch branches'} aria-label={`Switch branch, current branch ${branch}`} aria-haspopup="dialog" aria-expanded={open} onClick={() => { scm.setError(''); setOpen(v => !v) }}>{children}</button>
    {open && online && <BranchList floating scm={scm} triggerRef={trigger} onDone={close} />}
  </>
}

function BranchList({ scm, triggerRef, onDone, floating = false }: { scm: ReturnType<typeof useScm>; triggerRef?: { readonly current: HTMLButtonElement | null }; onDone: () => void; floating?: boolean }): ReactElement {
  const [branches, setBranches] = useState<ScmBranch[] | null>(null), [name, setName] = useState(''), [filter, setFilter] = useState(''), listRef = useRef<HTMLDivElement>(null)
  const closeWithFocus = useCallback(() => { onDone(); triggerRef?.current?.focus() }, [onDone, triggerRef])
  useLayoutEffect(() => {
    const list = listRef.current, button = triggerRef?.current
    if (!floating || !list || !button) return
    list.showPopover()
    const place = () => {
      const r = button.getBoundingClientRect(), above = r.top - 20, below = window.innerHeight - r.bottom - 20, up = above > below
      list.style.maxHeight = `${Math.max(80, up ? above : below)}px`
      list.style.top = `${Math.max(12, up ? r.top - list.offsetHeight - 8 : r.bottom + 8)}px`
      list.style.left = `${Math.max(12, Math.min(r.right - list.offsetWidth, window.innerWidth - list.offsetWidth - 12))}px`
    }
    place(); list.querySelector('input')?.focus({ preventScroll: true })
    const observer = new ResizeObserver(place); observer.observe(list); observer.observe(button)
    window.addEventListener('resize', place); window.addEventListener('scroll', place, true)
    return () => { observer.disconnect(); window.removeEventListener('resize', place); window.removeEventListener('scroll', place, true); list.hidePopover() }
  }, [floating, triggerRef])
  useEffect(() => {
    let current = true
    void scm.call('git.branches').then(r => { if (current) setBranches(Array.isArray(r.branches) ? r.branches as ScmBranch[] : []) }).catch(f => { if (current) { setBranches([]); scm.setError(errText(f)) } })
    return () => { current = false }
  }, [scm.call])
  useEffect(() => {
    if (typeof document === 'undefined' || typeof window === 'undefined') return
    const onOutside = (e: MouseEvent) => { const t = e.target as Node | null; if (t && !listRef.current?.contains(t) && !triggerRef?.current?.contains(t)) onDone() }
    const onEscape = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeWithFocus() } }
    document.addEventListener('mousedown', onOutside); window.addEventListener('keydown', onEscape, true)
    return () => { document.removeEventListener('mousedown', onOutside); window.removeEventListener('keydown', onEscape, true) }
  }, [onDone, closeWithFocus, triggerRef])
  const switchTo = async (branch: string, create = false) => {
    const r = await scm.act(create ? 'Creating branch…' : 'Switching branch…', 'git.switch', { branch, create })
    if (r?.repository === null) scm.setError(text(r.reason) || 'This folder is no longer a Git repository.')
    else if (r) { onDone(); triggerRef?.current?.focus({ preventScroll: true }) }
  }
  const shown = (branches ?? []).filter(b => !filter || b.name.toLowerCase().includes(filter.toLowerCase()))
  return (
    <div ref={listRef} className="scm-branches" popover={floating ? 'manual' : undefined} role="dialog" aria-label="Branches" onKeyDown={e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeWithFocus() } }}>
      <div className="scm-branches__head">
        <input type="search" value={filter} placeholder="Filter branches…" aria-label="Filter branches" onChange={e => setFilter(e.target.value)} onKeyDown={e => { if (e.key === 'ArrowDown') { e.preventDefault(); listRef.current?.querySelector<HTMLButtonElement>('li button:enabled')?.focus() } }} autoFocus />
        <button type="button" className="scm-tool" aria-label="Close branches" title="Close branches (Esc)" onClick={closeWithFocus}><Icon name="close" size={12} /></button>
      </div>
      <ul onKeyDown={e => {
        if (e.altKey || e.ctrlKey || e.metaKey) return
        const options = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('button:enabled')), next = menuDestination(e.key, options.findIndex(item => item === e.target), options.length)
        if (next !== undefined) { e.preventDefault(); e.stopPropagation(); options[next]?.focus() }
      }}>
        {branches === null && <li className="studio-muted">Loading branches…</li>}
        {branches !== null && shown.length === 0 && !scm.error && <li className="studio-muted">No matching branches.</li>}
        {shown.map(b => <li key={b.name}><button type="button" title={b.name} aria-current={b.current || undefined} disabled={b.current || Boolean(scm.busy)} onClick={() => void switchTo(b.name)}><Icon name={b.current ? 'check' : 'branch'} size={12} /><span>{b.name}</span><small>{b.updated}</small></button></li>)}
      </ul>
      {floating && scm.error && <p role="alert" className="studio-error">{scm.error}</p>}
      {floating && scm.busy && <span role="status" className="studio-muted">{scm.busy}</span>}
      <form className="scm-branches__new" onSubmit={e => { e.preventDefault(); if (name.trim() && !scm.busy) void switchTo(name.trim(), true) }}>
        <input value={name} placeholder="New branch name" aria-label="New branch name" spellCheck={false} onChange={e => setName(e.target.value)} />
        <button type="submit" className="btn" disabled={!name.trim() || Boolean(scm.busy)}>Create</button>
      </form>
    </div>
  )
}

export function History({ scm, head, selected, onSelect, onToggleCommit }: { scm: ReturnType<typeof useScm>; head: string; selected: ScmSelection | null; onSelect: (selection: ScmSelection) => void; onToggleCommit: () => void }): ReactElement {
  const [commits, setCommits] = useState<ScmCommit[] | null>(null), [open, setOpen] = useState(''), [detail, setDetail] = useState<{ commit: ScmCommitDetail; files: ScmFile[] } | null>(null), [error, setError] = useState(''), requestEpoch = useRef(0)
  useEffect(() => () => { requestEpoch.current++ }, [head, scm.call])
  useEffect(() => {
    let current = true
    if (!head) { setCommits([]); return }
    void scm.call('git.log', { limit: 15 }).then(r => { if (current) setCommits(Array.isArray(r.commits) ? r.commits as ScmCommit[] : []) }).catch(() => { if (current) setCommits([]) })
    return () => { current = false }
  }, [head, scm.call])
  const toggle = (commit: ScmCommit) => {
    onToggleCommit(); const epoch = ++requestEpoch.current
    if (open === commit.hash) { setOpen(''); setDetail(null); setError(''); return }
    setOpen(commit.hash); setDetail(null); setError('')
    void scm.call('git.show', { commit: commit.hash }).then(r => { if (epoch !== requestEpoch.current) return; setDetail({ commit: r.commit as ScmCommitDetail, files: Array.isArray(r.files) ? r.files as ScmFile[] : [] }) }).catch(f => { if (epoch === requestEpoch.current) setError(errText(f)) })
  }
  if (commits === null) return <p className="studio-muted scm__history-note">Loading…</p>
  if (commits.length === 0) return <p className="studio-muted scm__history-note">No commits yet.</p>
  return (
    <ul className="scm-log">{commits.map(c => {
      const expanded = open === c.hash
      return (
        <li key={c.hash} className={expanded ? 'is-open' : ''}>
          <button type="button" className="scm-log__row" aria-expanded={expanded} title={`${c.hash}\n${c.author}, ${c.when}`} onClick={() => toggle(c)}><span className="scm-log__subject">{c.subject}</span><span className="scm-log__meta"><code>{c.short}</code> · {c.author} · {c.when}</span></button>
          {expanded && <div className="scm-log__detail">
            {error && <p className="scm__error">{error}</p>}
            {!detail && !error && <p className="studio-muted scm__history-note">Loading…</p>}
            {detail?.commit.body && <p className="scm-log__body">{reflowContextText(detail.commit.body)}</p>}
            {detail && detail.files.length === 0 && <p className="studio-muted scm__history-note">{detail.commit.parents > 1 ? 'Merge commit with no changes against its first parent.' : 'No file changes.'}</p>}
            {detail && detail.files.length > 0 && <ul className="scm-files">{detail.files.map(file => (
              <ScmFileRow key={file.path} file={file} isSelected={selected?.group === 'commit' && selected.commit?.hash === c.hash && selected.path === file.path}
                onOpen={() => onSelect({ path: file.path, group: 'commit', commit: { hash: c.hash, short: c.short, ...(file.origPath ? { origPath: file.origPath } : {}) } })}
                badgeClass={file.status} badgeTitle={STATUS_LABEL[file.status] ?? 'Changed'} badgeText={file.status} />
            ))}</ul>}
          </div>}
        </li>
      )
    })}</ul>
  )
}
