// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { moveMenuFocus } from '../../client/menuNavigation.js'
import { useCallback, useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react'
import { store, isBlankTask, showsImmortalsForSession, type Snapshot } from './store.js'
import { desktopCall } from './desktopRpc.js'
import { localMachineLabel } from './runModeView.js'
import { T3Icon, type T3IconName } from './T3Icons.js'
import { activityFleetRows, agentState } from './AgentRoster.js'
import { parseGoal } from './goalText.js'
import {
  ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT, ANTIGRAVITY_PULL_REQUEST_PROMPT, BranchPicker,
  isAntigravityAcpSession, prefillComposerPrompt, pullRequestPrompt,
} from './GitPanel.js'
import { swarmMemberCounts } from './swarmState.js'
import type { ScmStatus } from '../../workspace/gitScm.js'
import type { DesktopPanel } from './DesktopPanels.js'

interface GitRepoSummary { readonly branch: string | null; readonly added: number; readonly removed: number; readonly files: number }

const folderBase = (cwd: string): string => cwd.replaceAll('\\', '/').split('/').filter(Boolean).at(-1) || 'workspace'

function revealInFolderLabel(): string {
  if (typeof navigator === 'undefined') return 'Reveal in Finder'
  const ua = `${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`
  return /Win/i.test(ua) ? 'Show in Explorer' : /Mac/i.test(ua) ? 'Reveal in Finder' : 'Show in Files'
}

function SubMenu({
  open, onToggle, onDismiss, icon, iconClass = 't3-drow__ico', label, menuLabel, children,
}: {
  open: boolean; onToggle: () => void; onDismiss: () => void; icon: T3IconName
  iconClass?: string; label: string; menuLabel: string; children: ReactNode
}): ReactElement {
  return <div className="t3-drow-anchor" onBlur={e => { if (e.relatedTarget instanceof Node && !e.currentTarget.contains(e.relatedTarget)) onDismiss() }}>
    <button type="button" className="t3-drow" aria-haspopup="menu" aria-expanded={open} onClick={onToggle}>
      <T3Icon name={icon} size={14} className={iconClass} />
      <span className="t3-drow__label">{label}</span>
      <T3Icon name="chevronDown" size={12} className="t3-drow__chev" />
    </button>
    {open && <div className="t3-dsubmenu" role="menu" aria-label={menuLabel} onKeyDown={e => moveMenuFocus(e, e.currentTarget)}>{children}</div>}
  </div>
}

function NavRow({ icon, label, meta, chevron = true, onClick, title, selected, pressed }: {
  icon: T3IconName; label: string; meta?: ReactNode; chevron?: boolean; onClick: () => void
  title?: string; selected?: boolean; pressed?: boolean
}): ReactElement {
  return <button type="button" className={`t3-drow${selected ? ' is-selected' : ''}`}
    {...(pressed !== undefined ? { 'aria-pressed': pressed } : {})} {...(title !== undefined ? { title } : {})} onClick={onClick}>
    <T3Icon name={icon} size={14} className="t3-drow__ico" />
    <span className="t3-drow__label">{label}</span>
    {meta}
    {chevron && <T3Icon name="chevronRight" size={12} className="t3-drow__chev" />}
  </button>
}

export function ThreadDetailsCard({
  snap, mode = 'popover', onClose, onNavigate, onOpenTerminal,
}: {
  readonly snap: Snapshot; readonly mode?: 'inline' | 'popover'; readonly onClose: () => void
  readonly onNavigate: (panel: DesktopPanel, filePath?: string) => void; readonly onOpenTerminal: () => void
}): ReactElement {
  const cardRef = useRef<HTMLElement>(null), gitReqRef = useRef(0)
  const [repo, setRepo] = useState<GitRepoSummary | null>(null)
  const [creatingWorktree, setCreatingWorktree] = useState(false), [worktreeName, setWorktreeName] = useState('')
  const [openMenu, setOpenMenu] = useState<'open' | 'git' | null>(null)

  useEffect(() => {
    gitReqRef.current += 1; setRepo(null); setOpenMenu(null); setCreatingWorktree(false); setWorktreeName('')
  }, [snap.cwd, snap.sessionKey])

  const refreshGit = useCallback(async () => {
    if (!snap.cwd || snap.connection !== 'online') return
    const req = ++gitReqRef.current
    try {
      const result = await desktopCall(window.xerxes, snap.sessionKey, 'git.status', {})
      if (req !== gitReqRef.current) return
      const status = result.repository as ScmStatus | null | undefined
      if (status !== undefined) store.syncBranch(status?.branch ?? '')
      if (!status) { setRepo(null); return }
      const { staged, unstaged, untracked, conflicts } = status.counts
      setRepo({ branch: status.branch, added: status.lines?.added ?? 0, removed: status.lines?.removed ?? 0, files: staged + unstaged + untracked + conflicts })
    } catch { if (req === gitReqRef.current) setRepo(null) }
  }, [snap.cwd, snap.sessionKey, snap.connection])

  useEffect(() => { if (!snap.turnActive) void refreshGit() }, [refreshGit, snap.turnActive, snap.changes.length, snap.branch])
  useEffect(() => { const onFocus = (): void => { void refreshGit() }; window.addEventListener('focus', onFocus); return () => window.removeEventListener('focus', onFocus) }, [refreshGit])
  useEffect(() => { if (openMenu) cardRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]:not(:disabled)')?.focus() }, [openMenu])

  const hasGlobalModal = Boolean(snap.wsMenuOpen || snap.settingsOpen || snap.paletteOpen || snap.searchOpen || snap.taskModalOpen || snap.sessionMenu)
  useEffect(() => {
    if (mode === 'inline' && !creatingWorktree && openMenu === null) return
    const onKey = (e: KeyboardEvent): void => {
      if (e.key !== 'Escape' || hasGlobalModal) return
      e.preventDefault(); e.stopPropagation()
      if (creatingWorktree) { setCreatingWorktree(false); setWorktreeName(''); return }
      if (openMenu !== null) { cardRef.current?.querySelector<HTMLButtonElement>('[aria-haspopup="menu"][aria-expanded="true"]')?.focus(); setOpenMenu(null); return }
      if (mode !== 'inline') onClose()
    }
    const onPointer = (e: MouseEvent): void => {
      const t = e.target as HTMLElement | null
      if (!t || cardRef.current?.contains(t) || t.closest('[data-thread-details-toggle="true"]')) return
      if (openMenu !== null) setOpenMenu(null)
      if (mode !== 'inline') onClose()
    }
    document.addEventListener('keydown', onKey, true); document.addEventListener('mousedown', onPointer)
    return () => { document.removeEventListener('keydown', onKey, true); document.removeEventListener('mousedown', onPointer) }
  }, [mode, onClose, creatingWorktree, openMenu, hasGlobalModal])

  const projectName = folderBase(snap.cwd), isRemoteHost = Boolean(snap.storageScope?.startsWith('ssh:'))
  const hostLabel = snap.contextHost?.trim() || (isRemoteHost ? snap.storageScope!.slice(4) : localMachineLabel(true))
  const branchName = snap.branch || repo?.branch || ''
  const sessionAdds = snap.changes.reduce((s, f) => s + f.adds, 0), sessionDels = snap.changes.reduce((s, f) => s + f.dels, 0)
  const totalAdds = repo && (repo.added > 0 || repo.removed > 0) ? repo.added : sessionAdds
  const totalDels = repo && (repo.added > 0 || repo.removed > 0) ? repo.removed : sessionDels
  const changedCount = repo ? repo.files : snap.changes.length
  const fleet = activityFleetRows(snap.fleet, snap.blocks)
  const workingAgents = fleet.filter(r => agentState(r.status).priority < 2).length
  const workingMembers = snap.swarm?.active ? swarmMemberCounts(snap.swarm.members).working : 0
  const runningTerminals = snap.terminals.filter(r => r.running).length
  const goal = parseGoal(snap.goal)
  const todos = snap.todos ?? snap.plan?.items.map((item, idx) => ({ id: String(idx), content: item.text, status: item.done ? 'completed' : 'pending' })) ?? []
  const doneTodos = todos.filter(i => i.status === 'completed').length
  const canSubmit = snap.connection === 'online' && !snap.turnActive && !snap.submissionPending
  const isAntigravity = isAntigravityAcpSession(snap)
  const dismissMenu = (): void => { setOpenMenu(null); if (mode === 'popover') onClose() }
  const navigate = (panel: DesktopPanel, filePath?: string): void => { dismissMenu(); onNavigate(panel, filePath) }
  const submitWorktree = (): void => { const name = worktreeName.trim(); setCreatingWorktree(false); setWorktreeName(''); if (name) void store.createWorktree(name) }
  const chooseWorkspace = (): void => store.openWorkspaceMenu(isBlankTask(snap) ? 'new-thread' : 'switch')

  return (
    <aside ref={cardRef} className={`t3-details-card t3-details-card--${mode}`} data-thread-details-card="true" data-thread-details-mode={mode} aria-label="Thread details">
      <section className="t3-dsec">
        <div className="t3-drow t3-drow--host">
          <button type="button" className="t3-drow__main" title={`${hostLabel} · ${snap.cwd || 'No workspace'}`} onClick={chooseWorkspace}>
            <T3Icon name="monitor" size={14} className="t3-drow__ico" /><span className="t3-drow__label">{hostLabel}</span>
          </button>
          <button type="button" className="t3-drow__trailing" title={`Switch workspace (${projectName})`} aria-label="Switch workspace folder" onClick={chooseWorkspace}>
            <T3Icon name="folder" size={14} />
          </button>
        </div>
        <SubMenu open={openMenu === 'open'} onToggle={() => setOpenMenu(c => c === 'open' ? null : 'open')} onDismiss={() => setOpenMenu(null)}
          icon="codeEditor" iconClass="t3-drow__ico t3-drow__ico--accent" label="Open in Files" menuLabel="Open workspace">
          <button type="button" role="menuitem" onClick={() => navigate('files')}><T3Icon name="codeEditor" size={13} /><span>Files &amp; Editor</span></button>
          {!isRemoteHost && <button type="button" role="menuitem" onClick={() => { dismissMenu(); if (snap.cwd) void window.xerxes.fileAction?.('reveal', '.', snap.cwd) }}><T3Icon name="folder" size={13} /><span>{revealInFolderLabel()}</span></button>}
          <button type="button" role="menuitem" onClick={() => { dismissMenu(); onOpenTerminal() }}><T3Icon name="terminal" size={13} /><span>Open Terminal</span></button>
          <button type="button" role="menuitem" onClick={() => navigate('browser')}><T3Icon name="globe" size={13} /><span>Open Browser</span></button>
        </SubMenu>
        <button type="button" className="t3-drow" aria-expanded={creatingWorktree} onClick={() => setCreatingWorktree(v => !v)} title="Create an isolated git worktree next to this repository">
          <T3Icon name="plus" size={14} className="t3-drow__ico" /><span className="t3-drow__label">New worktree</span>
        </button>
        {creatingWorktree && <form className="t3-details-wt" onSubmit={e => { e.preventDefault(); submitWorktree() }}>
          <input type="text" autoFocus spellCheck={false} placeholder="Branch or worktree name" aria-label="New worktree name" value={worktreeName} onChange={e => setWorktreeName(e.target.value)} />
          <button type="button" className="t3-details-pill" onClick={() => { setCreatingWorktree(false); setWorktreeName('') }}>Cancel</button>
          <button type="submit" className="t3-details-pill t3-details-pill--primary" disabled={!worktreeName.trim()}>Create</button>
        </form>}
      </section>
      <section className="t3-dsec">
        {branchName ? <BranchPicker snap={snap} branch={branchName} className="t3-drow">
          <T3Icon name="gitBranch" size={14} className="t3-drow__ico" /><span className="t3-drow__label t3-drow__label--mono">{branchName}</span><T3Icon name="chevronDown" size={12} className="t3-drow__chev" />
        </BranchPicker> : <button type="button" className="t3-drow" title="Open Source Control" onClick={() => navigate('review')}>
          <T3Icon name="gitBranch" size={14} className="t3-drow__ico" /><span className="t3-drow__label t3-drow__label--mono">No branch</span><T3Icon name="chevronRight" size={12} className="t3-drow__chev" />
        </button>}
        <SubMenu open={openMenu === 'git'} onToggle={() => setOpenMenu(c => c === 'git' ? null : 'git')} onDismiss={() => setOpenMenu(null)}
          icon="gitCommitPush" label="Commit & push" menuLabel="Git actions">
          <button type="button" role="menuitem" disabled={!canSubmit} onClick={() => {
            dismissMenu()
            if (isAntigravity) { prefillComposerPrompt(ANTIGRAVITY_COMMIT_AND_PUSH_PROMPT); return }
            void store.submit(`Review the current git diff on branch ${branchName || 'current branch'}, stage the changes, write a concise conventional commit message, and commit and push.`, 'Commit & push')
          }}><T3Icon name="gitCommitPush" size={13} /><span>Commit &amp; push</span></button>
          <button type="button" role="menuitem" disabled={!canSubmit} onClick={() => {
            dismissMenu()
            if (isAntigravity) { prefillComposerPrompt(ANTIGRAVITY_PULL_REQUEST_PROMPT); return }
            void store.submit(pullRequestPrompt(branchName || null), 'Create a pull request')
          }}><T3Icon name="gitPr" size={13} /><span>Create PR</span></button>
          <button type="button" role="menuitem" onClick={() => navigate('review')}><T3Icon name="fileDiff" size={13} /><span>Open Source Control</span></button>
        </SubMenu>
        <NavRow icon="fileDiff" label="Changes" onClick={() => navigate('review')}
          title={changedCount > 0 ? `${changedCount} changed file${changedCount === 1 ? '' : 's'} · Open Diff` : 'Open Diff'}
          meta={(totalAdds > 0 || totalDels > 0) ? <span className="t3-drow__diff"><span className="add">+{totalAdds.toLocaleString()}</span><span className="del">-{totalDels.toLocaleString()}</span></span>
            : changedCount > 0 ? <span className="t3-drow__meta">{changedCount}</span> : repo ? <span className="t3-drow__meta">Clean</span> : null} />
      </section>
      <section className="t3-dsec">
        {(snap.swarm?.active || showsImmortalsForSession(snap)) && <NavRow icon="network" label="Immortals" meta={workingMembers > 0 && <span className="t3-drow__meta">{workingMembers} active</span>} onClick={() => navigate('swarm')} />}
        <NavRow icon="layers" label="Artifacts" onClick={() => navigate('docs')} />
        <NavRow icon="terminalSquare" label="Terminal" meta={runningTerminals > 0 && <span className="t3-drow__meta">{runningTerminals} running</span>} onClick={() => navigate('terminal')} />
        <NavRow icon="activity" label="Activity" meta={snap.turnActive && <span className="t3-drow__meta">Live</span>} onClick={() => navigate('activity')} />
        {fleet.length > 0 && <NavRow icon="bot" label="Subagents" chevron={false} meta={<span className="t3-drow__meta">{workingAgents > 0 ? `${workingAgents} working` : `${fleet.length}`}</span>} onClick={() => navigate('subagents')} />}
        {todos.length > 0 && <NavRow icon="checkCircle" label="Plan & to-dos" chevron={false} selected={snap.tab === 'plan'} pressed={snap.tab === 'plan'}
          title={snap.tab === 'plan' ? 'Back to conversation' : 'Open Plan & to-dos'} meta={<span className="t3-drow__meta">{doneTodos}/{todos.length}</span>}
          onClick={() => { if (mode === 'popover') onClose(); store.setTab(snap.tab === 'plan' ? 'activity' : 'plan') }} />}
        {goal && <NavRow icon="sparkles" label={goal.objective} chevron={false} title={goal.objective} meta={<span className="t3-drow__meta">{goal.phase}</span>} onClick={() => navigate('activity')} />}
      </section>
    </aside>
  )
}
