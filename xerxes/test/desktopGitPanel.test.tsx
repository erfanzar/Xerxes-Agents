// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { ChangesSplit, describePatch, FileDiff, FileSource, primaryAction, pullRequestPrompt, reconcilePreview, reviewPrompt, reviewSplit, scmSelectionKey, statusLabel, statusLetter } from '../src/desktop/renderer/GitPanel.js'
import { parseUnifiedDiff } from '../src/workspace/gitDiff.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const RENDERER_DIR = join(import.meta.dir, '../src/desktop/renderer')

test('the review request covers every uncommitted change, names how to read it, and forbids edits', () => {
  const prompt = reviewPrompt({ branch: 'feature/login', hasHead: true })
  expectMarkupContainsAll(prompt, ['all uncommitted changes on branch `feature/login` — staged, unstaged and new files alike', '`git diff HEAD`', 'git ls-files --others --exclude-standard', 'file:line', 'Do not modify any files.', 'Respect .gitignore'])
  expect(prompt).not.toContain('ignoring anything in .gitignore')
  expect(prompt).not.toContain('--cached')
  expect(reviewPrompt({ branch: 'main', hasHead: false })).toContain('there is no commit yet')
})

test('status badges read like the editor: untracked is U, conflicts are !', () => {
  expect(statusLetter({ path: 'a', status: '?' }, 'untracked')).toBe('U')
  expect(statusLetter({ path: 'a', status: 'M' }, 'conflicts')).toBe('!')
  expect(statusLetter({ path: 'a', status: 'R', origPath: 'b' }, 'staged')).toBe('R')
  expect(statusLabel({ path: 'a', status: 'D' }, 'unstaged')).toBe('Deleted')
  expect(statusLabel({ path: 'a', status: 'U' }, 'conflicts')).toBe('Merge conflict')
})

test('the main button commits only staged files when staged > 0, else commits all, and follows push/pull/sync/publish when clean', () => {
  const repo = { upstream: 'origin/main', ahead: 0, behind: 0, branch: 'main', hasHead: true, detached: false }
  expect(primaryAction({ ...repo, ahead: 1 }, 3)).toMatchObject({ kind: 'commit', label: 'Commit all', stagedOnly: false })
  expect(primaryAction({ ...repo, counts: { staged: 0 } }, 3)).toMatchObject({ kind: 'commit', label: 'Commit all', stagedOnly: false })
  expect(primaryAction({ ...repo, counts: { staged: 2 } }, 5)).toMatchObject({ kind: 'commit', label: 'Commit staged (2)', stagedOnly: true })
  expect(primaryAction({ ...repo, ahead: 1 }, 0)).toMatchObject({ kind: 'push', label: 'Push 1', title: 'Push 1 commit to origin/main' })
  expect(primaryAction({ ...repo, behind: 2 }, 0)).toMatchObject({ kind: 'pull', label: 'Pull 2' })
  expect(primaryAction({ ...repo, ahead: 1, behind: 2 }, 0)).toMatchObject({ kind: 'sync', label: 'Sync ↓2 ↑1' })
  expect(primaryAction({ ...repo, upstream: null }, 0)).toMatchObject({ kind: 'publish', label: 'Publish branch' })
  expect(primaryAction(repo, 0)).toMatchObject({ kind: 'commit', title: 'Nothing to commit' })
  expect(primaryAction({ ...repo, ahead: 3, detached: true, branch: null }, 0).kind).toBe('commit')
  expect(primaryAction({ ...repo, upstream: null, hasHead: false }, 0).kind).toBe('commit')
})

test('Create PR asks the agent to commit, branch off the default branch, push and open a non-draft PR', () => {
  expectMarkupContainsAll(pullRequestPrompt('main'), ['current branch `main`', 'gh auth status', 'default branch, create a new branch', 'Never force-push', 'gh pr create', 'not a draft'])
  expect(pullRequestPrompt(null)).not.toContain('(current branch')
})

test('a large review runs as a find-then-verify workflow unless agents are off', () => {
  expectMarkupContainsAll(reviewPrompt({ branch: 'vnext', hasHead: true }), ['git diff HEAD --stat', 'Small change (a handful of files): review it yourself', 'run the review as a Workflow', 'not turned off for this conversation', 'Phase "Verify"', 'how many survived verification'])
})

test('a pull request describes the change in sections and reports the checks it ran', () => {
  expectMarkupContainsAll(pullRequestPrompt('feature/x'), ['**Summary**', '**Changes**', '**Behaviour changes**', '**How it was tested**', '**Risks and rollback**', '**Follow-ups**', "Run the project's own checks", 'summarize it with a Workflow', 'only claim what you verified'])
})

test('scmSelectionKey distinguishes paths, staging groups and commits so FileDiff resets scroll across switches', () => {
  expect(scmSelectionKey(null)).toBe('')
  const unstaged = scmSelectionKey({ path: 'a.py', group: 'unstaged' })
  const keys = [unstaged, scmSelectionKey({ path: 'a.py', group: 'staged' }), scmSelectionKey({ path: 'b.py', group: 'unstaged' }), scmSelectionKey({ path: 'a.py', group: 'commit', commit: { hash: '1111111', short: '1111111' } }), scmSelectionKey({ path: 'a.py', group: 'commit', commit: { hash: '2222222', short: '2222222' } })]
  expect(new Set(keys).size).toBe(5)
  expect(scmSelectionKey({ path: 'a.py', group: 'unstaged' })).toBe(unstaged)
})

test('complete additions have a single numbered source view without losing the raw patch', () => {
  const { lines } = parseUnifiedDiff(['diff --git a/SKILL.md b/SKILL.md', 'new file mode 100644', 'index 0000000..1d2534e', '--- /dev/null', '+++ b/SKILL.md', '@@ -0,0 +1,5 @@', '+# Overview', '+', '+++literal', '+\tindented', '+<b>plain text</b>'].join('\n'))
  const view = describePatch(lines, false)
  expect(view.source).toEqual(['# Overview', '', '++literal', '\tindented', '<b>plain text</b>'])
  expect(view.added).toBe(5)
  expect(view.deleted).toBe(0)
  expect(view.patch.some(l => l.text === '+++literal')).toBe(true)
  const html = renderToStaticMarkup(createElement(FileSource, { path: 'SKILL.md', rows: view.source ?? [] }))
  expect(html.match(/class="diff-gutter"/g)).toHaveLength(5)
  expect(html).not.toContain('new file mode')
  expect(html).not.toContain('<b>plain text</b>')
  expect(describePatch(lines, true).source).toBeNull()
  expect(describePatch(lines.filter(l => l.newLine !== 2), false).source).toBeNull()
})

test('partial, existing, deleted and binary files keep their diff and count only changed lines', () => {
  const parsed = (body: string) => describePatch(parseUnifiedDiff(body).lines, false)
  expect(parsed('@@ -1,0 +2 @@\n+more')).toMatchObject({ added: 1, deleted: 0, source: null })
  expect(parsed('@@ -1,2 +1,2 @@\n context\n-old\n+new')).toMatchObject({ added: 1, deleted: 1, source: null })
  expect(parsed('deleted file mode 100644\n@@ -1 +0,0 @@\n-removed')).toMatchObject({ added: 0, deleted: 1, source: null })
  const binary = parsed('new file mode 100644\nBinary files /dev/null and b/logo.png differ')
  expect(binary.source).toBeNull()
  expect(binary.patch.at(-1)?.text).toContain('Binary files')
})

test('a refresh never opens a file unless one is requested, even with conflicts or staged files', () => {
  const file = { path: 'src/ui.ts', status: 'M' } as const, repo = { staged: [file], unstaged: [file], conflicts: [{ path: 'other.ts', status: 'U' } as const], untracked: [] }
  expect(reconcilePreview(repo, null)).toBeNull()
  expect(reconcilePreview(repo, null, 'missing')).toBeNull()
  const linked = reconcilePreview(repo, null, file.path)
  expect(linked).toEqual({ path: file.path, group: 'unstaged' })
  const staged = { path: file.path, group: 'staged' } as const
  expect(reconcilePreview(repo, staged)).toBe(staged)
  expect(reconcilePreview({ ...repo, unstaged: [] }, linked)).toEqual(staged)
  expect(reconcilePreview({ ...repo, staged: [], unstaged: [] }, linked)).toBeNull()
  const historic = { path: 'removed', group: 'commit', commit: { hash: 'abc', short: 'abc' } } as const
  expect(reconcilePreview(repo, historic)).toBe(historic)
})

test('the split keeps both sides readable and restores the preferred position when room returns', () => {
  for (const [w, p, exp] of [[1200, null, 332], [1200, 467, 467], [700, 467, 379], [1200, 100, 264], [1200, NaN, 332]] as const) expect(reviewSplit(w, p).value).toBe(exp)
  expect(reviewSplit(280, 400).max).toBe(reviewSplit(280, 400).min)
})

test('closing a preview removes the file and resize handle while keeping the list', () => {
  const children = createElement('div', null, 'Changed files'), onClose = () => {}
  const closed = renderToStaticMarkup(createElement(ChangesSplit, { children, preview: null, onClose }))
  expect(closed).toContain('Changed files')
  expect(closed).not.toContain('separator')
  expect(closed).not.toContain('scm--reading')
  expectMarkupContainsAll(renderToStaticMarkup(createElement(ChangesSplit, { children, preview: createElement('section', null, 'File contents'), onClose })), ['Changed files', 'File contents', 'aria-label="Resize file preview"', 'role="separator"'])
})

test('FileDiff renders full-width state messages and resets horizontal/vertical scroll on file change', () => {
  const html = renderToStaticMarkup(createElement(FileDiff, { scm: { call: async () => ({ lines: [] }) }, onClose: () => {}, selection: { path: 'libs/easydel/modeling_qwen3_next.py', group: 'unstaged' }, repo: { staged: [], unstaged: [], counts: { staged: 0, unstaged: 1, untracked: 0, conflicts: 0 } } }))
  expectMarkupContainsAll(html, ['libs/easydel/modeling_qwen3_next.py', 'Working tree', 'aria-label="Close file preview"', 'aria-keyshortcuts="Escape"', 'class="change-review__state studio-muted"'])
  expectMarkupContainsAll(readFileSync(join(RENDERER_DIR, 'GitPanel.tsx'), 'utf8'), ['el.scrollTop = 0', 'el.scrollLeft = 0'])
})

test('diff viewer stretches highlighted rows across horizontal overflow, keeps gutters sticky, and strips card borders in SCM', () => {
  const [atelier, layout, vibes] = ['atelier.css', 'layout.css', 'vibes.css'].map(f => readFileSync(join(RENDERER_DIR, f), 'utf8'))
  expect(atelier!).toMatch(/\.atelier \.change-review__source\{[^}]*display:grid;grid-template-columns:minmax\(max-content,1fr\);align-content:start/)
  expect(atelier!).toMatch(/\.diff-gutter\{[^}]*position:sticky;left:0/)
  expect(atelier!).toMatch(/\.diff-gutter\+\.diff-gutter\{left:var\(--diff-gutter-w\)\}/)
  expectMarkupContainsAll(atelier!, ['.studio-diff-add>.diff-gutter{background-image:linear-gradient(var(--x-diff-add),var(--x-diff-add))}', '.studio-diff-del>.diff-gutter{background-image:linear-gradient(var(--x-diff-del),var(--x-diff-del))}'])
  expect(layout!).toContain('.scm__diff>pre.change-review__source{border:0;border-radius:0;')
  expect(vibes!).toContain('.scm__diff>pre.change-review__source{--diff-bg:var(--x-screen);background:var(--diff-bg);border:0;border-radius:0}')
  expect(atelier!).toMatch(/\.atelier \.filetool__code pre\{[^}]*display:grid;grid-template-columns:minmax\(max-content,1fr\)/)
  expect(layout!).toMatch(/\.atelier \.filetool__code pre\{[^}]*display:grid;grid-template-columns:minmax\(max-content,1fr\)/)
})
