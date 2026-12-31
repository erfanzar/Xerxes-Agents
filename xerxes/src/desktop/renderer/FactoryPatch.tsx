// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactElement } from 'react'
import { DiffLines } from './DiffLines.js'
import { factoryFileLines, type FactoryFile } from './factoryView.js'
import { Icon } from './Icon.js'

const MAX_ROWS = 1500
const slash = (path: string): number => path.lastIndexOf('/') + 1
const fileName = (path: string): string => path.slice(slash(path))
const folder = (path: string): string => path.slice(0, slash(path))

export function FileCounts({ file }: { file: FactoryFile }): ReactElement | null {
  return file.additions + file.deletions > 0 ? <span className="factory-counts">
    {file.additions > 0 && <span data-success="true">+{file.additions}</span>}{file.deletions > 0 && <span data-success="false">−{file.deletions}</span>}
  </span> : null
}

/** One file of the patch. Anything the coloured view cannot show in full is shown as Git wrote it. */
export function FilePatch({ file }: { file: FactoryFile }): ReactElement {
  const lines = useMemo(() => factoryFileLines(file.patch), [file.patch])
  const [all, showAll] = useState(false)
  const shown = useMemo(() => lines && (all ? lines : lines.slice(0, MAX_ROWS)), [lines, all])
  if (!lines || !shown) return <pre className="factory-output" tabIndex={0} aria-label="Full patch">{file.patch}</pre>
  if (!lines.length) return <p className="factory-note factory-patch__empty">{file.status === 'new' ? 'New empty file' : file.status === 'deleted' ? 'Empty file deleted' : 'No text changes'}</p>
  const hidden = lines.length - shown.length
  return <>
    <pre className="change-review__source unified-diff" data-wrap="true" data-new={file.status === 'new' || undefined} tabIndex={0} aria-label={`Changes in ${file.path}`}>
      <DiffLines lines={shown} path={file.path} />
    </pre>
    {hidden > 0 && <button type="button" className="factory-patch__more" onClick={() => showAll(true)}>Show the other {hidden.toLocaleString('en-US')} lines</button>}
  </>
}

/** The whole patch, one file at a time: a list grouped by folder beside the file being read. */
export function PatchReview({ files, seen, onSeen }: { files: readonly FactoryFile[]; seen: ReadonlySet<string>; onSeen: (path: string) => void }): ReactElement {
  const groups = useMemo(() => {
    const byFolder = new Map<string, FactoryFile[]>()
    for (const file of files) byFolder.set(folder(file.path), [...byFolder.get(folder(file.path)) ?? [], file])
    return [...byFolder]
  }, [files])
  const order = useMemo(() => groups.flatMap(([, list]) => list), [groups])
  const [picked, pick] = useState(order[0]!.path)
  const index = Math.max(0, order.findIndex(file => file.path === picked)), file = order[index]!, next = order[index + 1]
  const list = useRef<HTMLElement>(null), code = useRef<HTMLDivElement>(null)
  const open = (target: FactoryFile | undefined, focus = false): void => {
    if (!target) return
    pick(target.path)
    onSeen(target.path)
    if (code.current) code.current.scrollTop = 0
    const row = list.current?.querySelectorAll('button')[order.indexOf(target)]
    row?.scrollIntoView({ block: 'nearest' })
    if (focus) row?.focus()
  }
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    open(order[index + (event.key === 'ArrowDown' ? 1 : -1)], true)
  }
  // As tall as the longest file or the list needs, so moving between files never moves the buttons below.
  const rows = useMemo(() => Math.max(files.length + groups.length * 1.6, ...files.map(row => row.patch.split('\n').length)), [files, groups])
  return <div className="factory-patch" data-single={order.length === 1 || undefined} style={{ '--patch-rows': Math.ceil(rows) } as CSSProperties}>
    {order.length > 1 && <nav ref={list} className="factory-patch__files" aria-label="Changed files" onKeyDown={onKeyDown}>
      {groups.map(([dir, group]) => <div key={dir}>
        {dir && <h4 title={dir}><bdi>{dir.slice(0, -1)}</bdi></h4>}
        <ul>{group.map(row => <li key={row.path}>
          <button type="button" title={row.path} aria-current={row === file || undefined} data-seen={seen.has(row.path) || undefined} onClick={() => open(row)}>
            <span>{fileName(row.path)}</span><FileCounts file={row} />
          </button>
        </li>)}</ul>
      </div>)}
    </nav>}
    <section className="factory-patch__file" aria-label={file.path}>
      <header>
        <span className="factory-path" title={file.path}><span className="factory-dir">{folder(file.path)}</span><span className="factory-name">{fileName(file.path)}</span></span>
        {file.status !== 'changed' && <span className="factory-patch__state">{file.status === 'new' ? 'New' : 'Deleted'}</span>}
        <FileCounts file={file} />
        {order.length > 1 && <span className="factory-patch__step">
          <button type="button" className="factory-quiet" aria-label="Previous file" title="Previous file" disabled={index === 0} onClick={() => open(order[index - 1])}><Icon name="chevron" size={12} /></button>
          <span>{index + 1} of {order.length}</span>
          <button type="button" className="factory-quiet" aria-label="Next file" title="Next file" disabled={!next} onClick={() => open(next)}><Icon name="chevron" size={12} /></button>
        </span>}
      </header>
      <div ref={code} className="factory-patch__code">
        <FilePatch key={file.path} file={file} />
        {next && <button type="button" className="factory-patch__more" onClick={() => open(next)}>Next: {fileName(next.path)}</button>}
      </div>
    </section>
  </div>
}
