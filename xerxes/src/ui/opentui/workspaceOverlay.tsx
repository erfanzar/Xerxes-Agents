// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { parseUnifiedDiff } from '../lib/gitDiff.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { applyWorkspaceReview, checkWorkspaceApply, inspectWorkspace, listWorkspaces, type WorkspaceApplyCheck, type WorkspaceRecord, type WorkspaceReview } from '../lib/workspaces.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { DiffRow } from './diffPanel.js'
import { consumeKey, SplitPane, StatusMessage, stepIndex } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { WorkspaceRecovery } from './workspaceRecovery.js'

const INIT = { msg: '', checking: false, checked: null as WorkspaceApplyCheck | null, confirming: false }
export function WorkspaceOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway(), size = overlayPanelSize(useTerminalDimensions(), { maxWidth: 220, minWidth: 32 })
  const [list, setList] = useState<{ rows: WorkspaceRecord[]; next?: string; loading: boolean; error: string }>({ rows: [], loading: true, error: '' })
  const [detail, setDetail] = useState<{ review: WorkspaceReview | null; error: string }>({ review: null, error: '' })
  const [nav, setNav] = useState<{ pages: Array<string | undefined>; cursor?: string }>({ pages: [] })
  const [selected, setSelected] = useState(''), [refresh, setRefresh] = useState(0), [focusDiff, setFocusDiff] = useState(false), [recovery, setRecovery] = useState(false), [apply, setApply] = useState(INIT)
  const applying = useRef(false), checkEpoch = useRef(0), scroll = useRef<ScrollBoxRenderable | null>(null), diffScroll = useRef<ScrollBoxRenderable | null>(null)
  useEffect(() => {
    let cur = true
    if (!gateway) { setList({ rows: [], loading: false, error: 'Workspace review requires a connected daemon.' }); return }
    setList(s => ({ ...s, loading: true, error: '' }))
    void listWorkspaces(gateway.rpc, nav.cursor).then(p => { if (!cur) return; setList({ rows: p.records, ...(p.next === undefined ? {} : { next: p.next }), loading: false, error: '' }); setSelected(id => (p.records.some(r => r.id === id) ? id : p.records[0]?.id ?? '')) })
      .catch(e => { if (cur) { setList({ rows: [], loading: false, error: String(e) }); setSelected('') } })
    return () => { cur = false }
  }, [gateway, nav.cursor, refresh])
  useEffect(() => {
    let cur = true; checkEpoch.current++; setApply(INIT); setDetail({ review: null, error: '' }); scroll.current?.scrollTo(0)
    if (selected && gateway) void inspectWorkspace(gateway.rpc, selected).then(r => { if (cur) setDetail({ review: r, error: '' }) }).catch(e => { if (cur) setDetail({ review: null, error: String(e) }) })
    return () => { cur = false; checkEpoch.current++ }
  }, [gateway, selected, refresh])
  const runApply = (isApply: boolean) => {
    const rev = detail.review
    if (!gateway || !rev || applying.current || (isApply ? !apply.checked?.destinationState || !apply.confirming : apply.checking || apply.confirming)) return
    const epoch = ++checkEpoch.current
    if (isApply) { applying.current = true; setApply(s => ({ ...s, confirming: false, checking: true, msg: 'Applying reviewed changes…' })) } else { setApply({ ...INIT, checking: true }); scroll.current?.scrollTo(0) }
    const req = isApply ? applyWorkspaceReview(gateway.rpc, rev, apply.checked!).then(msg => ({ msg, checked: null })) : checkWorkspaceApply(gateway.rpc, rev).then(c => ({ msg: c.message, checked: c }))
    void req.then(r => { if (epoch === checkEpoch.current) setApply(s => ({ ...s, ...r })) }).catch(e => { if (epoch === checkEpoch.current) setApply(s => ({ ...s, msg: String(e) })) })
      .finally(() => { if (isApply) applying.current = false; if (epoch === checkEpoch.current) setApply(s => ({ ...s, checking: false, ...(isApply ? { checked: null } : {}) })) })
  }
  useKeyboard(key => {
    const n = key.name, paging = isPageUpKey(key) || isPageDownKey(key)
    if (recovery || key.eventType === 'release' || (!isAcceptKey(key) && !paging && !['escape', 'up', 'down', 'left', 'right', 'tab', 'home', 'end', 'c', 'r', 'n', 'p', 'a', 'y', 'i'].includes(n))) return
    consumeKey(key); if (applying.current) return
    if (apply.confirming) { if (n === 'y') runApply(true); else if (n === 'escape' || n === 'n') setApply(s => ({ ...s, confirming: false })); return }
    if (n === 'i') setRecovery(true)
    else if (n === 'a' && apply.checked?.destinationState) { setApply(s => ({ ...s, confirming: true })); scroll.current?.scrollTo(0) }
    else if (n === 'escape') patchOverlayState({ workspaces: false })
    else if (n === 'tab' || isAcceptKey(key)) setFocusDiff(v => !v)
    else if (n === 'c') runApply(false)
    else if (n === 'r') setRefresh(v => v + 1)
    else if (n === 'n' && list.next && !list.loading) setNav(p => ({ pages: [...p.pages, p.cursor], ...(list.next === undefined ? {} : { cursor: list.next }) }))
    else if (n === 'p' && nav.pages.length && !list.loading) setNav(p => ({ pages: p.pages.slice(0, -1), ...(p.pages.at(-1) === undefined ? {} : { cursor: p.pages.at(-1) }) }))
    else if (n === 'up' || n === 'down') { const d = n === 'down' ? 1 : -1; if (focusDiff) scroll.current?.scrollBy(d); else setSelected(id => list.rows[stepIndex(list.rows.findIndex(r => r.id === id), d, list.rows.length)]?.id ?? '') }
    else if (n === 'home' || n === 'end') scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else if (n === 'left' || n === 'right') diffScroll.current?.scrollBy({ x: n === 'right' ? 12 : -12, y: 0 })
    else if (paging) scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 9))
  })
  const rev = detail.review, parsed = useMemo(() => parseUnifiedDiff(rev?.diff ?? ''), [rev?.diff])
  if (recovery) return <WorkspaceRecovery close={() => { setRecovery(false); setRefresh(v => v + 1) }} height={size.height} t={t} width={size.width} />
  const wide = size.width >= 100, listHeight = wide ? size.height - 7 : Math.max(2, Math.floor((size.height - 7) / 4)), count = Math.max(1, Math.floor(listHeight / 2)), start = Math.max(0, list.rows.findIndex(r => r.id === selected) - count + 1)
  const codeWidth = Math.max(1, size.width - (wide ? 46 : 8), ...parsed.lines.map(l => Bun.stringWidth(l.text) + 18))
  const hints: KeyboardHint[] = [{ key: '↑/↓', label: focusDiff ? 'scroll' : 'select' }, { key: 'Tab', label: focusDiff ? 'list' : 'diff' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'R', label: 'refresh' }, { key: 'N/P', label: 'pages' }, { key: 'Esc', label: 'close' }]
  return (
    <FullScreenCanvasShell {...(apply.confirming ? {} : { keyboardHints: hints })} subtitle="Review isolated changes before bringing them into your project." t={t} title={<>Agent workspaces · Page {nav.pages.length + 1}</>}>
      <Box onMouseDown={() => { if (!applying.current && !apply.confirming) setRecovery(true) }}><Text color={t.ds.secondary}>Review changes · I recovery</Text></Box>
      <StatusMessage t={t} text={apply.msg || list.error} tone="warn" />
      {apply.confirming ? <Box flexDirection="column" flexShrink={0}><Text color={t.color.warn} wrap="wrap">Apply to {apply.checked?.destination}? Files will change. Index and agent workspace stay intact.</Text><Box><Box onMouseDown={() => runApply(true)}><Text color={t.color.accent}>Y confirm</Text></Box><Text color={t.ds.secondary}> · </Text><Box onMouseDown={() => setApply(s => ({ ...s, confirming: false }))}><Text color={t.ds.secondary}>Esc back</Text></Box></Box></Box> : null}
      {!list.rows.length ? <DialogEmpty description="Isolated agent changes will be collected here." symbol="▱" t={t} title={list.loading ? 'Loading workspaces…' : 'No retained workspaces.'} /> : (
        <SplitPane left={list.rows.slice(start, start + count).map(row => <Box flexDirection="column" flexShrink={0} key={row.id} onMouseDown={() => { if (!applying.current && !apply.confirming) { setSelected(row.id); setFocusDiff(false) } }}><Text bold={row.id === selected} color={row.error ? t.color.warn : row.id === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{row.id === selected ? '> ' : '  '}{row.taskId}</Text><Text color={t.ds.secondary} wrap="truncate-end">  {row.error ? 'Unavailable · inspect error' : row.id}</Text></Box>)} leftHeight={listHeight} leftWidth={38} right={<scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} scrollX={false} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, minWidth: 0 }}><StatusMessage t={t} text={detail.error} tone="warn" />{rev ? <Box flexDirection="column" flexShrink={0} width="100%"><Text bold color={t.color.text} wrap="wrap">{rev.taskId}</Text>{rev.setup ? <Text color={t.ds.secondary} wrap="wrap">Workspace setup · {rev.setup}</Text> : null}{rev.reviewId && !apply.confirming ? <Box onMouseDown={() => runApply(false)}><Text color={t.color.accent}>{apply.checking ? 'Checking integration…' : 'C · Check apply (no files changed)'}</Text></Box> : null}{apply.checked?.destinationState && !apply.checking && !apply.confirming ? <Box onMouseDown={() => setApply(s => ({ ...s, confirming: true }))}><Text color={t.color.accent}>A · Apply reviewed changes</Text></Box> : null}<Text color={t.ds.secondary} wrap="wrap">{`${rev.path}\nBase ${rev.base.slice(0, 12)} · HEAD ${rev.head.slice(0, 12)}${rev.snapshotTree ? ' · captured working files' : ''}\n${rev.status || 'Clean checkout'}`}</Text><Text color={t.color.accent}>{parsed.files} files · +{parsed.insertions} −{parsed.deletions}</Text>{parsed.truncated ? <Text color={t.color.warn} wrap="wrap">Diff display truncated; this is not the complete change.</Text> : null}<scrollbox flexShrink={0} ref={diffScroll} scrollX scrollY={false} width="100%"><Box flexDirection="column" width={codeWidth}>{parsed.lines.map((l, i) => <DiffRow key={i} line={l} t={t} />)}</Box></scrollbox>{!rev.diff ? <Text color={t.ds.secondary}>No changes from starting state.</Text> : null}</Box> : selected && !detail.error ? <Text color={t.ds.secondary}>Loading review…</Text> : null}</scrollbox>} t={t} wide={wide} />
      )}
    </FullScreenCanvasShell>
  )
}
