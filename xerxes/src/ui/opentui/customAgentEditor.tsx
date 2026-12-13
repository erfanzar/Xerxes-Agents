// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable, TextareaRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { SelectableRow, SplitPane, StatusMessage, consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { useDiscardGuard } from './settingsFormLayout.js'
type Row = { id: string; description: string; error?: string }
type Draft = { id: string; content: string; revision: string | null }
const NEW_TEMPLATE = '---\nname: new-agent\ndescription: Describe when to delegate to this specialist.\n---\nYou are a specialist. Describe your instructions here.\n'
const BROWSE_HINTS: readonly KeyboardHint[] = [{ key: '↑/↓', label: 'select' }, { key: 'Enter', label: 'edit' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'close' }]
const DRAFT_HINTS: readonly KeyboardHint[] = [{ key: 'Ctrl+S', label: 'save' }, { key: 'Esc', label: 'back' }]
const GEN_HINTS: readonly KeyboardHint[] = [{ key: 'Ctrl+G', label: 'generate' }, { key: 'Esc', label: 'back' }]
export function CustomAgentEditor({ t, onClose }: { t: Theme; onClose: () => void }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions(), size = overlayPanelSize(terminal, { maxWidth: 120, minWidth: 32, maxHeight: 34 })
  const [rows, setRows] = useState<Row[]>([]), [selected, setSelected] = useState(0), [draft, setDraft] = useState<Draft | null>(null), [generating, setGenerating] = useState(false)
  const [description, setDescription] = useState(''), [loading, setLoading] = useState(true), [refresh, setRefresh] = useState(0), [error, setError] = useState(''), [busy, setBusy] = useState(false)
  const input = useRef<TextareaRenderable | null>(null), details = useRef<ScrollBoxRenderable | null>(null), alive = useAliveRef(), discard = useDiscardGuard()
  useEffect(() => {
    let cur = true; if (!gateway) { setError('Connect to a daemon to edit agents.'); setLoading(false); return }; setLoading(true)
    void gateway.rpc('agentPreset.projectList', {}).then(r => {
      if (!cur) return; if (!r?.ok || !Array.isArray(r.agents)) throw new Error(String(r?.error || 'Could not load agents'))
      const agents = r.agents.map((v: unknown): Row => { if (!v || typeof v !== 'object' || !('id' in v) || typeof v.id !== 'string' || !('description' in v) || typeof v.description !== 'string') throw new Error('Invalid custom agent record'); return { id: v.id, description: v.description, ...('error' in v && typeof v.error === 'string' ? { error: v.error } : {}) } })
      setRows(agents); setSelected(v => Math.min(v, Math.max(0, agents.length - 1)))
    }).catch(e => { if (cur) setError(String(e)) }).finally(() => { if (cur) setLoading(false) })
    return () => { cur = false }
  }, [gateway, refresh])
  useEffect(() => { if (draft) input.current?.setText(draft.content) }, [draft?.id])
  useEffect(() => { details.current?.scrollTo(0) }, [selected])
  const runOp = async (fn: () => Promise<void>) => { setBusy(true); setError(''); try { await fn() } catch (e) { if (alive.current) setError(String(e)) } finally { if (alive.current) setBusy(false) } }
  const edit = () => gateway && rows[selected] ? runOp(async () => {
    const r = await gateway.rpc('agentPreset.projectRead', { id: rows[selected]!.id })
    if (!r?.ok || typeof r.content !== 'string' || typeof r.revision !== 'string') throw new Error(String(r?.error || 'Could not read agent'))
    if (alive.current) setDraft({ id: rows[selected]!.id, content: r.content, revision: r.revision })
  }) : undefined
  const save = () => gateway && draft ? runOp(async () => {
    const r = await gateway.rpc('agentPreset.projectWrite', { id: draft.revision === null ? '' : draft.id, content: input.current?.plainText ?? draft.content, revision: draft.revision })
    if (!r?.ok) throw new Error(String(r?.error || 'Could not save agent'))
    if (alive.current) { setDraft(null); setRefresh(v => v + 1) }
  }) : undefined
  const beginNew = () => { if (!busy) { setError(''); setDraft({ id: 'new-agent', revision: null, content: NEW_TEMPLATE }) } }
  const beginGenerate = () => { if (!busy) { setError(''); setGenerating(true) } }
  const generate = async () => {
    if (!gateway || busy) return; const text = input.current?.plainText ?? description; setDescription(text)
    if (!text.trim()) { setError('Describe the specialist you want to create.'); return }
    await runOp(async () => {
      const r = await gateway.rpc('agentPreset.projectGenerate', { description: text })
      if (!r?.ok || typeof r.id !== 'string' || typeof r.content !== 'string') throw new Error(String(r?.error || 'Could not generate agent'))
      if (alive.current) { setGenerating(false); setDraft({ id: r.id, content: r.content, revision: null }) }
    })
  }
  useKeyboard(k => {
    if (k.eventType === 'release' || discard.handles(k)) return
    if (k.name === 'escape') { consumeKey(k); if (!busy) { const text = input.current?.plainText; discard.request(generating ? Boolean(text || description) : !!draft && (draft.revision === null || (text ?? draft.content) !== draft.content), () => { setError(''); if (generating) { setDescription(''); setGenerating(false) } else if (draft) setDraft(null); else onClose() }) }; return }
    if (generating) { if (k.ctrl && k.name === 'g') { consumeKey(k); void generate() }; return }
    if (draft) { if (k.ctrl && k.name === 's') { consumeKey(k); if (!busy) void save() }; return }
    const paging = isPageUpKey(k) || isPageDownKey(k)
    if (!paging && !isAcceptKey(k) && !['g', 'n', 'up', 'down'].includes(k.name)) return; consumeKey(k); if (busy) return
    if (paging) details.current?.scrollBy(isPageUpKey(k) ? -5 : 5)
    else if (k.name === 'up' || k.name === 'down') setSelected(v => stepIndex(v, k.name === 'up' ? -1 : 1, rows.length))
    else if (isAcceptKey(k)) void edit(); else if (k.name === 'g') beginGenerate(); else beginNew()
  })
  const wide = size.width >= 80, count = Math.max(1, size.height - (wide ? 12 : 18)), start = Math.max(0, selected - count + 1), active = rows[selected], footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const footer = discard.prompt ? <Text color={t.color.warn} wrap="wrap">{discard.prompt}</Text> : busy ? <Text color={t.color.accent}>{generating ? 'Generating draft with your current model…' : 'Saving / loading…'}</Text> : generating ? <KeyboardFooter hints={GEN_HINTS} padX={0} t={t} width={footerWidth} /> : draft ? undefined : <Box flexDirection="column" width="100%"><Box flexDirection="row" gap={2}><Box onMouseDown={beginGenerate}><Text bold color={t.color.accent}>G Generate</Text></Box><Box onMouseDown={beginNew}><Text color={t.color.text}>N New blank</Text></Box></Box><KeyboardFooter hints={BROWSE_HINTS} padX={0} t={t} width={footerWidth} /></Box>
  return (
    <FullScreenCanvasShell {...(footer ? { footer } : { keyboardHints: DRAFT_HINTS })} subtitle={generating ? 'Describe the job. Your current model writes the first draft.' : draft ? 'Review the instructions before saving.' : `${rows.length} specialists · this project`} t={t} title={generating ? 'Generate a specialist' : draft ? `Edit agent · ${draft.id}` : 'Custom agents'}>
      <StatusMessage t={t} text={error} tone="warn" />
      {generating ? <Box flexDirection="column" flexGrow={1} minHeight={0}><Text color={t.color.accent}>WHAT SHOULD THIS AGENT DO?</Text><Text color={t.ds.secondary} wrap="wrap">Example: A JAX reviewer who finds sharding mistakes, checks shapes, and proposes focused regression tests.</Text><textarea flexGrow={1} focused={!busy} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} initialValue={description} key="description" minHeight={1} ref={input} /><Text color={t.ds.secondary} wrap="wrap">Generated instructions open for review. Files are saved only with Ctrl+S.</Text></Box>
        : draft ? <textarea flexGrow={1} focused={!busy} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} initialValue={draft.content} key={draft.id} minHeight={1} ref={input} />
        : loading ? <Box flexGrow={1}><Text color={t.ds.secondary}>Loading specialists…</Text></Box>
        : rows.length ? <SplitPane left={<><Text color={t.ds.secondary}>SPECIALISTS · {selected + 1}/{rows.length}</Text>{rows.slice(start, start + count).map((r, i) => <SelectableRow key={r.id} label={`${r.id}${r.error ? ' !' : ''}`} onClick={() => setSelected(start + i)} padX={0} selected={start + i === selected} t={t} />)}</>} leftHeight={Math.min(count, rows.length) + 1} leftWidth={34} right={<><Text bold color={t.color.accent}>{active?.id}</Text><scrollbox flexGrow={1} minHeight={1} ref={details}><Text color={t.ds.secondary}>WHEN TO DELEGATE</Text><Text color={active?.error ? t.color.warn : t.color.text} wrap="wrap">{active?.error || active?.description || 'No description yet. Press Enter to add one.'}</Text><Text color={t.ds.secondary} wrap="wrap">{`\n.xerxes/agents/${active?.id}.md`}</Text></scrollbox></>} t={t} wide={wide} />
        : <DialogEmpty action="Press N to create one." description="Give a specialist a role, instructions and tools." onAction={beginNew} symbol="○" t={t} title={error ? 'Could not load agents.' : 'No custom agents.'} />}
    </FullScreenCanvasShell>
  )
}
