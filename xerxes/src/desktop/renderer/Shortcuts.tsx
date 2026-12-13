// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import { useDialogFocus } from './dialogFocus.js'
import { Icon } from './Icon.js'
import { isMacPlatform } from './runModeView.js'

const GROUPS: readonly { readonly title: string; readonly items: readonly { readonly keys: string; readonly label: string }[] }[] = ([
  ['Tasks', [['⌘N', 'New task'], ['⌥⌘N', 'New task, choosing preset, worktree and model'], ['⇧⌘N', 'New window'], ['⇧⌘O', 'Open another workspace in a new window'], ['⌘W', 'Close the shown workspace view, or the window'], ['⌘E', 'Export this transcript as Markdown']]],
  ['Finding things', [['⌘K', 'Command palette'], ['⌘;', 'Open side question'], ['⌘J', 'Toggle bottom terminal drawer (also Ctrl+`)'], ['⌘\\', 'Toggle right panel'], ['⌥S', 'Toggle Immortals Board'], ['⌘Z', 'Undo recent sidebar settle, snooze or pin'], ['⌘F', 'Find in this conversation'], ['⇧⌘F', 'Search the messages of every task'], ['⌘,', 'Settings'], ['⌘/', 'Keyboard shortcuts']]],
  ['While a task runs', [['⏎', 'Send, or queue as steering while the agent acts'], ['⇧⏎', 'Newline'], ['⌘⇧D', 'Dictate into the draft (Esc to discard)'], ['Esc', 'Close what is open'], ['Esc Esc', 'Stop the running task and its agents']]],
  ['When the agent asks', [['1–9', 'Choose the numbered action shown on the request']]],
] as const).map(([title, items]) => ({ title, items: items.map(([keys, label]) => ({ keys, label })) }))

const shortcutKeys = (keys: string, mac: boolean): string => mac ? keys : keys.replaceAll('⇧', 'Shift+').replaceAll('⌥', 'Alt+').replaceAll('⌘', 'Ctrl+').replaceAll('⏎', 'Enter')

export function matchingShortcuts(query: string, mac: boolean) {
  const needle = query.trim().toLowerCase(), words = needle.split(/\s+/)
  return GROUPS.map(group => ({
    ...group,
    items: group.items.filter(item => {
      const keys = shortcutKeys(item.keys, false).toLowerCase()
      if (needle.includes('+')) return keys === needle.replaceAll(' ', '').replace(/^(cmd|command)\+/, 'ctrl+').replace(/^option\+/, 'alt+') || item.label.toLowerCase().includes(needle)
      const terms = [group.title, item.label, item.keys, keys, item.keys.includes('⌘') && mac ? 'cmd command' : '', item.keys.includes('⌥') && mac ? 'option' : ''].join(' ').toLowerCase()
      return words.every(word => terms.includes(word))
    }),
  })).filter(group => group.items.length > 0)
}

export function Shortcuts(): ReactElement | null {
  const [open, setOpen] = useState(false), [query, setQuery] = useState(''), search = useRef<HTMLInputElement>(null), titleId = useId()
  const clear = (): void => { setQuery(''); search.current?.focus() }
  useDialogFocus(search, open)
  useEffect(() => {
    const show = (): void => { setQuery(''); setOpen(true) }
    window.addEventListener('xerxes:shortcuts', show)
    return () => window.removeEventListener('xerxes:shortcuts', show)
  }, [])
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent): void => { if (e.key !== 'Escape' || e.isComposing) return; e.preventDefault(); e.stopImmediatePropagation(); if (search.current?.value) clear(); else setOpen(false) }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [open])
  if (!open) return null
  const mac = isMacPlatform(), groups = matchingShortcuts(query, mac)
  return <div className="backdrop" onMouseDown={e => { if (e.target === e.currentTarget) setOpen(false) }}>
    <div className="modal shortcuts" role="dialog" aria-modal="true" aria-labelledby={titleId}>
      <div className="modal__main">
        <div className="shortcuts__head"><h2 id={titleId} className="modal__title">Keyboard shortcuts</h2><button type="button" className="settings-topbar__close" aria-label="Close" title="Close (Esc)" onClick={() => setOpen(false)}><Icon name="close" size={14} /></button></div>
        <input ref={search} type="search" className="studio-filter" placeholder="Search by action or key" aria-label="Search shortcuts" value={query} onChange={e => setQuery(e.target.value)} />
        <div className="shortcuts__results">
          {!groups.length && <p role="status">No shortcuts match. <button type="button" className="btn" onClick={clear}>Clear search</button></p>}
          {groups.map(g => <section key={g.title} className="shortcuts__group"><h3>{g.title}</h3><dl>{g.items.map(i => <div key={i.keys + i.label}><dt><kbd>{shortcutKeys(i.keys, mac)}</kbd></dt><dd>{i.label}</dd></div>)}</dl></section>)}
        </div>
      </div>
    </div>
  </div>
}
