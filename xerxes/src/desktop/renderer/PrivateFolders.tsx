// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The folders no cloud model opens, and the files it asks about first: a switch for the folder of this chat, in
 * the message box's model menu, and the whole list in Settings, Models.
 */

import type { ReactElement } from 'react'

import { localAvailability, localName } from './modeChoice.js'
import { isMacPlatform, localMachineLabel } from './runModeView.js'
import { store, type Snapshot } from './store.js'

/** Set by the link in the model menu, so Settings opens at the list and not at the top of the page. */
let showList = false
export const openPrivateFolders = (): void => { showList = true; store.openSettings('models') }
const atList = (el: HTMLElement | null): void => { if (el && showList) { showList = false; requestAnimationFrame(() => el.scrollIntoView({ block: 'start' })) } }

/** A folder the way people know it: the home folder is ~. */
export const folderLabel = (path: string): string => path.replace(/^\/(?:Users|home)\/[^/]+(?=\/|$)/, '~')
const folderName = (path: string): string => path.split(/[\\/]/).filter(Boolean).at(-1) ?? path
const key = (path: string): string => { const plain = path.replace(/[\\/]+$/, '').replaceAll('\\', '/').normalize('NFC'); return isMacPlatform() ? plain.toLowerCase() : plain }
const within = (inner: string, outer: string): boolean => inner === outer || inner.startsWith(`${outer}/`)
const isHome = (path: string): boolean => /^(?:\/|\/(?:Users|home)(?:\/[^/]+)?|[a-z]:(?:\/users(?:\/[^/]+)?)?)$/i.test(key(path))

export interface FolderPrivacy {
  /** The private folder this one is, or is in. */
  readonly keptBy: string | null
  /** Whether that is the folder itself, so it can be opened again from here. */
  readonly itself: boolean
  /** Private folders inside this one. */
  readonly inside: number
}
export function folderPrivacy(cwd: string, folders: readonly string[]): FolderPrivacy {
  const here = key(cwd), itself = folders.find(f => key(f) === here), keptBy = itself ?? folders.find(f => within(here, key(f))) ?? null
  return { keptBy, itself: itself !== undefined, inside: folders.filter(f => key(f) !== here && within(key(f), here)).length }
}

/** Whether a cloud model may open nothing in this chat's folder. */
export const chatFolderPrivate = (snap: Pick<Snapshot, 'runMode' | 'cwd'>): boolean =>
  snap.runMode?.privacy.allFiles === true || (Boolean(snap.cwd) && folderPrivacy(snap.cwd, snap.runMode?.privateFolders ?? []).keptBy !== null)

/** "Keep this folder private", for the folder of the open chat. */
export function KeepPrivateSwitch({ snap, onManage }: { readonly onManage: () => void; readonly snap: Pick<Snapshot, 'runMode' | 'cwd' | 'runModeSaving' | 'turnActive' | 'localSetup' | 'providers'> }): ReactElement | null {
  const view = snap.runMode, folders = view?.privateFolders
  if (!folders || !snap.cwd || isHome(snap.cwd) || (view.mode !== 'cloud' && !(view.mode === 'hybrid' && view.lead === 'cloud'))) return null
  const name = `“${folderName(snap.cwd)}”`, machine = localMachineLabel(), local = localAvailability(snap), hybrid = view.mode === 'hybrid'
  const manage = <button type="button" className="chooser__link" onClick={onManage}>{folders.length ? 'All private folders' : 'Private folders'}</button>
  if (hybrid && view.privacy.allFiles) return <div className="mm-keep"><span><strong>Every file is private</strong><small>The cloud model opens none of them. {localName(snap)} on {machine} does all the file work, which takes longer. {manage}</small></span></div>
  const { keptBy, itself, inside } = folderPrivacy(snap.cwd, folders), kept = keptBy !== null
  return (
    <div className="mm-keep">
      <label><input type="checkbox" checked={kept} disabled={snap.runModeSaving || snap.turnActive || (kept && !itself)} onChange={e => void store.changePrivateFolders(e.currentTarget.checked ? { add: [snap.cwd] } : { remove: [keptBy ?? snap.cwd] })} />
        <span><strong>Keep this folder private</strong><small>{
          kept && !itself ? `${name} is in ${folderLabel(keptBy)}, which is private.`
          : kept && hybrid ? `The cloud model cannot open ${name}. ${localName(snap)} on ${machine} works in it, which takes longer.`
          : kept ? `The cloud model cannot open ${name}, so in Cloud nothing works in it.${local.blocked === null ? ` In Hybrid, ${localName(snap)} on ${machine} does.` : ''}`
          : inside ? `${inside === 1 ? 'One folder' : `${inside} folders`} in ${name} ${inside === 1 ? 'is' : 'are'} private. The cloud model can open the rest.`
          : `The cloud model can open ${name}.${hybrid && view.privacy.askSensitive ? ' It asks first if a file looks sensitive.' : ''}`
        }</small></span></label>
      {manage}
    </div>
  )
}

export function PrivateFoldersSettings({ snap }: { readonly snap: Snapshot }): ReactElement | null {
  const view = snap.runMode, folders = view?.privateFolders
  if (!folders || snap.storageScope?.startsWith('ssh:')) return null
  const busy = snap.runModeSaving || snap.turnActive, machine = localMachineLabel(), local = localName(snap), ledByCloud = view.mode === 'hybrid' && view.lead === 'cloud'
  return (
    <>
      <h3 ref={atList} className="row__t settings-section">Private folders</h3>
      <p className="row__s">Cloud models cannot open anything in these folders. {view.mode === 'private' ? 'In Local nothing is sent out anyway; they stay closed when you switch to Cloud or Hybrid.'
        : view.mode === 'cloud' ? 'In Cloud nothing works in them; switch to Hybrid to have a model on this computer do it.' : `${local} on ${machine} does the work there, which takes longer. ${view.privacy.cloudResults === 'withhold' ? 'The cloud model learns only that it finished.' : 'The files stay here; its short answers go to the cloud model, facts from the files included, and each reply shows what was sent.'} When that work is slow, you can let the cloud model read a file once.`} What a chat has already read stays in that chat.</p>
      <div className="rowlist">
        {folders.map(folder => (
          <div key={folder} className="row models-settings__source">
            <div><div className="row__t">{folderName(folder)}</div><div className="row__s">{folderLabel(folder)}</div></div>
            <div className="models-settings__actions"><button type="button" className="btn" disabled={busy} aria-label={`Stop keeping ${folderLabel(folder)} private`} onClick={() => void store.changePrivateFolders({ remove: [folder] })}>Remove</button></div>
          </div>
        ))}
        {!folders.length && <div className="row"><div className="row__s">None yet.</div></div>}
      </div>
      <div className="settings-actions"><button type="button" className="btn" disabled={busy} onClick={() => void store.addPrivateFolder()}>Add a folder</button></div>
      {ledByCloud && !view.privacy.allFiles && <label className="models-settings__toggle models-settings__toggle--row"><input type="checkbox" checked={view.privacy.askSensitive} disabled={busy} onChange={e => void store.setRunMode('hybrid', { privacy: { askSensitive: e.currentTarget.checked } })} />
        <span><strong>Ask before opening sensitive files</strong><small>Such as tax, pay, bank and health records, identity documents and passwords. If you say no, {local} on {machine} does that part, which takes longer.</small></span></label>}
      {ledByCloud && <label className="models-settings__toggle models-settings__toggle--row"><input type="checkbox" checked={view.privacy.allFiles} disabled={busy} onChange={e => void store.setRunMode('hybrid', { privacy: { allFiles: e.currentTarget.checked } })} />
        <span><strong>Keep every file private</strong><small>The cloud model opens no files at all. {local} on {machine} does all the file work, so tasks take minutes instead of seconds.</small></span></label>}
    </>
  )
}
