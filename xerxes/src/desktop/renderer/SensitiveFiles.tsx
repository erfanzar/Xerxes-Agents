// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** The question whether the cloud model may read a file that looks sensitive, in the words of the approval card. */

import type { ReactElement } from 'react'

import { cloudModel, localAvailability, localName } from './modeChoice.js'
import { localMachineLabel } from './runModeView.js'
import type { ApprovalOption } from './store.js'
import type { SensitiveFilesView } from './types.js'

type ModelsSnapshot = Parameters<typeof cloudModel>[0]
const SHOWN = 5

/** Hybrid runs only once the local model is set up, so it can do the work unless its status says otherwise. */
const localWorks = (snap: ModelsSnapshot): boolean => snap.localSetup.status === null || localAvailability(snap).ready

export function sensitiveTitle({ files, result }: SensitiveFilesView, snap: ModelsSnapshot): string {
  const reader = cloudModel(snap)?.name ?? 'the cloud model'
  if (result) return `Send this result to ${reader}?`
  return files.length === 1 ? `Let ${reader} read “${files[0]!.name}”?` : `Let ${reader} read these ${files.length} files?`
}

/** Saying no hands the step to the model here, so the button names it. */
export const sensitiveOption = (option: ApprovalOption, snap: ModelsSnapshot): string =>
  option.kind !== 'reject_once' ? option.name : localWorks(snap) ? `Use ${localName(snap)} on ${localMachineLabel()}` : `Keep on ${localMachineLabel()}`

export function SensitiveBody({ sensitive: { files, result }, command, snap }: { readonly sensitive: SensitiveFilesView; readonly command: string; readonly snap: ModelsSnapshot }): ReactElement {
  const machine = localMachineLabel(), reader = cloudModel(snap)?.name ?? 'the cloud model', shown = files.slice(0, SHOWN), more = files.length - shown.length
  return (
    <div className="sensitive">
      {result
        // A file that a search found lines in comes with what it looks like; one the command named does not.
        ? <p>{!files.length || files[0]!.says ? 'It' : files.length === 1 ? `What was read from “${files[0]!.name}”` : 'What was read from these files'} {result}.</p>
        : files.length === 1 && <p>It {files[0]!.says || 'looks sensitive'}.</p>}
      {files.length > 1 && <ul>{shown.map(f => <li key={f.name}><strong>{f.name}</strong>{f.says ? ` ${f.says}` : ''}</li>)}{more > 0 && <li>and {more} more</li>}</ul>}
      <p className="sensitive__else">{localWorks(snap)
        ? `Or ${localName(snap)} does this part on ${machine}, and ${reader} gets only a short answer. That is private but slower, often a minute or more.`
        : `If you say no, it stays on ${machine} and ${reader} works without it.`}</p>
      {command && <details><summary>Show the command</summary><pre className="approval__desc">{command}</pre></details>}
    </div>
  )
}
