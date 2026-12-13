// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'

export async function writeSshConnectionConfig(directory: string, sources = [join(homedir(), '.ssh/config'), '/etc/ssh/ssh_config']): Promise<string> {
  const includes = sources.map(p => {
    if (/[\r\n\0]/.test(p)) throw new Error('SSH configuration path contains unsupported characters.')
    return `Include "${p.replaceAll('\\', '\\\\').replaceAll('"', '\\"')}"`
  })
  const path = join(directory, 'ssh-config')
  await writeFile(path, [
    'SetEnv XERXES_SSH=1', 'ControlMaster no', 'ControlPath none', 'PermitLocalCommand no', 'ClearAllForwardings yes',
    ...includes.flatMap(inc => ['Host *', inc]), 'Host *', '  SendEnv -*', '',
  ].join('\n'), { mode: 0o600 })
  return path
}
