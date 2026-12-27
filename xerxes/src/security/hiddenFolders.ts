// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

/** The tools that read one file they are given by name. No other tool gets at a file the person lent. */
export const LENT_FILE_READERS: ReadonlySet<string> = new Set(['ReadFile', 'XlsxReader'])

interface Sight { readonly folders: readonly string[]; readonly lent: readonly string[] }
/** The private folders the agent whose tool is running may not see (full paths, as the disk spells them), and the files in them it may. */
const hidden = new AsyncLocalStorage<Sight>()

/**
 * Runs a tool with these folders out of its sight. An empty list opens them again, for a local agent started
 * by a cloud one; undefined leaves things as they are. `lent`: single files the person opened for this chat's model.
 */
export const withHiddenFolders = <T>(folders: readonly string[] | undefined, run: () => T, lent: readonly string[] = []): T => (folders === undefined ? run() : hidden.run({ folders, lent }, run))
export const currentHiddenFolders = (): readonly string[] => hidden.getStore()?.folders ?? []
export const currentLentFiles = (): readonly string[] => hidden.getStore()?.lent ?? []
