// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Finds the running main process of one app bundle in `ps -axo pid=,ppid=,command=` output.
 *
 * The app sets `process.title`, so its own command reads "Xerxes Agents" with no path. Its helpers keep
 * their full path, and their parent is the app. A search by open file would miss it too, because packaging
 * replaces the binary before the launcher runs.
 */
export function bundleMainPids(listing: string, bundle: string): number[] {
  const rows = listing.split('\n').flatMap(line => {
    const match = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line)
    return match ? [{ pid: Number(match[1]), parent: Number(match[2]), command: match[3] ?? '' }] : []
  })
  const main = `${bundle}/Contents/MacOS/`, helpers = `${bundle}/Contents/Frameworks/`
  const title = bundle.slice(bundle.lastIndexOf('/') + 1).replace(/\.app$/, '')
  const parents = new Set(rows.filter(row => row.command.startsWith(helpers)).map(row => row.parent))
  // A helper that outlived its app is adopted by launchd (pid 1), which never carries the app's title.
  return rows
    .filter(row => row.command.startsWith(main) || (parents.has(row.pid) && row.command.trim() === title))
    .map(row => row.pid)
}
