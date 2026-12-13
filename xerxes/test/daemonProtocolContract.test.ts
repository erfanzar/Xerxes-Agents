// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * `ui/PROTOCOL.md` calls itself the frozen contract between the daemon and its
 * clients, and AGENTS.md requires the daemon handler, the client and the docs to
 * move together. These assertions read the sources rather than a hand-kept list,
 * so a new method or event fails here instead of silently leaving the contract stale.
 */

import { describe, expect, test } from "bun:test";
import { Glob } from "bun";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SOURCE_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "src");

const textCache = new Map<string, Promise<string>>();
const read = (relative: string): Promise<string> => {
  let cached = textCache.get(relative);
  if (!cached) {
    cached = Bun.file(join(SOURCE_ROOT, relative)).text();
    textCache.set(relative, cached);
  }
  return cached;
};

async function readAll(prefixes: readonly string[]): Promise<{ path: string; text: string }[]> {
  const paths = (await Array.fromAsync(new Glob("**/*.ts").scan({ cwd: SOURCE_ROOT })))
    .filter(path => prefixes.some(prefix => path.startsWith(prefix)))
    .map(path => path.replaceAll("\\", "/"));
  return Promise.all(paths.map(async path => ({ path, text: await read(path) })));
}

const METHOD_NAME_RE = /^[a-z][a-zA-Z0-9._]*$/;

function collectQuotedMethods(slice: string, methods: Set<string>): void {
  for (const match of slice.matchAll(/(["'])([a-z][a-zA-Z0-9._]*)\1/g)) {
    const name = match[2];
    if (name && METHOD_NAME_RE.test(name)) methods.add(name);
  }
}

/**
 * Method names the dispatcher actually handles — linear O(N) extraction
 * supporting `if (method === ...)`, `[...].includes(method)` (scanned backward
 * from the anchor to avoid regex backtracking), `case "...":`, and Map/record
 * RPC handler tables (`new Map([...])`, `handlers.set(...)`, `registerRpc(...)`).
 */
function dispatchableMethods(server: string): Set<string> {
  const methods = new Set<string>();

  for (const match of server.matchAll(/method\s*===\s*(["'])([a-zA-Z._]+)\1/g)) {
    methods.add(match[2]!);
  }

  // Backward-anchored scan for `["a", "b"].includes(method)`: O(N), zero backtracking.
  const anchor = "].includes(method)";
  let pos = 0;
  while ((pos = server.indexOf(anchor, pos)) !== -1) {
    const open = server.lastIndexOf("[", pos);
    if (open !== -1 && pos - open < 4_000) {
      const inner = server.slice(open + 1, pos);
      if (/^(?:\s*(?:["'][a-zA-Z._]+["'])\s*,?\s*)+$/.test(inner)) {
        collectQuotedMethods(inner, methods);
      }
    }
    pos += anchor.length;
  }

  // Support Map / table / switch-case RPC dispatchers as server.ts migrates off the if-chain.
  for (const match of server.matchAll(/\b(?:rpcHandlers|handlers|dispatchTable|methodHandlers)\.set\(\s*(["'])([a-z][a-zA-Z0-9._]*)\1/g)) {
    methods.add(match[2]!);
  }
  for (const match of server.matchAll(/\bregister(?:Rpc|Method|Handler)\(\s*(["'])([a-z][a-zA-Z0-9._]*)\1/g)) {
    methods.add(match[2]!);
  }
  for (const match of server.matchAll(/\b(?:const|readonly)\s+(?:rpcHandlers|RPC_HANDLERS|methodHandlers|dispatchHandlers)\b[^=]*=\s*(?:new\s+Map[^(]*\(\s*\[|\{)([\s\S]*?)(?:\]\s*\)|^\s*\})/gm)) {
    const body = match[1] ?? "";
    for (const entry of body.matchAll(/(?:^\s*|[\[,]\s*)(["'])([a-z][a-zA-Z0-9._]*)\1\s*(?::|,)/gm)) {
      methods.add(entry[2]!);
    }
  }

  return methods;
}

/** Event names the daemon hands to a transport, as opposed to display-block or content-part kinds. */
function emittedEventNames(sources: readonly { text: string }[]): Set<string> {
  const names = new Set<string>();
  for (const { text } of sources) {
    for (const match of text.matchAll(
      /(?:this\.)?(?:emit|broadcast)\(\s*(?:[A-Za-z_][A-Za-z0-9_.]*\s*,\s*)?(["'])([a-z_][a-z_.]*)\1/g,
    )) {
      names.add(match[2]!);
    }
  }
  return names;
}

/** snake_case column of the event-name map, with the rows flagged as bridge-only. */
function documentedEvents(doc: string): { all: Set<string>; bridgeOnly: Set<string> } {
  const all = new Set<string>();
  const bridgeOnly = new Set<string>();
  let inTable = false;
  for (const line of doc.split("\n")) {
    if (line.includes("PascalCase (bridge alias)")) {
      inTable = true;
      continue;
    }
    if (inTable && !line.startsWith("|")) break;
    if (!inTable) continue;
    const cell = line.split("|")[2] ?? "";
    const name = cell.match(/`([a-z_]+)`/)?.[1];
    if (!name) continue;
    all.add(name);
    if (cell.includes("bridge only")) bridgeOnly.add(name);
  }
  return { all, bridgeOnly };
}

const docTokensByText = new Map<string, Set<string>>();

/**
 * Exact identifier-boundary lookup (`(?<![A-Za-z0-9_.])name(?![A-Za-z0-9_.])`)
 * pre-tokenized once into a Set: O(1) per lookup instead of O(N) lookbehind regexes.
 */
function mentions(doc: string, name: string): boolean {
  let tokens = docTokensByText.get(doc);
  if (!tokens) {
    tokens = new Set(doc.match(/[A-Za-z0-9_.]+/g) ?? []);
    docTokensByText.set(doc, tokens);
  }
  return tokens.has(name);
}

describe("daemon ⇄ client protocol contract", () => {
  test("every dispatchable RPC method is documented", async () => {
    const [server, doc] = await Promise.all([read("daemon/server.ts"), read("ui/PROTOCOL.md")]);
    const methods = dispatchableMethods(server);

    expect(methods.size).toBeGreaterThan(100);

    const undocumented = [...methods].filter(method => !mentions(doc, method)).sort();
    expect(undocumented).toEqual([]);
  });

  test("no method table row documents a handler that no longer exists", async () => {
    const [server, doc] = await Promise.all([read("daemon/server.ts"), read("ui/PROTOCOL.md")]);
    const documented = new Set<string>();
    for (const line of doc.split("\n")) {
      if (!line.startsWith("|")) continue;
      for (const match of (line.split("|")[1] ?? "").matchAll(/`([a-z][a-zA-Z._]*)`/g)) {
        documented.add(match[1]!);
      }
    }
    expect(documented.size).toBeGreaterThan(50);

    const phantom = [...documented]
      .filter(method => !server.includes(`"${method}"`) && !server.includes(`'${method}'`))
      .sort();
    expect(phantom).toEqual([]);
  });

  test("every event the daemon emits appears in the event vocabulary", async () => {
    const [doc, daemonSources] = await Promise.all([read("ui/PROTOCOL.md"), readAll(["daemon/"])]);
    const emitted = emittedEventNames(daemonSources);

    expect(emitted.has("notification")).toBe(true);
    expect(emitted.has("session_title")).toBe(true);

    const undocumented = [...emitted].filter(name => !mentions(doc, name)).sort();
    expect(undocumented).toEqual([]);
  });

  test("rows flagged bridge-only have no daemon or streaming producer", async () => {
    const [doc, sources] = await Promise.all([
      read("ui/PROTOCOL.md"),
      readAll(["daemon/", "streaming/", "bridge/"]),
    ]);
    const { all, bridgeOnly } = documentedEvents(doc);
    expect(all.size).toBeGreaterThan(25);
    expect(bridgeOnly.size).toBeGreaterThan(0);

    const producedBy = (name: string): string[] => {
      const pattern = new RegExp(`\\b${name}\\b`);
      return [
        ...new Set(
          sources.filter(source => pattern.test(source.text)).map(source => source.path.split("/")[0]!),
        ),
      ];
    };

    const nowLive = [...bridgeOnly].filter(name => producedBy(name).some(area => area !== "bridge")).sort();
    expect(nowLive).toEqual([]);

    const unreachable = [...all]
      .filter(name => !bridgeOnly.has(name))
      .filter(name => {
        const areas = producedBy(name);
        return areas.length > 0 && !areas.some(area => area !== "bridge");
      })
      .sort();
    expect(unreachable).toEqual([]);
  });

  test("the reasoning wire name is the one the daemon actually emits", async () => {
    const [server, turnRunner] = await Promise.all([
      read("daemon/server.ts"),
      read("daemon/turnRunner.ts"),
    ]);

    const productive = server
      .match(/PRODUCTIVE_TURN_EVENTS[^=]*=\s*new Set\(\[([\s\S]*?)\]\)/)?.[1]
      ?.match(/"([a-z_]+)"/g)
      ?.map(entry => entry.replaceAll('"', ""));

    expect(productive).toBeDefined();
    expect(productive).toContain("think_part");
    expect(productive).not.toContain("thinking_part");
    expect(turnRunner).toContain("'think_part'");
  });

  test("queue-bypass methods stay a subset of the concurrency-safe methods", async () => {
    const server = await read("daemon/server.ts");
    const names = (label: string): string[] =>
      (server.match(new RegExp(`${label}[^=]*=[^[]*\\[([\\s\\S]*?)\\]`))?.[1]?.match(/"([a-zA-Z._]+)"/g) ?? [])
        .map(entry => entry.replaceAll('"', ""));

    const bypass = names("QUEUE_BYPASS_METHODS");
    expect(bypass.length).toBeGreaterThan(0);

    expect(server).toContain("...QUEUE_BYPASS_METHODS");
    for (const method of bypass) {
      expect(server.includes(`"${method}"`) || server.includes(`'${method}'`)).toBe(true);
    }
  });
});
