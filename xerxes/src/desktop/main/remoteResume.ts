// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Read-only probe run on the SSH host before considering installation work. */
export function remoteResumeProgram(socketPath: string): string {
  return `
const { connect } = await import('node:net');
const socket = connect(${JSON.stringify(socketPath)});
let buffer = '', finished = false;
const finish = (msg, fail = false) => { if (finished) return; finished = true; clearTimeout(timer); socket.destroy(); if (fail) { console.error(msg); process.exitCode = 1; } else console.log(msg); };
const timer = setTimeout(() => finish('Remote runtime did not answer its reconnect probe.', true), 5000);
socket.on('connect', () => socket.write(JSON.stringify({ jsonrpc:'2.0', id:1, method:'runtime.status', params:{} }) + '\\n'));
socket.on('error', e => finish(e.code === 'ENOENT' || e.code === 'ECONNREFUSED' ? 'XERXES_REMOTE_MISSING' : 'Remote runtime probe failed: ' + e.message, !(e.code === 'ENOENT' || e.code === 'ECONNREFUSED')));
socket.on('end', () => finish('Remote runtime closed its reconnect probe before replying.', true));
socket.on('data', chunk => {
  buffer += chunk.toString();
  if (buffer.length > 65536) return finish('Remote runtime probe response is too large.', true);
  for (let nl; (nl = buffer.indexOf('\\n')) >= 0;) {
    const line = buffer.slice(0, nl); buffer = buffer.slice(nl + 1);
    let f; try { f = JSON.parse(line); } catch { return finish('Invalid remote runtime probe response.', true); }
    if (!f || typeof f !== 'object' || Array.isArray(f)) return finish('Invalid remote runtime probe response.', true);
    if (f.id !== 1) continue;
    if (f.error) return finish('Remote runtime rejected reconnect probe: ' + (f.error.message || 'RPC error'), true);
    if (!f.result || typeof f.result !== 'object' || Array.isArray(f.result) || f.result.ok === false) return finish('Remote runtime returned an unsuccessful reconnect probe.', true);
    return finish('XERXES_REMOTE_ALIVE');
  }
});`
}
