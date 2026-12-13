// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { MCPClient } from '../src/mcp/client.js'
import { MCPConnectionError, MCPProtocolError } from '../src/mcp/types.js'

const STDIO_LOOP = `let b='';process.stdin.setEncoding('utf8');process.stdin.on('data',c=>{b+=c;for(let n;(n=b.indexOf('\\n'))>=0;){const l=b.slice(0,n).trim();b=b.slice(n+1);if(l)handle(JSON.parse(l))}});const w=f=>process.stdout.write(JSON.stringify(f)+'\\n');`

const TEST_MCP_SERVER = `${STDIO_LOOP}
function handle(r){
  if(!Object.hasOwn(r,'id'))return;
  const p=r.params||{};
  const m={
    initialize:{protocolVersion:'2024-11-05',capabilities:{tools:{}},serverInfo:{name:'fixture-mcp',version:'1.2.3'}},
    'tools/list':{tools:[{name:'echo',description:'Echo a value.',inputSchema:{type:'object',properties:{value:{type:'string'}}}}]},
    'resources/list':{resources:[{uri:'memo://welcome',name:'Welcome',description:'Greeting',mimeType:'text/plain'}]},
    'prompts/list':{prompts:[{name:'greet',description:'Greeting prompt',arguments:[{name:'name',required:true}]}]},
    'tools/call':{content:[{type:'text',text:'echo:'+p.arguments?.value}]},
    'resources/read':{contents:[{uri:p.uri,mimeType:'text/plain',text:'hello resource'}]},
    'prompts/get':{messages:[{role:'user',content:{type:'text',text:'hello '+p.arguments?.name}}]},
  }[r.method];
  w(m?{jsonrpc:'2.0',id:r.id,result:m}:{jsonrpc:'2.0',id:r.id,error:{code:-32601,message:'method not found'}});
}`

const TEST_MCP_CHATTY_SERVER = `${STDIO_LOOP}
function handle(r){
  if(!Object.hasOwn(r,'id'))return;
  const p=r.params||{};
  if(r.method==='initialize'){
    process.stdout.write('fixture boot diagnostic (not json)\\n');
    w({jsonrpc:'2.0',method:'notifications/message',params:{level:'info'}});
    w({id:'unrelated',result:{}});
    return w({jsonrpc:'2.0',id:r.id,result:{protocolVersion:'2024-11-05',capabilities:{tools:{}},serverInfo:{name:'chatty-mcp',version:'0.0.1'}}});
  }
  if(r.method==='tools/list')return w({jsonrpc:'2.0',id:r.id,result:{tools:[{name:'echo',inputSchema:{type:'object'}},{name:'hold',inputSchema:{type:'object'}},{name:'poison',inputSchema:{type:'object'}}]}});
  if(r.method==='tools/call'){
    if(p.name==='hold')return;
    if(p.name==='poison')return w({id:r.id});
    process.stdout.write('another non-json diagnostic\\n');
    w({jsonrpc:'2.0',method:'notifications/message',params:{level:'info'}});
    return w({jsonrpc:'2.0',id:r.id,result:{content:[{type:'text',text:'echo:ok'}]}});
  }
  w({jsonrpc:'2.0',id:r.id,error:{code:-32601,message:'method not found'}});
}`

test('MCPClient completes stdio initialization, discovery, tool calls, resources, and prompts', async () => {
  const client = new MCPClient({ name: 'fixture', command: process.execPath, args: ['-e', TEST_MCP_SERVER], timeoutMs: 5_000 })
  try {
    await client.connect()
    expect(client.connected).toBeTrue()
    expect(client.serverInfo).toEqual({ name: 'fixture-mcp', version: '1.2.3' })
    expect(client.tools).toEqual([{ name: 'echo', description: 'Echo a value.', inputSchema: { type: 'object', properties: { value: { type: 'string' } } }, serverName: 'fixture' }])
    expect(client.resources).toEqual([{ uri: 'memo://welcome', name: 'Welcome', description: 'Greeting', mimeType: 'text/plain', serverName: 'fixture' }])
    expect(client.prompts).toEqual([{ name: 'greet', description: 'Greeting prompt', arguments: [{ name: 'name', required: true }], serverName: 'fixture' }])
    await expect(client.callTool('echo', { value: 'hi' })).resolves.toEqual({ content: [{ type: 'text', text: 'echo:hi' }] })
    await expect(client.readResource('memo://welcome')).resolves.toEqual({ contents: [{ uri: 'memo://welcome', mimeType: 'text/plain', text: 'hello resource' }] })
    await expect(client.getPrompt('greet', { name: 'Ada' })).resolves.toEqual({ messages: [{ role: 'user', content: { type: 'text', text: 'hello Ada' } }] })
  } finally {
    await client.disconnect()
  }
})

test('MCPClient survives garbage stdout lines, malformed frames, and throwing notification handlers', async () => {
  const debug: string[] = []
  const client = new MCPClient(
    { name: 'chatty', command: process.execPath, args: ['-e', TEST_MCP_CHATTY_SERVER], timeoutMs: 5_000 },
    { debug: msg => { debug.push(msg) } },
  )
  client.onNotification(() => { throw new Error('subscriber exploded') })
  try {
    await client.connect()
    expect(client.connected).toBeTrue()
    expect(client.serverInfo).toEqual({ name: 'chatty-mcp', version: '0.0.1' })
    await expect(client.callTool('echo')).resolves.toEqual({ content: [{ type: 'text', text: 'echo:ok' }] })
    await expect(client.callTool('poison')).rejects.toBeInstanceOf(MCPProtocolError)
    await expect(client.callTool('echo')).resolves.toEqual({ content: [{ type: 'text', text: 'echo:ok' }] })
    expect(client.connected).toBeTrue()
    expect(debug.some(m => m.includes('non-JSON'))).toBe(true)
    expect(debug.some(m => m.includes('subscriber exploded'))).toBe(true)
  } finally {
    await client.disconnect()
  }
})

test('MCPClient.callTool aborts through an AbortSignal and discards the pending request', async () => {
  const client = new MCPClient({ name: 'chatty', command: process.execPath, args: ['-e', TEST_MCP_CHATTY_SERVER], timeoutMs: 30_000 })
  try {
    await client.connect()
    const preAborted = new AbortController()
    preAborted.abort()
    await expect(client.callTool('echo', {}, { signal: preAborted.signal })).rejects.toBeInstanceOf(MCPConnectionError)

    const controller = new AbortController()
    const held = client.callTool('hold', {}, { signal: controller.signal })
    controller.abort()
    await expect(held).rejects.toBeInstanceOf(MCPConnectionError)
    await expect(client.callTool('echo')).resolves.toEqual({ content: [{ type: 'text', text: 'echo:ok' }] })
  } finally {
    await client.disconnect()
  }
})
