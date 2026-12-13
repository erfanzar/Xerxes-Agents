// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** JXA sources for the macOS computer-use port. Untrusted values travel strictly via `argv`. */
export const JXA_CLICK = `function run(argv){ObjC.import('CoreGraphics');var p=$.CGPointMake(Number(argv[0]),Number(argv[1])),buttons={left:[$.kCGEventLeftMouseDown,$.kCGEventLeftMouseUp,$.kCGMouseButtonLeft],right:[$.kCGEventRightMouseDown,$.kCGEventRightMouseUp,$.kCGMouseButtonRight],middle:[$.kCGEventOtherMouseDown,$.kCGEventOtherMouseUp,$.kCGMouseButtonCenter]},b=buttons[argv[2]];if(!b){throw new Error('unknown button: '+argv[2]);}for(var i=1,n=Math.max(1,Number(argv[3]));i<=n;i++){var d=$.CGEventCreateMouseEvent(null,b[0],p,b[2]);$.CGEventSetIntegerValueField(d,$.kCGMouseEventClickState,i);$.CGEventPost($.kCGHIDEventTap,d);var u=$.CGEventCreateMouseEvent(null,b[1],p,b[2]);$.CGEventSetIntegerValueField(u,$.kCGMouseEventClickState,i);$.CGEventPost($.kCGHIDEventTap,u);if(i<n){delay(0.08);}}}`

export const JXA_MOUSE_MOVE = `function run(argv){ObjC.import('CoreGraphics');$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateMouseEvent(null,$.kCGEventMouseMoved,$.CGPointMake(Number(argv[0]),Number(argv[1])),$.kCGMouseButtonLeft));}`

export const JXA_DRAG = `function run(argv){ObjC.import('CoreGraphics');var x1=Number(argv[0]),y1=Number(argv[1]),x2=Number(argv[2]),y2=Number(argv[3]),s=Math.max(1,Number(argv[4]));$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateMouseEvent(null,$.kCGEventLeftMouseDown,$.CGPointMake(x1,y1),$.kCGMouseButtonLeft));delay(0.05);for(var i=1;i<=s;i++){$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateMouseEvent(null,$.kCGEventLeftMouseDragged,$.CGPointMake(x1+(x2-x1)*i/s,y1+(y2-y1)*i/s),$.kCGMouseButtonLeft));delay(0.01);}$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateMouseEvent(null,$.kCGEventLeftMouseUp,$.CGPointMake(x2,y2),$.kCGMouseButtonLeft));}`

export const JXA_SCROLL = `function run(argv){ObjC.import('CoreGraphics');$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateScrollWheelEvent(null,$.kCGScrollEventUnitLine,2,Number(argv[0]),Number(argv[1])));}`

export const JXA_TYPE = `function run(argv){ObjC.import('CoreGraphics');var d=$.CGEventCreateKeyboardEvent(null,0,true);$.CGEventKeyboardSetUnicodeString(d,argv[0]);$.CGEventPost($.kCGHIDEventTap,d);$.CGEventPost($.kCGHIDEventTap,$.CGEventCreateKeyboardEvent(null,0,false));}`

export const JXA_KEY_CHORD = `function run(argv){ObjC.import('CoreGraphics');var f=(argv[1]==='1'?$.kCGEventFlagMaskCommand:0)|(argv[2]==='1'?$.kCGEventFlagMaskShift:0)|(argv[3]==='1'?$.kCGEventFlagMaskAlternate:0)|(argv[4]==='1'?$.kCGEventFlagMaskControl:0),c=Number(argv[0]);var d=$.CGEventCreateKeyboardEvent(null,c,true);$.CGEventSetFlags(d,f);$.CGEventPost($.kCGHIDEventTap,d);var u=$.CGEventCreateKeyboardEvent(null,c,false);$.CGEventSetFlags(u,f);$.CGEventPost($.kCGHIDEventTap,u);}`

export const JXA_CURSOR_POSITION = `function run(argv){ObjC.import('CoreGraphics');var p=$.CGEventGetLocation($.CGEventCreate(null));return ''+p.x+','+p.y;}`

export const JXA_SCREEN_INFO = `function run(argv){ObjC.import('AppKit');var s=$.NSScreen.mainScreen;return ''+s.frame.size.width+','+s.frame.size.height+','+s.backingScaleFactor;}`

export const JXA_LIST_APPS = `function run(argv){ObjC.import('AppKit');var apps=$.NSWorkspace.sharedWorkspace.runningApplications,names=[];for(var i=0;i<apps.count;i++){var app=apps.objectAtIndex(i);if(Number(app.activationPolicy)===0&&app.localizedName){names.push(ObjC.unwrap(app.localizedName));}}return names.join(', ');}`

export const JXA_FOCUS_APP = `function run(argv){ObjC.import('AppKit');var t=(''+argv[0]).toLowerCase(),apps=$.NSWorkspace.sharedWorkspace.runningApplications;for(var i=0;i<apps.count;i++){var app=apps.objectAtIndex(i),n=app.localizedName?(''+ObjC.unwrap(app.localizedName)).toLowerCase():'',b=app.bundleIdentifier?(''+ObjC.unwrap(app.bundleIdentifier)).toLowerCase():'';if(n===t||b===t){app.activateWithOptions(2);return 'ok';}}return 'not found';}`

export const MODIFIER_ALIASES: Readonly<Record<string, 'alt' | 'cmd' | 'ctrl' | 'shift'>> = Object.freeze({
  alt: 'alt', opt: 'alt', option: 'alt', cmd: 'cmd', command: 'cmd', meta: 'cmd', super: 'cmd',
  control: 'ctrl', ctrl: 'ctrl', shift: 'shift',
})

export const KEY_CODES: Readonly<Record<string, number>> = Object.freeze({
  '0': 29, '1': 18, '2': 19, '3': 20, '4': 21, '5': 23, '6': 22, '7': 26, '8': 28, '9': 25,
  a: 0, b: 11, c: 8, d: 2, e: 14, f: 3, g: 5, h: 4, i: 34, j: 38, k: 40, l: 37, m: 46,
  n: 45, o: 31, p: 35, q: 12, r: 15, s: 1, t: 17, u: 32, v: 9, w: 13, x: 7, y: 16, z: 6,
  f1: 122, f2: 120, f3: 99, f4: 118, f5: 96, f6: 97, f7: 98, f8: 100, f9: 101, f10: 109, f11: 103, f12: 111,
  backspace: 51, delete: 51, forwarddelete: 117, enter: 36, return: 36, escape: 53, space: 49, tab: 48,
  home: 115, pageup: 116, pagedown: 121, left: 123, right: 124, down: 125, up: 126,
})
