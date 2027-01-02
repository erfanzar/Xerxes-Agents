# Call Xerxes from your phone

Tap the **orb** in the **Ask Xerxes** bar at the bottom of the phone app, or in the Xerxes chat's
message box while it is empty.
The full-screen voice scene shows a glowing orb, a state line and short captions. Tap **Start
voice** and allow microphone access. The small **settings gear** holds the Standard/Light picker
and download sizes; choose a tier before starting. The first-call download notice stays visible
until you start a call.

Speak naturally; after a short pause Xerxes answers aloud. The orb reacts to microphone audio
and, in Standard mode, to actual playback levels. Light uses the phone’s built-in voice, whose
PCM levels browsers do not expose, so it uses a speaking-state glow instead. Reduced-motion
preferences disable the rotating/pulsing motion. Captions show what was just heard and the
current spoken sentence. Speak for about a third of a second, or **tap the orb**, to interrupt.

Bottom controls are **Minimize**, **Mute** and the red **End** button. **Minimize** (or Escape)
returns to the screen you were on **without hanging up**. Voice keeps listening and speaking while
you read, type or approve requests. The running call stays in the Ask Xerxes bar on the main tabs
and in a strip at the top of other screens; tap either to return to the orb.
Only **End**, a call error, leaving the app entirely, or hiding the browser tab for 60 seconds
releases the microphone and models. The bar and the strip have their own End button.

The supervisor’s ordinary model must already be configured and the phone must be connected
to the Hub over HTTPS. Speech is recognized by **Built-In ASR on your Mac**, so the Hub must run from
the Xerxes app on a Mac. No speech-provider key is needed. Only the Hub owner can use voice, and it
needs a direct connection to the Hub: the encrypted relay never carries audio.
The browser needs AudioWorklet, Web Workers and WebAssembly. Browser/device support and
real-time performance vary; Light is recommended for low-memory phones.

## Downloads and memory

- **Standard:** approximately 95 MB once: Silero VAD v5 (fp32, 2.2 MB), Kokoro-82M q8, and the
  English `af_heart` voice.
- **Light:** approximately 2 MB once: Silero VAD v5. Replies use an
  **installed local English phone voice**. If there is no local English voice, install one in
  the phone’s speech settings or use Standard; network speech-synthesis voices are refused.

The picker shows exact model-download totals reported by the Hub. These are download sizes,
not peak RAM: inference needs additional working memory. Devices reporting less than 4 GB of
RAM default to Light. You can choose either tier. If Kokoro cannot initialize, the call switches
to Light and displays one notice. Both models run on single-threaded WASM. No speech recognition
model is downloaded to the phone.

Models load only when you start a call. The Hub downloads and verifies pinned files once;
the phone then downloads them from that same Hub. Transformers.js caches model files in the
browser after the first call. Clearing site data, browser storage eviction or a new model
revision requires another download. The app shell service worker does **not** precache models.
Before a call the phone checks which model files are already in its browser caches. If all of them
are there, the call view shows **Starting voice** while it loads them into memory, with no
download. Otherwise it shows **Downloading voice (X of Y MB)**, where Y counts only the files that
are still missing. On the first call the app asks the browser to keep this storage
(`navigator.storage.persist()`). That makes eviction less likely, but the browser may still
refuse.
The ONNX runtime and phonemizer are also served/bundled locally; no third-party origin is
contacted by the phone. A missing model route or disabled/unavailable Hub model store is
reported in the call view rather than silently contacting another server.

## What is sent and spoken

Turn detection and speech generation run on the phone. Silero VAD has its own small worker so the
voice that reads replies cannot stall turn detection or barge-in. When you finish a sentence, that
clip (at most 30 seconds of 16 kHz audio) goes to your Hub over HTTPS, and Built-In ASR on the Mac
turns it into text. The Hub checks that the sender is the signed-in owner, keeps the audio in memory
only while it is recognized, and never writes the audio or the text to its logs. The language is
detected automatically: English, Persian and any language downloaded in Desktop under
**Settings → Voice**.

The recognized text is then submitted as a normal voice-source message to the Xerxes supervisor.
Transcripts and full replies remain in the normal chat thread. This is hands-free: recognized text
is sent without an additional Send tap. The hold-to-talk button uses the same recognition but only
fills an editable draft.

VAD uses 16 kHz audio, waits at least 250 ms to recognize speech, retains 200 ms of pre-roll,
ends after 700 ms of silence and caps utterances at 30 seconds. After 120 seconds without a
reply, the call says “Xerxes is still working; I'll read the reply when it arrives” and returns
to listening without unloading models or replaying the message. A matching late reply is still
spoken unless you have started speaking again. Replies are matched by causal message ID;
older Hubs use the next new non-wake supervisor reply. Autopilot/Watch wake messages are ignored.
The microphone queue drops old frames rather than ending a call when busy. A VAD worker that
fails to answer for 10 seconds ends the call with a specific error.

If your Mac cannot be reached or cannot recognize a clip, that utterance is **dropped**, the call
shows the reason and keeps listening, and you can say it again. There is **no other recognizer to
fall back to**, so a failure is never hidden. A call does not start when the Hub cannot recognize
speech at all.

If Kokoro stops answering, its worker is replaced and that reply stays in the thread unspoken. Three
failures in a row, or a replacement that fails or takes more than 30 seconds, end the call with an
error. Late results cannot submit a transcript or restart a call after hang-up.

Code blocks, URLs and Markdown markup are omitted from speech. Long replies are shortened to
4,000 characters, spoken in bounded sentences as audio becomes ready; the complete response
stays on screen. Interrupting cancels local playback and pending synthesis, **not** the task or
supervisor run. Permission approvals remain human-only and are never answered by call mode.

## Inspect what speech recognition actually heard

If recognition is inaccurate, open the voice **settings gear** and enable **Keep last utterance
for debugging**. It is **off by default**; only that preference is remembered in localStorage.
After the next utterance, the settings panel shows the raw transcript, exact duration/sample
count, unnormalised peak and RMS levels (1 = full scale), and VAD start/end offsets. Offsets
are measured from the beginning of the captured clip: start includes the retained pre-roll;
end is exclusive and excludes the trailing silence used to finish the turn. The audio itself
still contains both pre-roll and trailing silence, exactly as passed to transcription.

**Play** uses Web Audio to play those original 16 kHz Float32 samples without normalising or
re-encoding them. It interrupts reply speech and temporarily mutes the live microphone so the
clip cannot trigger another voice turn; stopping/finishing playback restores an unmuted mic if
it was unmuted before. Use headphones to inspect quiet speech, clipping, noise or cut-off words.
**Save WAV** creates a 16-bit, mono, 16 kHz PCM WAV locally. On phones supporting file sharing it
opens the system share sheet so you choose the destination; otherwise it downloads
`xerxes-utterance.wav` and revokes the temporary download URL afterwards. Cancelling the share
sheet does not start a download. WAV conversion quantises/clips to 16-bit PCM; Play and the
reported levels use the untouched Float32 model input.

Only the **last utterance**, at most **30 seconds** (480,000 Float32 samples, about 1.9 MB), is
retained in memory. A new utterance replaces it; **End**, a call error, turning the toggle off,
or reloading/leaving the app clears it. Turning the toggle off during transcription cannot
restore that clip when recognition finishes. This debugging copy is never put in localStorage,
browser caches, the chat thread, logs or an upload. Only you can explicitly export it with
Save WAV; recognised text still follows the normal chat behaviour described above.

## Troubleshooting

- **Hub does not support call models:** update the Hub and phone bundle together. No runtime
  or deployment is restarted automatically.
- **Call models unavailable/disabled:** ask the Hub owner to check its voice-model setting,
  storage and upstream download access. Retry the call after that is resolved.
- **Could not reach your Mac:** check that it is awake, Xerxes is running and the phone is connected,
  then say it again.
- **This Hub cannot recognize speech:** the Hub must run from the Xerxes app on a Mac. Update Xerxes
  there if it is older than this feature.
- **Voice needs a direct connection:** pair the phone over Tailscale instead of the relay.
- **Microphone/audio blocked:** use HTTPS, allow microphone access, and tap Start again.
  Keep the phone app visible. Headphones reduce speaker echo and accidental interruptions.
- **Too slow or out of memory:** choose Light, close other tabs, or use ordinary push-to-talk.
- **Light cannot speak:** install a local English voice. Cloud/network voices are not used.

Real-phone checks still needed for any new browser/device: microphone permission and autoplay,
echo cancellation, VAD sensitivity in noise, WebGPU/WASM compatibility, warm-cache behavior,
peak memory, sustained inference speed, barge-in latency and background-tab suspension.
