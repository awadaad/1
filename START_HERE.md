# Start EditorAI 10.0.1 on Windows

1. Send `/stopbot` to an older EditorAI instance and wait for it to exit.
2. Extract **EditorAI-10.0.1-Windows.zip** into a new local folder. Keep the existing data under `%LOCALAPPDATA%\EditorAI`. Mixing files from two ZIPs breaks verification.
3. On a new PC, run **install_prerequisites.bat**. Skip it if the startup checks already pass. Open **start_v10.bat**. Keep the window open. First launch provisions Python packages and can take several minutes.
4. Existing pairings carry over. If prompted on first setup, enter the token locally and send the private pairing command to your bot. Never share the token.
5. Send a subject. Use `/menu` to select Quick for one render, Director for two with recovery if needed, or Masterpiece for four. Send `/status` for progress, `/cancel` to stop an edit and `/stopbot` to exit.

## Try a message

- `Cristiano Ronaldo dark aura 15s vertical`
- `BMW M4 night drive 15s`
- `CIRCA 12s song: Current`
- `CIRCA 12s song: Current from 0:04`
- `subject:"The Edit" cinematic edit 15s`

An exact recording comes from your Telegram audio upload or an authorized local file. With no timestamp the editor scores sections, rhythm, energy and available reference cues. A timestamp fixes the start. It never substitutes a missing named song. An empty default library uses four 40-second EditorAI Originals from the Windows ZIP. For longer edits, add a long enough recording to `%LOCALAPPDATA%\EditorAI\music-library`. An explicit `EDITOR_MUSIC_LIBRARY` overrides the pack. Optional local reference clips for section alignment go in `song-references` under your data folder. The standard GitHub source archives omit music.

## Run a private campaign

Put your authorized videos in `%LOCALAPPDATA%\EditorAI\input\CIRCA\`. Send `CIRCA` to prioritize those files. For an ad, add a UTF-8 file named `brand.json` in the same folder. Replace the example with approved copy and your filenames.

```json
{
  "brand": "CIRCA",
  "product": "SERIES 01",
  "tagline": "Time, in detail.",
  "category": "product",
  "style": "luxury_reveal",
  "accent": "#DFC190",
  "length": 15,
  "shots": {"macro.mp4": "detail", "watch.mp4": "hero", "end.mp4": "reveal"}
}
```

Only `brand` is required. Optional `cta` supplies a closing call to action. Available roles are detail, action, signature, hero, wide, reaction, proof and reveal. Explicit message settings override style and duration. Use `no text`, `no transitions`, `no flashes` or `no sfx` to limit embellishments.

## Footage and checks

The bot prioritizes exact local files and folders. YouTube search depends on the network and site availability. Instagram and TikTok use the owner's optional `social-catalog.json` under the data directory. Clear footage and music rights before publishing an ad. Only use material you have permission to edit.

For optional face detection and matching, run **install_face_tools.bat**. This obtains YuNet and SFace directly from OpenCV Zoo, verifies their hashes and saves the applicable licenses alongside them. Existing local face tools remain usable.

Use `py -3.12 -I -B pilot.py --check` from the extracted folder for the offline edit test. First-time package installation requires internet. This does not pair or message Telegram. If a checksum fails, re-extract the full ZIP to a fresh folder. Keep your old installation for rollback. To switch back, send `/stopbot`, wait for shutdown, then start the old launcher.
