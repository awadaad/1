# Start EditorAI 10.0.4-dev on Windows

1. Send `/stopbot` to an older EditorAI instance and wait for it to exit.
2. Extract the entire **10.0.4-dev Director preview ZIP** into a new local folder. Keep the existing data under `%LOCALAPPDATA%\EditorAI`. Mixing files from two ZIPs breaks verification.
3. On a new PC, run **install_prerequisites.bat**. Skip it if the startup checks already pass. Open **start_v10.bat**. Keep the window open. First launch provisions Python packages and can take several minutes.
4. Existing pairings carry over. If prompted on first setup, enter the token locally and send the private pairing command to your bot. Never share the token.
5. Send a subject. With no saved quality setting, the bot starts with two renders and can use up to four for recovery. In `/menu`, Fast requests one render, Director two and Masterpiece four. A one-off `quality:fast` overrides the saved choice. Send `/status` for progress, `/cancel` to stop an edit and `/stopbot` to exit.

If startup reports a release manifest mismatch, the launcher identifies changed files or line endings. Preserve the old directory and extract the *entire* verified ZIP into a fresh folder. Keep existing projects and credentials in the data folder. Never regenerate checksums to approve a damaged download.

## Try a message

- `Cristiano Ronaldo dark aura 15s vertical`
- `BMW M4 night drive 15s`
- `CIRCA 12s song: Current`
- `CIRCA 12s song: Current from 0:04`
- `subject:"The Edit" cinematic edit 15s`

## Music and timing

An exact recording comes from your Telegram audio upload or an authorized local file. With no timestamp the editor scores sections, rhythm, energy and available reference cues. A timestamp fixes the start. It never substitutes a missing named song. An empty default library uses five EditorAI Originals (four 40-second tracks and the 68-second Breakaway) from the Windows ZIP. For longer edits, add a long enough recording to `%LOCALAPPDATA%\EditorAI\music-library`. An explicit `EDITOR_MUSIC_LIBRARY` overrides the pack. Optional local reference clips for section alignment go in `song-references` under your data folder. The bot checks explicit audio before it searches for footage. If the file cannot be used, it explains what needs to change.

- Use `CIRCA song: "Current" 0:05–0:20` for exactly 15 seconds. Ranges must last 5–180 whole seconds. A single time such as `from 0:05.125` or `@0:05.125` pins the first sample. Quotes protect words in titles like `song: "The Drop"`. The recording must be long enough.
- Without a time, the editor compares windows for audibility, phrase boundaries, energy, drops, repeated passages and the requested mood. It can read a UTF-8 `Track.flac.lrc` or `Track.lrc` next to the file. A `Track.flac.json` sidecar may include `{"artist":"Example","title":"Track","tags":["ambient","minimal"],"hooks":[12.5,35]}`. Hook positions are in seconds. Use material you have permission to edit.
- With Research on, a named local track with an identifiable artist and title may trigger a public YouTube search for timing metadata. Only a single matching title, channel, version and duration with usable replay peaks contributes. Public timing is a hint. No song is downloaded or uploaded for this lookup. If the site is unavailable, the local analysis still runs.
- Set the Windows environment variable `EDITOR_SONG_RESEARCH=local` to disable that public timing lookup. Turn off Research in `/menu` to skip edit-inspiration searches too. Subject-only requests without matching local files can still search for footage.
- Tap **Why this edit?** to see how the selected version was scored. **Faster**, **Smooth** and **Flip aspect** change the last available edit without rewriting your song title. Ratings are bound to delivered videos. The editor uses a chat's own ratings to adjust style, transition and genre preferences once it has enough examples.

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

Only `brand` is required. A clean product treatment with enough labeled, usable footage can assign one distinct angle per cut. Include a hero or reveal clip with room to one side for the closing type. Busy landscape frames use centered copy. Tall portrait frames keep the top of the live shot visible above the closing text. Optional `cta` supplies a closing call to action. Available roles are detail, action, signature, hero, wide, reaction, proof and reveal. Explicit message settings override style and duration. Use `no text`, `no transitions`, `no flashes` or `no sfx` to limit embellishments.

For a logo or wordmark, label its clip `signature`. In portrait conversions the editor protects the central 44% of a wide product signature shot by default. For off-center details, add a top-level entry such as `"framing": {"watch.mp4": [0.46, 0.94]}` to the JSON. The numbers are left and right fractions of the active image. Leave space around the lettering. A wide region can introduce softly shaded margins to keep the original proportions.

## Discovery

Use `/platforms all` for context-sensitive search or select one platform. By default, general and sports edits prioritize TikTok, then YouTube, then Instagram. Luxury and automotive briefs prioritize Instagram. Interview and documentary briefs prioritize YouTube. Concurrent requests can finish in any order. If a provider blocks a search, the remaining allowed providers can still contribute. Check actual provider counts and verification status before relying on coverage.

## Footage and checks

The bot prioritizes exact local files and folders. YouTube search depends on the network and site availability. TikTok and Instagram use public pages, indexed results and the optional `social-catalog.json` under the data directory. Public search can be unavailable or incomplete. Set `EDITOR_SOCIAL_SEARCH=catalog` to limit TikTok and Instagram discovery to the catalog. A catalog is a JSON list of authorized entries. Each entry supplies `platform` (`tiktok` or `instagram`), `id`, a matching official site `url`, `authorized` set to true, `title`, `subject`, `duration` in seconds and `purpose` (`raw` or `reference`). Playback restrictions still apply. Clear footage and music rights before publishing an ad. Only use material you have permission to edit.

## Learn from a delivered video

Reply to the exact preview with a rating or `/result tiktok 5000 75 40`. Replace the values with the actual views, three-second hold percentage and completion percentage. Use `tiktok`, `youtube` or `instagram`. The editor compares at least three examples per group with at least 100 views each, within one chat, platform, category, aspect and similar duration. Explicit choices keep priority. The editor does not sign in to a social account to obtain these figures.

## Verify and roll back

For optional face detection and matching, run **install_face_tools.bat**. This obtains YuNet and SFace directly from OpenCV Zoo, verifies their hashes and saves the applicable licenses alongside them. Existing local face tools remain usable.

Use `py -3.12 -I -B pilot.py --check` from the extracted folder for the offline edit test. First-time package installation requires internet. This does not pair or message Telegram. If a checksum fails, re-extract the full ZIP to a fresh folder. Keep your old installation for rollback. To switch back, send `/stopbot`, wait for shutdown, then start the old launcher.
