# EditorAI 10.0.4-dev · Windows Director preview

[Start here](START_HERE.md) · [Changes](CHANGELOG.md) · [Limitations](KNOWN_ISSUES.md)

To run the development snapshot, send `/stopbot` to any running installation
and wait for shutdown. Extract the **whole** trusted preview ZIP. On a
fresh PC run `install_prerequisites.bat` first. Then open **start_v10.bat**
under your usual Windows account. Leave its window open while editing.

The first launch installs the editor and speech environments from this copy's
dependency lists. Allow time and disk space for downloads. Existing pairing,
preferences, outputs and the job queue are shared with the managed installation.
For a new bot enter its token only at the hidden local prompt and send the
displayed pairing code privately. Wait for the pilot startup message, then
send a subject with optional style, length or song instructions. Use `/status`
for progress and `/stopbot` before switching back to the managed launcher.

The pilot runs in the foreground without GitHub sign-in or release discovery.
`/versions` reports its manifest ID. Version switches are disabled in this
mode. Each distinct manifest creates a separate runtime. This snapshot reports
engine 10.0.4-dev. Checksums detect damaged files and do not authenticate the
download. Use an unmodified trusted ZIP. Engine/version readiness is distinct
from actual owner GPU/Telegram execution and expert-human preference.

For a local test before pairing, run `py -3.12 -I -B pilot.py --check` from
the extracted directory. This provisions missing runtimes, checks dependencies
and renders two synthetic cuts with AI off. It does not contact Telegram.

## What happens when you send a name

1. EditorAI checks for a matching file or subject folder under `input`. A folder may include `brand.json` with approved text, shot roles, framing and a default style. A requested recording must decode and cover the requested duration before the editor starts remote footage acquisition.
2. For web discovery, All prioritizes TikTok, YouTube and Instagram in that order for general briefs. The topic can move Instagram or YouTube to the front. The first requests run concurrently. Select a single provider with `/platforms`. Platforms can limit or block public requests. The bot reports incomplete coverage and uses actual local files when supplied.
3. The editor weighs the brief, measured examples and the music. A caption can suggest a style. Only analyzed footage supplies measured editing patterns. It uses low-resolution observations to compare alternate shot assignments where possible, then renders and checks the finalists.
4. The bot sends a preview and keeps the master on the PC. Tap **Why this edit?** to see the winning choices. Review identity, text and rights before posting. Technical checks cannot predict audience preference.

Use `/diagnostics` to check the launcher or model, `/status` for progress, and `/cancel` to stop the active job. If local inference is unavailable, the editor can use the technical checks without Qwen visual review. Use `/ai on` once the model is available. See [the comparison protocol](evaluation/README.md) for controlled evaluation.

**Launcher choice.** Run `start_v10.bat` for this extracted preview. The [managed launcher](UPDATES.md) uses its own build selection and may run another version. Stop one installation completely before starting the other.

## Rating delivered previews

Send a score from 1 to 5 for the latest delivered preview, or reply directly
to an older video. A queued upload becomes eligible only after Telegram
acknowledges it. An explicit reply to an unrelated message cannot rate a video.
The bot tracks up to 100 pending ratings for verified previews per chat.

Try `3 too slow`, `2 too fast`, `2 no flashes` or `3 no glow`. Repeated
corrections among the last eight ratings can adjust future automatic edits.
Two more faster than slower requests (or the reverse) set pace. Two matching
effect exclusions suppress that effect. Explicit settings take priority.
Use `/feedback` to see active corrections. `/style reset` clears corrections
**and reference edits**. It leaves rating history and queued settings intact.

If you publish an edit, you can reply to its exact preview with `/result instagram 5000 75 40`. This records 5,000 views, 75% still watching at three seconds and 40% finishing. Feedback is optional and self-reported. The bot compares like-for-like clips in this chat only.

## Telegram briefs

- `Keva Mist edit` uses the full subject name. The editor checks available occupation and footage evidence. When those are inconclusive, music and motion can guide the edit.
- `Transit dark cinematic aura edit 8s vertical no flashes from start` requests aura, reduced shake, a dark grade and portrait output. The last primary style before “edit” wins. An explicit `preset:drill` takes precedence unless excluded.
- `Transit hard edit 12s song: Artist - Sad Edit from 1:05.125` keeps the title and starts at 65.125 seconds. Put style and effect requests before the song.
- `subject:"The Edit" smooth edit` protects names containing command words. Put the literal subject first.

“Hard edit” and “velocity edit” select velocity. Smooth, sad and emotional edits use the cinematic preset. “No aura” disables the aura effect and excludes that preset. “No flashes” suppresses generated flash transitions, flash hits and title strobes. Source footage and abrupt cuts can still flash.

Individual artist names no longer trigger dedicated presets automatically.
The editor uses available occupation, footage and music evidence to choose a
direction. Explicit presets remain available through the preset option. Use
literal subject syntax when a name contains an option word.
Shot roles use the inferred subject category. When the category is unknown,
the editor uses general motion-based roles.

Generated titles are optional. The editor asks the local model to avoid
unsupported factual claims, checks their length and rejects numbers absent
from the subject and transcript. This cannot verify every claim.

The standard is **landscape 1920×1080 (16:9), 60 fps**. New jobs default
to landscape, including Auto without a selected portrait template. Use
`/format vertical` to save a portrait preference or add `vertical` (or
`9:16`) to one brief. An explicit saved or per-job landscape/vertical
choice takes precedence over templates. `/format auto` allows an explicitly
selected portrait template to supply the portrait aspect; ordinary inspiration
and learned style profiles cannot change it. Existing saved vertical choices
are preserved. The CLI accepts `--format landscape|vertical|auto`.
When the local model is available, it can suggest a preset,
pace and palette from the brief and observed footage. Explicit style, pace and
effect exclusions remain in control. A model suggestion uses only supported
settings and is reused across candidate renders.

For unfamiliar descriptions, the local model may separate trailing style words
from the subject before search. Two matching answers and an exact split of the
original name are required. Use the literal subject syntax when a name could
be mistaken for a style. Without a trusted identity reference the editor can
continue, but it marks the output as unverified. Review the footage.

The local render history shows the category, its source, preset and palette.
For close trials, visual review compares the same sheets in both orders.
If the model changes its mind or abstains, the technical score decides.
See [offline profiling](evaluation/README.md) to measure a generated test run.

Accepted edit and study jobs are stored locally until they finish. After a
process crash, the editor requeues unfinished jobs when it starts again.
A restarted job begins again, and a crash immediately after delivery can lead
to a duplicate delivery. Keep enough free disk space for the local queue.

The updated launcher acknowledges ordinary Telegram updates after the editor
handles them. The editor records each submitted job and its update ID together.
If the handoff is repeated after a restart, it will not queue that job twice.
This applies to the updated launcher and engine together.

If a Telegram preview upload fails, the editor keeps a copy locally and
retries while the bot is running. Retries continue after restart. The /status
command shows how many previews are waiting. The original HQ video stays in
the edits folder. A lost upload acknowledgement can lead to a duplicate.

## Telegram music and progress

Send `Transit 15s song: Artist - Title` for automatic section choice. Append `from 1:05.125` or `from 65.125s` for a precise offset into that recording. Use `from the start` for zero. If the remaining music is too short, request an earlier start or shorter duration. For a particular master, upload the audio first and send `Transit 15s from 1:05.125`. Save a default with `/song Artist - Title from 45s`. A one-off time or `best part` overrides the saved offset. Check with `/song` and clear with `/nomusic`. Use `/status` for stage and elapsed time, and `/cancel` to stop the active job. Restart the launcher for updates. Check the active version with `/versions`.

## Local data

Keep the existing `%LOCALAPPDATA%\EditorAI` folder. Masters are in `edits` and trial history is in `.editor_cache\dashboard.html`. Keep your token and pairing code private. Only process media you have permission to edit. Public discovery does not clear rights.

## Local verification

Use Python 3.12 and FFmpeg with ffprobe, libx264 and AAC on PATH. In a virtual environment run

    python -m pip install -r requirements.txt
    python launch.py --doctor
    python -m unittest discover -s tests
    python reference_benchmark.py
    python benchmark.py

The benchmark creates and removes its own test pattern, pulse track and render files. It requires no accounts. For a licensed local input, the CLI also accepts

    python editor_ai.py clip.mp4 --music song.wav --mode montage --length 15 --noinspo --out edit.mp4

The CLI uses the project directory unless EDITOR_DATA is set. The normal AI path needs a local Ollama installation. EDITOR_AI=off is an explicit diagnostic mode. It does not disable online media discovery. With `EDITOR_CANDIDATES` unset the editor starts with two full alternatives. It can test a third or fourth only for a verified objective rescue opportunity (actual retained story evidence/clean alternate output slots) or exactly byte-identical completed masters. An explicitly set `EDITOR_CANDIDATES=1–4` retains that fixed count; talk and direct templates keep their single-plan behavior. Technical gates are not aesthetic acceptance; extra candidates do not prove human preference. EDITOR_FPS defaults to 60. See [model setup](MODEL_REGISTRY.md) and [test results](BENCHMARKS.md).

## Automatic song picker

Put authorized recordings in the `music-library` subfolder of `EDITOR_DATA` or set `EDITOR_MUSIC_LIBRARY`. The Windows ZIP includes five original recordings for an empty default library. A named track must match an available recording. Public usage and replay metadata can inform selection. Audio comes from your library, a Telegram upload, the approved source or an original track.

Use `/nomusic` to clear saved music, `/automusic on` to enable selection and `/automusic off` to disable it. See [music and timing](START_HERE.md#music-and-timing) for offsets, lyrics, hook markers and research settings.

## Windows prerequisite installer (development checkpoint)

Run `install_prerequisites.bat` from a fully extracted project folder. It uses
Windows Package Manager (App Installer) to install missing Python 3.12 x64,
Git, GitHub CLI, FFmpeg, Deno and Ollama. It accepts their WinGet package and
source agreements and may trigger Windows installer prompts. Existing working
programs are left alone. Downloads require internet access and disk space.

Then use `setup_editor_bot.bat` for the existing managed installation and
Telegram pairing. That launcher fetches **published builds**, so it does not
install the experimental v10 development branch. Python libraries are installed
into separate managed environments. Ollama weights must already be installed:
normal edits never automatically install Ollama or pull a new model. Install an
approved local tag explicitly before requesting model-assisted edits. The editor
verifies the selected local model files and reports availability separately from
actual inference evidence. GitHub CLI may need authentication for the existing
updater. The prerequisite installer does not install or update NVIDIA drivers.

To check external programs without installing them, run
`py -3.12 windows_prerequisites.py` in a Windows terminal. Native Windows
execution, package downloads, GPU inference and live Telegram remain unverified.

### Growing reference intelligence (v10 development)
The editor grows a private searchable SQLite reference index automatically
during inspiration research. It stores metadata and compact measured technique
profiles, not a local collection of videos. Relevant, creator-diverse examples
are retrieved per brief; a rotating style query expands coverage. A bounded
visual-only sample is read into temporary memory only for explicitly permitted
reference metadata. No external soundtrack is fetched by this research path.
To include authorized local audiovisual references, use
`EDITOR_REFERENCE_LIBRARY` or the `reference-library` subfolder of EDITOR_DATA.
The editor reads the existing files, saves their measurements once by content
hash and does not copy them. Metadata-only records and measured profiles are
separate. Missing audio timing is not guessed. Popularity is a retrieval signal,
not proof of creative quality; actual model and blind preference tests remain
required.

Online footage and references are sampled as video-only; if original dialogue
or audio is important, provide the authorized local or uploaded clip. The
software never substitutes an unavailable named song with a different one.

### Import reviewed visual references without retaining videos

The offline CLI accepts a reviewed JSON manifest of relative video-only
files, e.g. one entry with `file`, `title`, `credit`, `url`, `rights_url`,
`license`, `tags` and `approved_visual_only: true`. Review usage rights and
confirm the exact file contains no soundtrack before acquiring it. Run:

    python evaluation/curated_corpus.py manifest.json --data /path/to/EditorAI-data --model qwen3-vl:8b

Use the same data directory as the editor. Omit the model for numeric-only
analysis. Place the reviewed files in a disposable directory if desired;
the command does not copy or delete them. The index retains compact
measurements, source hash, URLs, creator and sampled time ranges. Longer
works are sampled, not watched in full; no claim about music or taste.

The development snapshot includes a small bundled seed of 22 measured
silent visual references (13 have visual-model observations; nine are numeric-only) (`studio/reference_seed.json`). When running
the real CLI or Telegram engine, it adds missing profiles to the selected
data directory automatically; it does not download the source videos.
Per-record provenance identifies the actual measurement and model-observation
runs separately. No-pace samples retain their measured visual evidence without
forcing the pacing prior. These works are not a benchmark of elite human quality
or musical synchronization.

Optional: [discover genre-specific public edit candidates](DISCOVERY.md) without fetching videos. Discovery results are not measured editing references.

[Original software stack and completion checklist](SOFTWARE_STACK.md).

Optional private reference evidence: see [Telegram evidence commands](TELEGRAM_EVIDENCE.md).
