# Instructions for coding agents

For AI coding tools working in this repo (Claude Code loads this file through `CLAUDE.md`; Codex, Cursor and
others read `AGENTS.md` directly), and for any person joining in. `README.md` explains the product and how it
works. This file explains how to change it without breaking it.

## The project in one minute

**ClipIt Verified** cuts a player's highlights out of full game film and gives every clip a signed, checkable
link back to the original footage, so a recruiter can trust the reel. It is an entry for **Cosmo Hacks 2026,
High School division**. Build window: **Dec 19, 2026 to Jan 18, 2027, 4:00 PM CST**.

Two things follow from that:

- **Judges read the public commit history.** Commit small and often, with messages that say what changed and why.
- **The student has to explain every file to a judge.** Simple code that can be explained beats clever code.

The `Status` list in `README.md` says which milestone is done. What comes next is at the bottom of this file.

## Commands

| Command | What it does |
| --- | --- |
| `make setup` | Makes `backend/.venv` and installs both halves (once) |
| `make demo` | Draws the demo game and runs it through the whole pipeline (once, one to three minutes) |
| `make dev` | API on http://localhost:8000 and website on http://localhost:3000 |
| `make check` | Lint, tests and a production build. **Run it before every commit** |
| `cd backend && .venv/bin/pytest -q tests/test_m5_reel_check.py` | One test file |
| `cd backend && .venv/bin/ruff check .` | Python lint only |
| `npm --prefix frontend run lint` | Website lint only |

Use `backend/.venv/bin/python`, not the system Python. There may be no system ffmpeg: always get its path from
`media.ffmpeg_exe()`. There is no ffprobe.

To try things by hand, start the API with `CLIPIT_STORAGE` pointing at a temporary folder. `storage/` holds the
owner's real films, reels and signing key: don't experiment in it, and never delete anything there.

## Where things are

The backend (`backend/clipit/`) is a pipeline. Each step saves its result, so the next one never repeats it.

| Step | Files | Saves |
| --- | --- | --- |
| Upload, pick your player | `videos.py`, `uploads.py`, `hashing.py`, `detect.py` | `videos/<id>/source.*`, `meta.json`, `selection.json` |
| Read the whole film once (slow) | `detection_pass.py`, `bytetrack.py`, `camera.py`, `jersey.py` | `detections.json.gz` |
| Follow one player (instant) | `tracking.py`, `lookalikes.py`, `track_repair.py`, `track_api.py` | `anchors.json`, `track.json` |
| Find the plays | `play_scores.py`, `plays.py`, `audio.py`, `plays_api.py` | `plays.json` |
| Cut the reel | `overlays.py`, `reel_render.py`, `reels_api.py` | `reels/<id>/reel.mp4`, `reel.json` |
| Blur the others, if asked | `blur_plan.py`, `blur_render.py`, `reel_files.py` | `track.json`, `blurred-reel.mp4`, `blurred-source-<n>.mp4`, `blurred-thumb.jpg` |
| Sign it | `fingerprint.py`, `title_card.py`, `manifest.py`, `signing.py` | `manifest.json`, `manifest.sig`, `source-<n>.mp4` |
| Check a copy | `upload_frames.py`, `reel_check.py`, `reel_walk.py`, `reel_compare.py`, `moments.py`, `reel_judge.py`, `verify_api.py` | nothing: the upload is deleted |

The demo (`demo/` and `demo_api.py`) draws a made-up game and calls the same functions as the website. It saves
`demo/demo.json` last, so a half-built demo never shows up.

Shared by all of them: `storage.py` (every file read and write), `jobs.py` (slow work in the background),
`errors.py`, `scratch.py`, `media.py`.

The website (`frontend/src/`): pages in `app/`, everything on them in `components/`, API calls and types in
`lib/api.ts`, `lib/verifyApi.ts` and `lib/demo.ts`, pure math in `lib/*Math.ts`. The check page and the home page
share one hook, `lib/useReelCheck.ts`, so the demo always runs the real check.

## Rules that never bend

1. **Never commit videos, model weights or keys**, and never commit `.env` files. Look at `git status` before
   every `git add`. Tests make their own tiny videos, so no real footage is ever needed.
2. **No GPU, no paid APIs.** Everything must run on a Mac laptop. A 10-minute 720p film should process in under
   10 minutes.
3. **What a person typed never reaches ffmpeg**, not in an argument and not in a filter. Names are drawn into a
   picture with Pillow (`overlays.py`), and ffmpeg only sees the finished PNG.
4. **Errors are plain words.** Raise `FriendlyError` in a job or `HTTPException` in an endpoint. Never show a
   path, ffmpeg output or a traceback: job records are public.
5. **A film id opens the whole game, so treat it like a password.** Reel ids are public. Nothing you can reach
   with only a reel id (a reel, its verify page, a check) may reveal the film's id. The one exception is the
   drawn demo game: `demo_api.py` gives out its id on purpose, because nobody real is in it.
6. **The signing key is made once.** If it is missing but signed reels exist, stop with a clear error. A new key
   would make every old reel look tampered with. Never print, log or return the private key.
7. **Never sign the same reel twice, and never edit a signed manifest.**
8. **Say only what is proven.** ClipIt proves that a clip matches the film somebody uploaded. It doesn't prove
   the film is real, and it doesn't check the sound. Don't write "fake" or "100% real" in the app or README.

## How the code is written

- Readable at a high-school level: small functions, whole words for names, one job per file.
- Comments are short and say **why**. The code already says what.
- Keep files under 400 lines (500 is the hard limit). Split by job, not by size.
- Math and decisions are pure functions with no files, video or network (`tracking.py`, `plays.py`,
  `reel_walk.py`, `moments.py`, `reel_judge.py`). Thin `*_api.py` files do the reading, writing and HTTP. That is
  what makes them testable.
- Check input where it enters (the endpoint), then trust it inside.
- Python: type hints, lines up to 110 characters, ruff clean. TypeScript: no `any`, eslint clean.
- Change only what the task needs, and match the file you're in.

## Backend: things that will bite you

- **Frame `i` is on screen from `i / fps` until `(i + 1) / fps`.** Use `media.frame_index_at` (it rounds down).
  OpenCV's own seek-by-time rounds to the nearest frame and lands one frame late.
- Phone films can have an uneven frame rate. Don't work out a frame's time from its number in a file you didn't
  encode yourself; read its timestamp.
- Write files with `store.open_write` or `store.write_json`: they write a temporary file and rename it, so nobody
  ever reads half a file. Put half-made files in `scratch.scratch_dir`.
- Only one background job runs at a time, on purpose: YOLO already uses every core. A job must call
  `report(progress, message)` often, because that is also where it notices the server is stopping.
- Every part of a reel must be encoded with the same settings, or ffmpeg's `concat` breaks playback.
- **Jersey color tells the team, not the player.** Don't make `tracking.py` guess more often to raise "Found you in
  N%": on real film those guesses were teammates. A gap is an honest answer, a wrong box isn't.
- **Every picture that people with only a reel id can open goes through `reel_files.public_name`.** It picks the
  blurred file, and a missing one is a 404. Never fall back to the unblurred file, and never add a second way to
  get a reel's pictures. The one exception is in the signed record: pictures of 16 x 16 gray squares (`moments.py`),
  too coarse to recognize anybody. Don't make them bigger.
- The drawn demo and the synthetic tests are much easier than a real game. Before you change a number in `detect.py`,
  `bytetrack.py`, `lookalikes.py` or `tracking.py`, measure it on labelled real film too (README, "Tested on real
  film"). One film proves nothing: saving it again can move the result by 10 points. Use many slightly changed copies.
- **`make check` never runs the real YOLO, so it can't see that `make demo` broke** (it happened once, for a day). After a
  tracking change, build the demo in an empty folder too: `CLIPIT_STORAGE=/tmp/clipit-demo make demo`.

## Website: things that will bite you

- **This is Next.js 16 and React 19. Read `frontend/AGENTS.md` and the guides in
  `frontend/node_modules/next/dist/docs/` before writing any Next code.** What you remember may be out of date.
  Leave the generated blocks in `frontend/AGENTS.md` alone.
- `params`, `searchParams` and `cookies()` are promises, and whatever awaits them must sit inside `<Suspense>` or
  the build fails. Copy the pattern in `app/v/[reelId]/page.tsx`: a small async server component reads the id and
  passes it down as a prop.
- **Don't call `useParams()` in a component.** Next keeps recent pages alive but hidden, and a hidden page would
  read the id of the page on screen.
- Hidden pages keep playing sound, so every `<video>` needs `usePauseWhenHidden`.
- `Date.now()` and `Math.random()` aren't allowed in server components. Read `localStorage` after the component
  has mounted, never while rendering.
- Every screen needs a loading state, an empty state and an error state in plain words, and must work on a phone.

## Verification: the part that must not get weaker

- Never ask "does this frame look like **some** moment of the game?". A fixed camera makes moments a second apart
  look almost the same. Only ask "does it look like the moment the signed manifest says it is?".
- **A frame has to pass two tests:** the phash (is it this place?) and the tiny pictures in `moments.py` (is it this
  moment?). Reels signed before January 2027 have no tiny pictures. They keep the old check and are never signed again.
- Every frame of the copy is compared, and all glitches share **one** allowance (`reel_judge.py`). Two
  allowances that each look harmless can be added up by somebody who wants to hide something.
- The numbers (how many bits may differ, how many frames may fail) were **measured** on honest copies and on
  forged ones. If you change one, measure both again and update the comment and the README.
- There are two ways to be wrong, and both matter. Calling an honest copy altered accuses a real athlete. Calling
  a forged one verified breaks the whole promise. When the checker can't tell, it should say so.
- `/check` opens files from strangers. Keep the size, length and "two at a time" limits.

## Tests

- `backend/tests/` uses small synthetic videos (moving colored rectangles made with OpenCV). `conftest.py` blocks
  the real YOLO model, so patch `detect.detect_people` instead.
- **For a bug, first write a test that fails, then fix it.**
- `test_m5_spec_*.py` were written from the project spec, not from the code. If one fails, fix the code. Never
  loosen a test to make it pass.
- `make check` can't see the page. For website changes also open it in a browser, at phone width too.

## Workflow

1. Read the files you're about to change, and their tests.
2. Make one small change with its test.
3. `make check` must pass.
4. Commit: one line that says what changed for the user, then why, if it isn't obvious. No `Co-Authored-By`
   lines; AI help is disclosed in the README's "AI use" section.
5. After each milestone: tick it in the README, update "How it works" and "Honest limits", push to `main`, and
   tell the owner what to test by hand.

Ask the owner before you rewrite history, delete anything in `storage/`, add a dependency, or change what a verdict
means.

## Next

All six milestones and the blur are built. What is left is **more real film**. Four films in three sports were measured,
two of them whole games that went through every step, plus shaken and repainted copies of the short ones (README, "Tested
on real film"). Still untested: basketball in another gym, other sports, a slow upload over a real network, and HDR phone
film in a finished reel. Over all films, the most common mistake left is a teammate in the same jersey (in the
whole basketball game, opponents were about as common). Write down what goes wrong before changing numbers.

When you score a track, count the moments when YOLO missed the player but ClipIt shows a box. That box is usually on
somebody else, and leaving those moments out made the numbers look twice as good as they were.
