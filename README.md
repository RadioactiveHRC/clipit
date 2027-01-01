# ClipIt Verified

**Highlight reels a recruiter can actually trust.**

Built for Cosmo Hacks 2026 (High School division).

## The problem

In 2026, some athletes started [doctoring their highlight videos with AI tools](https://frontofficesports.com/article/ai-enhanced-college-sports-recruiting-reels-football/).
Scouts say they can still spot most of it, like a runner who crosses the same yard line twice. But checking takes
time, small programs have the least of it, and the tools keep getting better. It also hurts honest athletes, whose
best play can look suspicious too.

When coaches doubt a clip, they open the full game film. ClipIt makes that step one click.

## What ClipIt does

1. You upload full game film and click on yourself.
2. ClipIt follows you through the game, finds your biggest plays, and cuts a highlight reel.
3. Every clip gets a signed, checkable link back to the original footage. Anyone can open the link, or
   upload a reel to check it, and see exactly where each clip came from in the full game.

![ClipIt checks a copy of a reel. The title card and all three clips match, but 4 seconds in the middle, a goal, are not part of the signed reel.](docs/check-result.jpg)

*The demo: a game drawn by code, and a copy of its reel with one goal that never happened. ClipIt finds the 4 seconds.*

## Try it (Mac, no GPU needed)

You need git, Python 3.11 or newer, Node.js 20.19 or newer, about 2 GB of disk space and an internet connection for
the setup. You don't need any footage.

```bash
git clone https://github.com/RadioactiveHRC/clipit.git
cd clipit
make setup   # installs everything into this folder (a minute or two)
make demo    # draws a made-up game and turns it into a signed reel (once, one to three minutes)
make dev     # starts the website on http://localhost:3000 and the API on http://localhost:8000
```

Then open http://localhost:3000. The home page plays a copy of the demo reel with a goal in it that never happened.
Try to find it, then ask ClipIt.

- `make setup` prints warnings from npm about eslint versions. They are harmless.
- If your `python3` is too old, name a newer one: `make setup PYTHON=python3.13`.
- If port 3000 is taken: `PORT=3001 CLIPIT_FRONTEND_ORIGIN=http://localhost:3001 make dev`. If port 8000 is taken:
  `NEXT_PUBLIC_API_URL=http://localhost:8001 make dev API_PORT=8001`.
- `make check` runs every check: ruff and eslint, the tests and a production build. It takes a few minutes. Run it
  before every commit.

## Status

- [x] Milestone 1: monorepo scaffold
- [x] Milestone 2: upload + pick your player
- [x] Milestone 3: player tracking
- [x] Milestone 4: play detection + reel
- [x] Milestone 5: signed verification
- [x] Milestone 6: demo mode + polish
- [x] Tested on real game film, and fixed what broke
- [x] Other players blurred on public verify pages

## How it works

### 1. Upload and pick your player

- The upload is streamed to disk in 1 MB pieces while a **SHA-256 fingerprint** is computed. That fingerprint identifies
  the exact original file: change one byte and it changes completely. Every clip ClipIt makes is later tied back to it.
- ClipIt grabs the frame at 0:02 and runs **YOLO** (the smallest model, `yolo11n`, on the CPU) to box every
  person. The frame is shrunk to 960 px wide first, which is faster and still finds almost every player.
- You tap the box around you. If you're not in that frame, jump to any later moment and try again.
- The YOLO weights (about 5 MB) download automatically into `storage/models/` the first time.

### 2. Follow you through the whole game

Tracking runs in two stages. The slow one runs once; the fast one re-runs every time you fix the track.

```mermaid
flowchart LR
    V[Game film] --> A["Stage A, once (slow)<br/>every 3rd frame (~10 fps)<br/>shrink to 960 px<br/>YOLO: people + balls"]
    A --> T["Tracker gives each person<br/>an id that stays the same<br/>frame to frame"]
    T --> D[("detections.json.gz<br/>every box, id, jersey colors<br/>and the camera's movement")]
    P["Your pick + your fixes<br/>(anchors)"] --> B
    D --> B["Stage B, instant<br/>follow your id;<br/>if it vanishes, find you again<br/>by jersey color near<br/>where you were,<br/>or leave a gap"]
    B --> K[("track.json<br/>time, box, confidence<br/>for every sampled frame")]
```

- **Stage A (about 3 minutes for a 10-minute 1080p game on an Apple M5 laptop, with no GPU).** ClipIt reads
  every 3rd frame of a 30 fps video, shrinks it to 960 px wide and runs YOLO once to find people and the ball.
  (We started at 640 px. On a real school game that missed about 1 in 4 players, see "Tested on real film".) A small
  [ByteTrack](https://arxiv.org/abs/2110.06864)-style tracker (`backend/clipit/bytetrack.py`) gives each
  person an id that stays the same from frame to frame. For every person it also saves a **jersey color
  fingerprint**: a 24-bar color histogram of the middle of their body (the torso, not the head or legs).
  An id doesn't jump to somebody in clearly different colors, even when two players run through each other. It can
  still slide there slowly (see the referee in "Two whole games").
- **A moving camera.** When a hand-held phone shakes or the camera pans, everybody jumps across the picture without
  taking a step. So ClipIt watches the *background* (`camera.py`): it picks up to 300 spots that are not on a person,
  finds them again in the next look, and takes the one slide, zoom and turn that most of them agree on. The tracker
  moves everybody's last box along with it before it matches them. This costs about 16 seconds for a 10-minute film.
- **Stage B (0.07 seconds, or 0.6 for a 90-minute game).** Starting from the player you picked, ClipIt follows your id forward and
  backward. When your id disappears (someone ran in front of you, or you left the frame) it looks for a
  person **near where you were last seen** whose **jersey colors match**. The search circle grows the
  longer you're gone, and after 3 seconds it only accepts a near-perfect color match.
- **Teammates.** Colors say which *team* somebody is on, not who they are. So ClipIt remembers every
  **lookalike**: somebody in your colors who was on screen at the same time as you, and so can't be you. Once
  there is one, it only picks you up again right where you should be (within one body width), right after losing
  you (within a second), and **by elimination** (`lookalikes.py`): the new person was never on screen with you, and
  every teammate who could have run there by now is still in sight. Otherwise it leaves a **gap**. You can see and
  fix a gap; a box on your teammate would quietly end up in your reel.
- **Filling gaps.** One button walks you from gap to gap: tap yourself, or say "I'm not here". While you keep
  skipping, the steps grow, so a long warm-up takes a few taps.
- **Fixing it.** If the box ever jumps to someone else, pause there and tap yourself. That adds an
  "anchor", and Stage B re-runs from it at once, with no new AI pass.
- **Late taps still work.** People notice a wrong box a second or two *after* it jumped. So from each fix
  ClipIt also walks **backward** and compares that answer with the old track (`track_repair.py`):
  - If the two answers agreed (or at least touched) somewhere before your tap, the old track went
    wrong after that. ClipIt joins the old track to the new answer where the join is **smoothest**,
    because a real athlete never teleports, and replaces everything from there to your tap.
  - If they never even came close, you just tapped a different player, so the past is left alone
    (only frames where you had been lost get filled in).
  - It reaches back at most 5 seconds, and only as far as the backward walk keeps seeing you. A join
    between two different people is marked "found again", so it's never counted as a sprint.
  - We tried pretend late taps on real film (below). On the two short films the repair helped 326 times and hurt 11
    times, in the two whole games 255 and 23, and on 48 slightly changed copies of the short films 6,217 and 511. One
    moment can count more than once here, and moments when YOLO didn't see the player are left out.
- **Debug video.** One button draws the tracking onto a copy of the film: you in green (orange when
  found again by color), everyone else in gray.

### 3. Find your plays and cut a reel

```mermaid
flowchart LR
    K[("track.json<br/>(where you are)")] --> S1["Speed burst<br/>body heights per second,<br/>camera pans subtracted"]
    D[("detections.json.gz<br/>(balls)")] --> S2["Ball near you<br/>within one body height"]
    A["Game audio<br/>(ffmpeg)"] --> S3["Crowd got loud<br/>a jump above the<br/>usual noise level"]
    S1 --> C["Score every second<br/>45% speed + 30% ball + 25% crowd<br/>(lower when we can't see you)"]
    S2 --> C
    S3 --> C
    C --> P["Hot seconds -> plays<br/>4-10 s with a lead-in,<br/>ranked best first"]
    P --> U["You keep, skip<br/>or trim each play"]
    U --> R["ffmpeg cuts each clip,<br/>adds the badge, joins them<br/>after a title card"]
```

- **Three signals, one score per second.** No new AI pass is needed: tracking already saved where you are
  and where the ball is in every sampled frame.
  - *Speed:* how far you moved in half a second, measured in **your own body heights**, so a far-away sprint counts the
    same as a close-up one. The camera's own movement (measured on the background, see step 2) is subtracted, so a pan
    isn't a sprint. Each game is compared with itself: your fastest 5% of seconds score highest.
  - *Ball:* how often a ball was within one body height of you in that second.
  - *Crowd:* ffmpeg pulls out the sound; a second scores when it's much louder than the 20 seconds around
    it (a cheer), not just loud (a noisy gym).
- **From seconds to plays.** Seconds well above the game's normal level are "hot". Hot seconds close together
  become one play, with 2 s added before (the lead-up) and 1.5 s after, kept between 4 and 10 seconds and
  never overlapping. Plays are ranked by their best second. The "game energy" chart on the plays page shows
  all of this, so you can see *why* each play was picked.
- **The reel.** Each kept clip is cut from the original film **frame-accurately** (re-encoded, not just
  copied), and gets a small "Verified by ClipIt" badge with the reel's short link. A title card with your
  name, number, position and class year goes first. The reel remembers exactly which seconds of the full
  game every clip came from; the next step uses that to prove it.
- **Your name never touches the ffmpeg command line.** The title card and badge are drawn as images with
  Pillow and laid over the video, so typing something tricky in the name box can't change what ffmpeg does.
- Speed on a laptop CPU: finding plays in a 10-minute game takes about half a second; an 8-clip reel takes
  about 4 seconds without the blur (see "Two whole games" for reels with it).

### 4. Sign the reel so anyone can check it

```mermaid
flowchart LR
    F["Game film<br/>SHA-256 fingerprint<br/>(the exact file)"] --> M
    R["Each clip's stretch<br/>of the film"] --> H["Picture fingerprint (phash)<br/>of every frame, and 10 tiny<br/>pictures a second,<br/>badge corner painted gray"]
    H --> M["manifest.json<br/>reel id, athlete, film's SHA-256,<br/>where each clip starts and ends<br/>in the film, frame fingerprints,<br/>tiny pictures, the title card"]
    M --> S["Signed with the server's<br/>Ed25519 private key"]
    S --> V["Verify page (the badge link)<br/>signature status, and each clip<br/>next to the same seconds<br/>of the original film"]
    S --> C["Check a reel<br/>upload any copy: fingerprint<br/>its frames and compare them<br/>with the signed ones"]
```

- **Three kinds of fingerprint.**
  - A **SHA-256** names one exact file: change a single byte and it changes completely. The manifest holds the SHA-256
    of the game film and of the finished reel.
  - A **perceptual hash (phash)** names what a picture *looks like*. ClipIt turns a frame gray, shrinks it to 64 x 64
    squares, and keeps 64 yes/no answers about its broad light and dark patterns (`backend/clipit/fingerprint.py`). A
    copy that a website re-encoded or shrank has completely different bytes, but its phash differs in only a few of the
    64 bits (the **Hamming distance**).
  - A **tiny picture**, 16 x 16 gray squares, shows where the players are (`moments.py`). With a still camera the phash
    sees only the floor and the walls, which look the same all game. The players are what tells two moments apart.
- **The manifest** (`manifest.py`) is ClipIt's written promise about one reel: the reel's id and when it was made, the
  athlete's name, number, position and class, the film's SHA-256 and length, and for every clip where it starts and ends
  **in the film** and **in the reel**. It lists a phash every half second of each clip (with both times, so a person can
  look one up) and, for the checker, a phash of every single frame and 10 tiny pictures a second. All of them are taken
  from the **original film's** frames, not from the reel: ClipIt cuts each clip's stretch of the film a second time
  without the badge and fingerprints that.
- **The signature** (`signing.py`). The first time the server starts it makes an **Ed25519** key pair. The private key
  stays in `storage/keys/` (never committed, readable only by the server's user) and signs every manifest. The public
  key is at `/api/public-key`. If someone changes one character of a manifest, such as the athlete's name or a clip's
  time, the signature no longer fits. A manifest is never signed twice, and if the key file goes missing the server
  refuses to start rather than quietly making a new one, which would make every old reel look tampered with.
- **The verify page** (`/v/<reel id>`, the link on every clip's badge). It shows whether the signature checks out, the
  athlete the reel was signed for, the film's fingerprint, and every clip **side by side** with the same seconds of the
  original film, with one button that plays both together. These pages are unlisted: nothing lists them and search
  engines are told not to index them. Only the clips' own seconds of the film are public, never the whole game.
- **Check a reel** (`/check`). A recruiter uploads the copy they were sent. Think of two flip books: the signed reel and
  the copy. ClipIt fingerprints every frame of the copy (`upload_frames.py`) and turns both books one page at a time
  (`reel_walk.py`). In an honest copy the pictures keep matching. Where they stop matching, something was cut out, moved
  or put in, and `reel_judge.py` says what and when:
  - "✅ Clip 2 matches the full game at 3:41–3:49"
  - "❌ Clip 3: edited or changed at 0:17"
  - "❌ 0:09–0:11 of your file isn't part of the signed reel"
  - "➖ The clips are in a different order than in the signed reel" (each clip is still real)
  - "⚠️ We can't tell", when the whole picture was changed (cropped, filtered, terrible quality). ClipIt doesn't call a
    video altered when bad quality could be the reason.

  It never asks "does this frame look like *some* moment of the game?". A fixed camera makes moments a second apart look
  almost the same, so that question is too easy to pass. It only asks "does this frame look like the moment the signed
  manifest says it is?", once with the phash and once with the tiny pictures.

**How the limits were chosen.** We made about 380 copies of signed reels, honest ones (re-encoded, shrunk, other frame
rates, black bars, trimmed) and forged ones (footage put in, clips swapped, mirrored, another name on the title card),
and measured both. All of them came from test games we built ourselves.

| Rule | Honest copies | Forged copies |
| --- | --- | --- |
| Two pictures are the same if at most **8 of 64** phash bits differ | 0 to 4 bits, up to 10 on a few frames when the colors were converted badly | another video: 18 or more. Mirrored: 16 or more |
| Up to **0.15 s** of wrong frames in any 2 seconds is forgiven as a glitch | at most 0.13 s | the shortest insert we tried that shows anything: 0.27 s |
| The title card is the same if no square of its 64 x 64 picture is more than **40** (of 255) off | 6 to 38 in ordinary copies | another athlete's card: 99 or more. One other letter in a long name can be as little as 15 |
| It was "changed" only if the athlete's details are more than **6 times** as far off as the words "Verified by ClipIt" | 19 of 2,550 copies were wrongly called changed, all of them too smeared to read | another athlete's card: 1,997 of 2,010 "changed", 13 "can't be compared" |

Why the last rule? A card can look different because the name was changed, but also because the copy is bad or was
cropped a little. So ClipIt first slides, zooms and turns the copy's card until it fits as well as it can, like tracing
paper on a drawing. That undoes a crop, but it can't turn one name into another. Then it looks at the words "Verified by
ClipIt", which are in the same place on every card: how far off they are shows how bad the copy is. If that could
explain the difference, ClipIt accuses nobody. It says "check the title card yourself".

We got this wrong twice. The first rule missed swapped cards when the reel's address had another width. The second
called honest copies with rounded corners or an app's logo "changed". Two reviewers (AI agents told to break it) found
that before it was released. Except "as little as 15", the card numbers are from cards not used to choose the limits.

The 0.15 seconds are shared by the whole video. Once every clip had its own, and those could be added up to hide footage.

**The same place, another moment.** With only the phash and a still camera, a second could be swapped for another one
from the same game. The tiny pictures show that. A copy can be brighter or have a logo on it, so we first subtract each
picture's brightness and the average difference. What's left is what moved. A frame is wrong if it looks more like
another moment of its clip, or is as far off as a random moment while the rest fits. Both checkers, same copies:

| What happened | Only the phash | With the tiny pictures |
| --- | --- | --- |
| Passed: 1 second swapped for the game 1 second before or after, four real films | 222 of 1,600 | **18 of 1,600** |
| Passed: the same in four drawn films, which are harder (small players, still camera) | 755 of 1,600 | **34 of 1,600** |
| Passed: a whole clip swapped, drawn films | 61 of 1,600 | **0 of 1,600** |
| Called altered: honest copies of 36 kinds, many of them cropped, shifted or tiny | 804 of 129,600 | 826 of 129,600 |

### 5. Blur everybody else

A recruiter needs to see *you*. The other players, the referee and the parents in the front row never chose to be
online. So "On the public verify page, blur the other players" is ticked unless you turn it off.

```mermaid
flowchart LR
    D[("detections.json.gz<br/>(everybody)")] --> P["blur_plan.py<br/>for every frame: where you are,<br/>who is close to the camera"]
    K[("track.json<br/>(you)")] --> P
    R["The finished reel and<br/>the stretches of film"] --> B
    P --> B["blur_render.py<br/>soft everywhere,<br/>sharp around you"]
    B --> V["What people with the<br/>link see"]
    R --> O["The unblurred reel,<br/>only for you"]
    R --> M["Signed fingerprints<br/>(unblurred, as before)"]
```

- **Everything is soft, except you.** We don't draw a blur *on* each other player. YOLO misses about 1 player in 12
  on a real game, and every miss would be a face on the page. This way a miss only matters inside the small oval
  around you: everything outside it is soft. And when the tracker loses you, the whole picture is soft.
- **How soft?** The picture is smeared and then shrunk to only 72 rows of dots, so a player's head is 2 or 3 dots
  tall. People close to the camera get a stronger blur on top.
- **Why smear first?** Our first version only shrank the picture, and each frame looked soft enough. But when the
  camera moves, every frame keeps a slightly different bit of detail. We combined 70 blurred frames of a real game
  and could read jersey numbers again. After the smear, the same attack didn't give us a single number.
- **The proof doesn't change.** The signed record still describes the unblurred film, and "Check a reel" still
  recognizes a copy of the blurred reel, because its fingerprints compare only the 64 broadest light and dark patterns
  of a picture and 16 x 16 gray squares. Anybody with the link can download that record, and it isn't blurred: in a
  close-up you can see that somebody is there, but not who. The blur made the 64 patterns a bit weaker, enough to call an
  honest copy of a tall phone film "altered", so after blurring we put exactly those back. Then all 64 copies we made of
  16 blurred reels from a real basketball game, wide and tall, came out "verified".
- **You keep the unblurred reel.** It has its own secret address, which only your plays page and your browser know.
  And if somebody checks a clip that fits an unblurred reel of a film that also has a blurred one, ClipIt says so but
  doesn't give out the link.
- Blurring takes about 0.7 seconds for every second of reel on an Apple M5 laptop.

### 6. The demo game

A live demo shouldn't depend on an upload, and videos are never committed. So `make demo` **draws** one: a
75-second soccer game made by code (`backend/clipit/demo/`).

- `story.py` says where every player and the ball are at every moment, as plain numbers. `film.py` and
  `figure.py` draw it and `sound.py` makes the crowd noise. Then the drawn film goes through the same functions as
  a real upload: YOLO, tracking, play detection, reel, signature. No step is skipped for the demo.
- Because we wrote the story, we know the right answer for every frame. The script compares the tracker with it
  and stops if less than 95% is right. (On the current game it followed the right player in 743 of 750 sampled
  frames, and lost them for the other 7 while somebody stood in front.)
- It also makes three copies of the reel: one shrunk like a chat app would, one with a goal added that never
  happened, and one with another name on the title card. The home page plays the second one and asks you to find
  the added goal. "Ask ClipIt" runs the real check, the same one an upload gets.

Making the demo also found a real bug: the added goal looked a bit like the clip after it, and the checker put
the blame on that real clip. Now, when a clip seems to be in a video twice, the better match counts.

## Privacy

- **Verify pages are unlisted.** You need the link to find one, and search engines are told not to index them.
- **The full game stays private.** A verify page shows only the seconds that are in the reel, and nothing on it
  leads to the rest of the film. (The drawn demo game is the one exception, on purpose.)
- **Checked videos are deleted** as soon as the check is done.
- **No outside AI service.** YOLO runs on the computer that runs ClipIt, so films are never sent anywhere else.
- **Other players are blurred** on verify pages, unless you turn that off (see "Blur everybody else"). The reel you
  download still shows everybody, so share it the way you'd share the video itself.

## Project layout

```
backend/    Python FastAPI server: video processing, tracking, signing, verification
frontend/   Next.js website
storage/    local files in dev (videos, clips, manifests, signing key). Never committed.
```

## Tested on real film

A drawn game is easy to follow. So we ran ClipIt on real ones. We started with two short films: 10 minutes of a
[school basketball game](https://commons.wikimedia.org/wiki/File:Boys_Varsity_Basketball_v._Harwood_-_January_22,_2026.webm)
(1080p, a camera that pans and zooms, a crowd behind the court) and 56 seconds of a
[soccer match](https://commons.wikimedia.org/wiki/File:Kuna-Zona_175456.webm). Claude Code marked where 5 players
were in each (2 minutes of the basketball, all of the soccer), twice and separately. The two passes disagreed on
12 of 1,150 answers, which were looked at again. Then we compared ClipIt with those answers. Two whole games came later
(see "Two whole games" below).

**What went wrong first.** On the basketball game, the box was on the *wrong player* 67% of the time after one tap.
YOLO missed the small players, and after losing somebody ClipIt picked the nearest person in the same jersey.

**Then we didn't trust our own numbers.** We made 24 copies of each film: moved by a few pixels and saved again, or
shaken like a phone in somebody's hand. On copies that look the same to a person, ClipIt was often much worse than on
the original, which had simply been lucky. So the table shows the range over the copies too, and every change since then
had to help on all of them together.

**Then we found a hole in our counting.** Sometimes YOLO doesn't see the player at all, and ClipIt still shows a box.
Our first count skipped those moments, but the box is usually on somebody else. Now they count as wrong, in every
number below. That doubled "wrong person" for the basketball film at the time, from 3% to 6%.

| At the moments we checked | Basketball: first version | now | 24 copies | Soccer: first version | now | 24 copies |
| --- | --- | --- | --- | --- | --- | --- |
| Players YOLO finds | 77% | **92%** | 92-97% | 93% | **97%** | 93-98% |
| One tap: box on the wrong person | 67% | **1%** | 1% | 38% | **0%** | 0-1% |
| One tap: box on you | 12% | 3% | 3-4% | 36% | 17% | 8-14% |
| Gaps filled: box on you | | **50%** | 40-54% | | **59%** | 45-52% |
| Gaps filled: box on the wrong person | | **5%** | 5-13% | | **4%** | 0-7% |
| Taps (and skips) for each minute of film | | 9 (5) | 6-9 (5-7) | | 5 (4) | 4-7 (6-7) |
| Suggested plays that really show you | | 29 of 30 | 78-97% | | 16 of 16 | 92-100% |

(The rest are gaps, moments when the player wasn't in the picture, and about 1% where we can't tell.) One tap now covers *less* of the game than
in the first version, on purpose: most of what it used to cover was somebody else.

**What helped most** was the elimination rule (see "Teammates" in step 2). Before it, 33% of the plays ClipIt suggested
on the 24 basketball copies showed somebody else. The rule took that to 13%, for 2 more taps a minute, and the referee
fix (below) to 10%, for about 1 more. In soccer it went from 5% to 3%.

- **A shaky phone.** Eight of the 24 copies shake badly. That used to break the tracker's ids twice as often, because
  every player jumped away from where they should be. Since ClipIt measures the camera, a badly shaken film works
  almost as well as a steady one.
- **Two teams in similar colors.** We painted the jerseys in both films, for example navy against light blue. In
  basketball that used to put the box on the wrong person at 32% of the moments; now it's 13% (8% on the 24
  copies in the real colors). In soccer it went from 10% to 5%. A black-and-white film can be harder still (12-18% in basketball), and so
  can two teams in exactly the same shirt (5-12% in soccer).
- **Phone films can slow down in the dark**, for example from 30 to 15 pictures a second. ClipIt used to work out the
  time from the picture's number, and on a film like that it was up to 6.6 seconds off. Now it reads each picture's
  own time and is right to the frame.
- **The checker.** We cut 13 new reels from these two films, blurred and not, and made video files of honest copies and
  of copies with half a second up to a whole clip swapped for another moment of the same game. All 182 ordinary honest
  copies were verified; for 52 cropped ones ClipIt couldn't read the title card (38) or couldn't tell (14). Of 304 swaps,
  1 passed (11 with only the phash). Of 52 copies where the picture froze for a second, 4 passed (13 before).
- **Speed:** the 10-minute basketball film took 3 minutes on an Apple M5 laptop.
- **A very long file.** Before we had a whole game, we put the 10-minute film together nine times (1080p, 12 GB). That
  broke the old 2 GB upload limit and showed that 12 suggested plays were too few. The limit is 12 GB now, about 95
  minutes of a film like that one; upload a longer one in two halves.

### Two whole games

Then we ran every step on two whole games: a 99-minute
[school basketball game](https://commons.wikimedia.org/wiki/File:Boys_Varsity_Basketball_v._Thetford_-_January_8,_2026.webm)
with warm-up, halftime and substitutions, and a 68-minute
[youth ice hockey game](https://commons.wikimedia.org/wiki/File:CZ_Jesenice_U18_10_10_2017.webm) (a new sport for
ClipIt, with fast pans and players who change every minute; its breaks were already cut out). In each we marked 4 or 5
players in two separate minutes, twice, as before. The two passes disagreed on 8 of 1,159 answers. A script that knows
those answers did the tapping, here and in the tables above. It never taps the wrong player, so you may do a bit worse.

| At the moments we checked | Basketball | Ice hockey |
| --- | --- | --- |
| Players YOLO finds | 94% | 96% |
| One tap: box on the wrong person | 2% | 1% |
| One tap: box on you | 10% | 10% |
| Gaps filled: box on you | 58% | 43% |
| Gaps filled: you aren't in the picture, and there is no box | 13% | 43% |
| Gaps filled: a gap | 22% | 12% |
| Gaps filled: box on the wrong person | **8%** | **2%** |
| Taps (and skips) for each minute of film | 8 (5) | 4 (8) |
| Suggested plays with the box on you more often than on somebody else | 25 of 28 | 19 of 21 |
| Suggested plays with the box on you more than half of the time | 18 of 28 | 17 of 21 |

- **What went wrong.** In the basketball game the box slid from a player onto a **referee** and stayed there for 10
  seconds. The tracker had kept the same id, and ClipIt only doubted an id when the jersey was *very* different. We made
  it stricter: in this game "wrong person" fell from 10% to 8%, and on the 24 basketball copies from 10% to 8%. It
  costs a little: up to 1 more tap a minute, and one tap now covers less. Hockey wasn't used to choose the number, and
  it got better too (3% to 2%). Soccer stayed about the same. The mistakes that are left in this game are about half
  teammates and half opponents who ran through the player. On the other films they are mostly teammates.
- **Then that fix broke our own demo.** A day later we set ClipIt up from scratch, like a judge would, and `make demo`
  stopped with an error. A sprinter's legs spread, so the box gets up to three times wider and shows mostly grass, and the
  stricter rule took that for somebody else. Now a much wider box may look less like you. Of 18 versions of the film, 16
  are now at least 95% right. On the four films and 30 of the 48 copies, "wrong person" moved by 0.2 points or less on
  average. (The 24-copies columns and the whole-game plays are from just before.)
- **Breaks.** The script only tapped in the two marked minutes. No play was suggested in the warm-up, at halftime or on a
  sponsor card, and no tap from before halftime put a box on anybody in the minute we marked after it. In a wider test,
  2 of 172 single taps put a box on somebody more than 5 minutes away.
- **The reels.** We made one reel from each game, with other players blurred. All 10 clips were cut in the right place,
  to within 1/30 of a second. The basketball reel has clips from both halves.
- **Time.** On an Apple M5 laptop that was also busy with other work, ClipIt read the basketball game (1080p, 60 pictures
  a second) in **36 minutes** and the hockey game in **30**, with about 3 GB of memory (4 GB at most in the later steps).
  ClipIt can't open the .webm files from Commons, so we saved them as .mp4 first (6.8 GB and 4.7 GB). After that a new
  tap took less than a second, finding plays 5 to 7 seconds, and each blurred reel (27 and 40 seconds long) less than 40
  seconds.
- **What this doesn't show.** We marked 2 minutes of each game, not all of it. And both basketball films show the same
  school, very likely in the same gym, so they don't show how ClipIt does in another one.

The films aren't in this repo. All four are from Wikimedia Commons. Both basketball games: Hardwick Community Television,
CC BY 4.0. Soccer: Quahadi, CC BY-SA 3.0. Ice hockey: Anando Nikolic, CC BY 3.0.

## Honest limits

In one sentence: tracking can lose players in crowds; verification proves a clip matches the uploaded source
film, and is strongest when the source is an official school stream/Hudl upload.

- **Tracking loses you in crowds, and a real game needs a lot of taps.** In basketball it took 8 or 9 taps and 5 skips
  for each minute, so a whole game would take hundreds. Even then about 1 box in 10 was on somebody else (1 in 7 on the
  changed copies, 1 in 5 when both teams wear similar colors). Fill the gaps around your best moments, not the whole
  game, and watch each play before you keep it: about 1 suggested play in 10 shows somebody else.
- **A whole game takes patience.** ClipIt does one job at a time, so a reel waits while a film is being read. If the
  server stops in the middle of a film, it has to start that film again, which can cost half an hour.
- **We tested on four real films**, in three sports, and marked 1 or 2 minutes of each. Both basketball games are from
  the same school, and the shaky and painted films are made from two of the four. That's no proof for every camera,
  sport and gym.
- Two players in the **same jersey** who cross paths look identical to a color fingerprint. If the box jumps to your
  teammate, one tap makes it right from that moment on, and back to where it jumped if that was in the last 5 seconds.
- A player who leaves the picture usually needs a tap when they come back, unless nobody else wears their colors. Then
  ClipIt finds them by jersey, which big lighting changes (sun to shade) can delay.
- Tracking samples about 10 frames per second, so very fast moments between samples are smoothed over.
- **Play detection is a smart guess, not a judge of skill.** It finds moments where you moved fast, the ball was near
  you, or the crowd reacted. A great defensive read while standing still won't score high, which is why you choose and
  trim the clips yourself.
- If the box sat on a teammate, those seconds count as *their* speed. Fix the track before finding plays.
- **The ball is often missed.** YOLO looks at a 960 px copy of each frame, where a ball across the court is only a few
  pixels wide. So "ball nearby" mostly lights up close to the camera, and finding plays leans on your speed and the
  crowd.
- **Verification compares a clip with the film somebody uploaded.** It can't know whether that film itself was edited
  before the upload. A film from the school's official stream or Hudl is the strongest start, and anyone who has that
  film can compare its SHA-256 with the one on the verify page.
- **The name is only what somebody typed.** ClipIt proves which film the clips come from, not who the player is. Anybody
  can put any name on their own reel, and it will be signed. What gets caught is a name that was changed later.
- **ClipIt runs on one computer for now.** The link on a badge starts with `localhost`, so it only opens there. To share
  reels, it has to run on a server, with that address in `CLIPIT_PUBLIC_URL`. It isn't ready for a public server yet:
  there are no accounts, and somebody could fill its memory or disk with many big requests at once.
- **A second can still be swapped for another moment of the same film** (step 4 has the numbers). Mostly that's a second
  in which nothing moved (13 of 14 we looked at in a real film). But somebody who searches a whole film for a second that
  looks alike can also get it into a clip with a cut or a fast pan, or freeze the very last picture of one. If a play
  matters, compare your copy with the verify page: the clips there are always the signed ones.
- **Very short changes can pass:** a flash of up to 0.15 seconds, or a reel sped up a few percent. Sound isn't checked. And the
  checker's limits come from test games we built and four real films, which isn't many.
- **Another number, or one other letter in a long name, can be too small to see** on the title card at the size ClipIt
  compares. (In our test, about half of the changed numbers still counted as a match.) That's why the signed name,
  number, position and class are shown next to every result: compare them with the card.
- **The web address on the title card and the badge in the corner of each clip aren't compared**, so they could be
  replaced. Open the checker yourself instead of trusting an address in a video.
- **Older reels get a weaker check.** Reels signed before January 2027 have no tiny pictures, so a swapped second passes
  more often. Before December 27, 2026 a swapped title card more often gets "check the card yourself". A signed record is
  never changed, so make the reel again to get the stronger check.
- **Some honest copies can't be checked:** screen recordings, rotated or cropped videos, and copies with a logo or
  colored bars added. ClipIt then usually says "not found" or "we can't tell", and you should ask for the original file.
  But it can also say "altered": for something laid over the picture (a logo in 5 of 20 copies, player controls, a mouse
  pointer on the title card), or for a copy at 10 to 12 frames a second that blends frames together. Long fades and slow
  motion count as edits, because they are.
- **A small part of the picture can be changed without the checker noticing**, like the ball, one player, the colors or a
  thin caption: up to about a tenth of it, sometimes a quarter. It compares the broad picture, so a blurred copy passes
  too. If a detail matters, ask for the film.
- **A really tiny copy can be called altered although it's honest.** It happened to 1 of 16 unblurred reels when we
  shrunk them to a quarter of their size (that one was then 100 pixels wide). Then ask for a bigger copy.
- **The blur hides faces and numbers, not everything.** Someone right next to you can be sharp too. ClipIt softens their
  head, but only when YOLO sees that you are two people. When you jump with an arm up, the oval grows with you and can
  show a few faces in the stands. A face that fills half the picture is soft, but you can still see its shape and hair.
  And people who know a player may recognize them by their clothes, size or moves, or hear their name in the sound.
- **The blur trusts the tracker.** If the box sat on a teammate, then the page shows that teammate sharp and you
  blurred. Watch the public page before you share it.
- The ball is soft too, so the public page isn't good for judging ball skills. Older reels stay unblurred until remade.
- If a teammate uploaded the same game as a *different file* and made an unblurred reel, checking one of your blurred
  clips can lead to theirs.

## AI use

Claude Code (an AI coding assistant) helped write the code in this repo. I reviewed it and can explain how
each part works.
