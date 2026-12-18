# facs-live

Live facial action unit (FACS) analysis from a webcam, written in Rust.

The app finds your face, tracks it with a 478-point face mesh, aligns it the way the LibreFace
models expect, and scores 17 action units (AUs) on every frame. A local web page shows each AU
relative to your own neutral face, how much to trust it, and when blinks are hiding the eyes.

It describes facial muscle movements. **It is not a lie detector** and does not tell you what
anyone feels. Research use only (see [Licences](#licences)).

```
webcam ─► BlazeFace detector ─► face mesh (478 pts) ─► LibreFace alignment ─► AU encoder
 (nokhwa)   (only when lost)      tracks frame to frame      224×224 crop        ├─ presence head (12 AUs)
                                                                                 └─ intensity head (12 AUs)
        ─► neutral baseline · intensity bands · reliability tiers · blink filter · head pose / light
        ─► WebSocket ─► dashboard at http://127.0.0.1:7878
```

Everything runs on your computer. No video is saved or sent anywhere.

## Quick start on Windows

You need about 3 GB of free disk for the Rust toolchain and the first build.

1. **Install Rust.** Download and run `rustup-init.exe` from <https://rustup.rs>. Accept the
   defaults. If it says the Visual Studio C++ build tools are missing, let it install them
   (choose "Desktop development with C++"). Close and reopen PowerShell afterwards.
2. **Get the code.**
   ```powershell
   git clone https://github.com/lucasbuilds416/facs-live.git
   cd facs-live
   ```
   (No git? Use GitHub's "Code → Download ZIP" and unzip it, then `cd` into the folder.)
3. **Download the LibreFace models** (about 90 MB, from nuget.org, checksum-verified):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\fetch-models.ps1
   ```
4. **Build.** The first build downloads ONNX Runtime and takes 5 to 15 minutes. On a laptop
   with little memory, `-j 2` keeps the compiler from using it all:
   ```powershell
   cargo build --release -j 2
   ```
5. **Run**, then open <http://127.0.0.1:7878> in your browser:
   ```powershell
   .\target\release\facs-live.exe --threads 2
   ```
   If the camera does not open: Windows Settings → Privacy & security → Camera → turn on
   "Let desktop apps access your camera", and close other apps using it (Teams, Zoom, the
   Camera app). `.\target\release\facs-live.exe cameras` lists camera numbers; pick one with
   `--camera 1`.
6. **Calibrate.** For the first 3 seconds with your face in view, look at the camera with a
   relaxed, neutral face. The header shows "baseline set" when done. Click
   **Recalibrate neutral face** any time (after moving, or if lighting changes).

### Settings for a small laptop

- `--threads 2` (or 1): fewer threads per model leaves the rest of the machine usable.
- Keep the default 640×480 camera size. Bigger frames cost decode time and help nothing.
- `--preview-every 0` turns off the face-crop preview in the page.
- Leave `--expressions` off. It adds a second 45 MB network per frame.
- Measured on a 4-core cloud CPU: about 30 ms per tracked frame, so 15+ fps is realistic;
  an older laptop may give 8 to 15 fps. Memory use is about 160 MB (about 250 MB with `--expressions`).
- Optional: `cargo build --release --features directml` then `--provider directml` can use a
  laptop's integrated GPU through DirectX 12. It may or may not beat the CPU; try both.

### On the RTX 3090 machine (CUDA)

Install the NVIDIA driver, CUDA 12 and cuDNN 9 (the versions ONNX Runtime's GPU build expects),
then:

```powershell
cargo build --release --features cuda
.\target\release\facs-live.exe --provider cuda
```

If CUDA fails to start, the app stops with ONNX Runtime's error rather than silently falling
back to the CPU.

## Reading the dashboard

- **Bars** show the model's score; the **white mark** is your neutral baseline. Everything is
  judged as movement *above* the baseline, as FACS scores change from a person's neutral face.
- **Band** (AUs with an intensity model): `trace?` (roughly FACS A, uncertain and not counted
  as present), `low` (≈B), `medium` (≈C), `high` (≈D–E). Coders agree much better on a
  3-step scale than on A–E, and trace scores are the least reliable for people and software.
- **Presence-only AUs** (7, 10, 14, 23, 24 have no intensity model) show a probability and
  "present" once it is above 50% and clearly above your baseline.
- **Trust** comes from how well two certified human FACS coders agreed on each AU
  (Sayette et al. 2001, kappa at a 1/6 s window): *solid* ≥ 0.75, *moderate* 0.60–0.75,
  *weak* < 0.60. If experts disagree on AU23, treat the app's AU23 with care too.
- **Notes**: `may be AU7` appears when both members of a commonly confused pair fire
  (AU6/AU7, AU9/AU10, AU23/AU24). `held (eyes closed)` means AU5/6/7 are frozen at their last
  open-eye values during a blink, so blinks do not look like eye-region expressions.
- **Eyes** panel: blinks (AU45, both eyes, under 0.5 s), slow closures (0.5–2 s), eyes closed
  (AU43, 2 s or more) and winks (AU46, one eye), with a per-minute blink rate.
- **Quality**: rows grey out when your head is turned or tilted more than 20°, the face is
  too dark or too bright, or the baseline is not set yet. Accuracy really does drop there.

Settings such as the band thresholds live in [`config/analyzer.toml`](config/analyzer.toml)
(`--config config/analyzer.toml`).

### Session summary, events and expression patterns (Phase 2)

- **Session summary** is the main view: session length, how much of it had a tracked face and
  good quality, blinks per minute, and per AU the number of events, events per minute, share of
  time active, mean duration and how many were brief. Automated coding agrees with human coders
  much better on these session counts than on single frames (Girard et al. 2014), so read
  these first and treat the live bars as a preview.
- **Events.** Scores are lightly smoothed over time, then each AU becomes events with an
  onset (first frame at trace level), apex (peak), offset (last frame above trace) and duration,
  as FACS coders score them. An event only counts if it reaches the "present" level at least
  once and lasts at least 0.1 s. Events under 0.5 s are marked **brief**; these are the raw
  material for micro-expression candidates in Phase 3, not detections. Events where more than
  30% of frames had a quality warning are marked low confidence. Nothing is counted until the
  neutral baseline is set.
- **Timeline and event log**: the last 30 s of events per AU, and a list with duration, peak
  band and rise time.
- **Expression patterns** come from a separate, editable file,
  [`config/emotions.toml`](config/emotions.toml) (`--emotions my-rules.toml`), so the AU layer
  and the emotion layer stay apart as FACS intends. The defaults are the commonly published
  prototype AU sets (AU6+AU12, AU1+AU4+AU15, and so on), with labels like "sadness prototype"
  that describe the face, not the feeling. Brow-only movements (AU1, AU2, AU4 alone) get no
  emotion label, because they are often speech emphasis. Matches are counted by family
  (positive, negative, rejection, surprise) in the summary.
- **New session** clears events and the summary but keeps your baseline. **Download session**
  saves the summary and every event as JSON (from memory; nothing is written to disk unless you
  click it).

## Checking the numbers

The main risk in porting models is preprocessing that is slightly off: scores look plausible
but are wrong. `check` runs one image and can dump what the Rust side saw:

```powershell
.\target\release\facs-live.exe check path\to\face.jpg --dump check-out
python tools\reference.py --dump check-out\frame.json --models models
```

`tools/reference.py` re-aligns the face with LibreFace's original Python alignment code and runs
the same ONNX models with ONNX Runtime for Python (`pip install onnxruntime pillow scipy numpy`).
On LibreFace's own DISFA sample frame the two agree to within 0.011 (presence probability) and
0.003 (intensity, 0–5 scale).

`--images <folder>` feeds a folder of frames (sorted by name) through the live pipeline instead
of the camera, which is how hand-coded test clips can be replayed (`--loop` repeats them).

## Building on Linux or macOS

Same steps with `scripts/fetch-models.sh`. On Linux the webcam backend (V4L2) needs `clang`
installed for its bindings. Without a camera, build with
`cargo build --release --no-default-features --features ort-download` and use `--images`.

To use an ONNX Runtime you already have instead of the downloaded one, build with
`--no-default-features --features webcam,ort-dynamic` and set `ORT_DYLIB_PATH` to the library.

## Project layout

| Path | What |
|---|---|
| `src/capture.rs` | Webcam (nokhwa; MJPEG, YUYV, NV12 decoding) and image-folder input |
| `src/face.rs` | BlazeFace detection, 478-point mesh, frame-to-frame tracking |
| `src/align.rs` | LibreFace's eye/mouth alignment, ported from its Python and C# code |
| `src/au.rs` | LibreFace encoder + presence + intensity heads, optional expression model |
| `src/facs.rs` | AU list, reliability tiers, intensity bands |
| `src/analysis.rs` | Baseline calibration, smoothing, bands, blink detection, head pose, quality flags |
| `src/events.rs` | Onset/apex/offset event building and the smoothing filter |
| `src/emotions.rs`, `config/emotions.toml` | Editable AU-combination → expression-pattern rules |
| `src/session.rs` | Session record, summary and JSON export |
| `src/pipeline.rs` | Capture thread (latest frame only) and processing loop |
| `src/server.rs`, `web/index.html` | Local web server and dashboard |
| `tools/reference.py` | Python reference for checking the Rust port |
| `tools/export_mediapipe_onnx.py` | Rebuilds the two MediaPipe ONNX files |

## Licences

- **LibreFace models**: © University of Southern California, *USC research licence*:
  educational, research and non-profit use only; commercial use needs a licence from USC.
  They are downloaded by the fetch script, not stored in this repo. See
  [`models/README.md`](models/README.md).
- **MediaPipe face detector and mesh** (in `models/`): Google, Apache 2.0 per its model cards.
- **SCRFD** was considered and not used: InsightFace's pretrained weights are non-commercial
  only, and the mesh is needed anyway.
- **FACS Manual**: copyrighted by Paul Ekman Group. No Manual text or images are in this
  repository; AU names are the standard short names and descriptions are our own words.
- This repository's own code has no licence chosen yet.

## Privacy and ethics

Face video and expression data are biometric data. Analyze only people who know and agree.
Nothing is recorded by default, and the server listens only on this computer (127.0.0.1).
Inferring emotions from faces is banned in workplaces and schools in the EU and is weak science
for judging honesty: describe movements ("AU12 rose for 0.2 s"), never verdicts.

## Roadmap

1. **Phase 1 (done)**: live AUs, baseline, bands, tiers, blink filter, quality flags.
2. **Phase 2 (done)**: smoothing, AU events with onset/apex/offset, separate emotion-mapping
   file, session summary, event log, timeline, JSON export. Still to check: the gate in the plan,
   "your own posed expressions get the right label most of the time", needs your webcam.
   Not yet done from the readings: left/right symmetry (needs one-sided AU measures from
   landmarks), a landmark check for AU6 vs AU7, and the optional "make each AU at full strength"
   calibration.
3. Phase 3: micro-expression candidates (brief AU bursts) on a faster camera.
4. Phase 4: session review, timeline, export, delete.
5. Phase 5: voice tonality on the same timeline.
