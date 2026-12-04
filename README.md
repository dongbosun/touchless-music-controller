# Touchless Music Controller

CS 244 (Embedded Systems, UC Irvine, Fall 2026) final project by **Kenny Kim** and **Simon Sun**.

Show 1 to 5 fingers to a Raspberry Pi camera, and the music playing on a MacBook changes:
louder, quieter, previous song, next song, shuffle. All image processing and recognition runs
on the Pi; only a one-word command such as `Next` travels over Wi-Fi to the MacBook.

**Contents**
1. [How the system works](#1-how-the-system-works)
2. [The contract between the two halves](#2-the-contract-between-the-two-halves)
3. [Repository layout: what every file is](#3-repository-layout-what-every-file-is)
4. [One-time setup](#4-one-time-setup)
5. [Running the full system (demo checklist)](#5-running-the-full-system-demo-checklist)
6. [Testing each half alone](#6-testing-each-half-alone)
7. [Training, evaluation and the slide figures (Mac)](#7-training-evaluation-and-the-slide-figures-mac)
8. [Results](#8-results)
9. [How we work with this repo](#9-how-we-work-with-this-repo)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. How the system works

```
 RASPBERRY PI  (pi_recognizer/, Python, Simon)                 MACBOOK  (mac_controller/, C++, Kenny)
 ┌──────────────────────────────────────────────────┐          ┌──────────────────────────────────────────┐
 │ Arducam frame (640x480)                          │          │ gesture_server  (TCP port 5005)          │
 │  -> MediaPipe Hand Landmarker: 21 keypoints      │  Wi-Fi   │  -> Player::handle(Gesture)              │
 │  -> normalize to 63 numbers                      │ ───────> │  -> libmpdclient -> MPD music server     │ -> speaker
 │  -> our MLP (+ finger-count rule for 'none')     │ "Next\n" │                                          │
 │  -> same class in 3 frames, confidence >= 0.7    │          │                                          │
 │  -> "four" -> "Next"                             │          │                                          │
 └──────────────────────────────────────────────────┘          └──────────────────────────────────────────┘
```

Step by step, for one gesture:

1. **Camera.** The Arducam on the Pi takes 640 x 480 frames, about 8 per second.
2. **Keypoints (pretrained, frozen).** Google's MediaPipe Hand Landmarker finds the hand and
   returns 21 points (wrist, knuckles, finger joints, fingertips), each with x, y, z.
3. **Features.** We move the wrist to (0, 0, 0) and divide by the palm size (wrist to middle
   knuckle). The 21 x 3 = 63 numbers then no longer depend on where the hand is in the image
   or how far it is from the camera.
4. **Our classifier (trained by us).** A small neural network (MLP, 63 > 128 > 64 > 6, 16,838
   weights, 69 KB) outputs one of `one`, `two`, `three`, `four`, `five`, `none`. It was trained
   on 6,023 hands from the public HaGRID dataset. On the Pi it runs with plain numpy in 0.5 ms.
5. **'none' fix (hybrid).** If a simple finger-counting rule sees a closed hand, the answer is
   `none`, whatever the MLP says. This fixes the MLP's main real-world mistake (relaxed hands
   read as "one"): 80.0% -> 94.2% on our own camera photos.
6. **Debounce.** A gesture is accepted only when the same class wins 3 frames in a row with
   confidence at least 0.7, and it fires once. To repeat a command, lower the hand (or show
   another gesture) and show it again. `none` never fires anything.
7. **Network.** The Pi maps the class to an action name (`four` -> `Next`) and sends one line of
   text over a TCP connection to the MacBook.
8. **Music.** On the MacBook, `gesture_server` reads the line and calls Kenny's
   `Player::handle()`, which sends the command to MPD (Music Player Daemon). MPD plays the songs
   in `mac_controller/music/` through the Mac speakers.

Why the work is split this way: the camera frames never leave the Pi (privacy, no network delay
per frame), and the Mac only needs to understand six words.

## 2. The contract between the two halves

The **only** thing the two halves share is this message format. As long as it stays the same,
each of us can change our own folder freely.

- Transport: TCP, MacBook port **5005** (the Pi connects to the Mac).
- Message: **one action name per line**, spelled exactly as `toString()` in
  `mac_controller/include/gesture.h`: `VolumeUp`, `VolumeDown`, `Previous`, `Next`, `Shuffle`,
  `Pause`. Unknown lines are ignored.

| Fingers (Pi class) | Action sent | What happens on the Mac |
|---|---|---|
| one | `VolumeUp` | volume +15 (max 100) |
| two | `VolumeDown` | volume -15 (min 0) |
| three | `Previous` | previous song |
| four | `Next` | next song |
| five | `Shuffle` | shuffle the queue, then jump to a new song |
| none (fist, relaxed hand, no hand) | nothing | nothing |
| (no gesture assigned) | `Pause` | toggle pause / resume |

The finger-to-action mapping lives on the Pi side: `GESTURE_TO_ACTION` in
`pi_recognizer/mac_link.py`. The action-to-MPD mapping lives on the Mac side:
`Player::execute()` in `mac_controller/src/player.cpp`. If MPD is stopped, `Previous`, `Next`,
`Pause` and `Shuffle` start playback instead of failing.

## 3. Repository layout: what every file is

```
touchless-music-controller/
├── README.md                 this file
├── .gitignore                keeps data, venvs, builds and MPD state out of git
├── pi_recognizer/            Raspberry Pi side (Python) - Simon
└── mac_controller/           MacBook side (C++) - Kenny
```

### `pi_recognizer/` (Python; runs on the Pi, training runs on the Mac)

**Core code used in the live system**

| File | Runs on | What it is |
|---|---|---|
| `gesture_lib.py` | Pi + Mac | The shared library. MediaPipe wrapper (`make_landmarker`, `detect_landmarks`), feature normalization (`normalize`, `mirror`), the finger-count rule (`count_fingers`, `rule_predict`), the hybrid (`hybrid_predict`), `NumpyMLP` (runs the exported weights with numpy only) and `Camera` (Pi camera via picamera2 / pipe / rpicam, or a USB webcam via OpenCV). Every other script imports it. |
| `live_demo.py` | Pi | **The program you run for the demo.** Reads the camera, recognizes gestures, prints fps and latency, and with `--mac <IP>` sends each confirmed gesture to the MacBook. `--image photo.jpg` classifies one photo instead. |
| `mac_link.py` | Pi | The network sender. `MacLink` keeps one TCP connection to the Mac, reconnects if it drops, and maps classes to action names (`GESTURE_TO_ACTION`). Run alone, it sends test actions: `python mac_link.py --mac <IP> Next VolumeUp`. |
| `cam_stream.py` | Pi | Tiny helper that reads the camera with picamera2 under the **system** Python and streams JPEG frames to stdout. Needed because picamera2 only exists for the system Python (3.13) while MediaPipe needs our Python 3.12 venv. `Camera(backend="pipe")` starts it automatically; you never run it by hand. |
| `models/gesture_mlp.npz` | Pi | **Our trained classifier**: weights, biases and the input scaler (69 KB, float32). Produced by `train.py`. |
| `models/hand_landmarker.task` | Pi + Mac | MediaPipe's pretrained hand model (7.8 MB, float16). **Not in git**: download it with `setup_models.sh`. |

**Data collection and evaluation (Pi)**

| File | What it is |
|---|---|
| `capture_test.py` | Takes our own test photos with the Arducam over SSH: `python capture_test.py --label three --tag 1m --n 20` saves `data/arducam_test/three/three_1m_000.jpg` ... with a countdown. |
| `eval_testset.py` | Runs MediaPipe + MLP + rule on every photo in `data/arducam_test/` and writes accuracy, per-distance accuracy, MediaPipe/MLP time and confusion matrices to `results/` (`--vis` also saves annotated photos). The Pi run we report is saved in `results_pi/`. |
| `make_gallery.py` | One picture with one photo per gesture, the hand skeleton and the prediction (`results/gallery_1m.png`). |

**Training and analysis (Mac)**

| File | What it is |
|---|---|
| `download_data.sh` | Downloads the HaGRID 30k-image 384p sample (about 1 GB, CC BY-SA 4.0) from Hugging Face into `data/raw/`. |
| `extract_landmarks.py` | Crops every annotated hand box in HaGRID (30% padding), runs MediaPipe on it and writes `data/hagrid_features.csv`: one row per hand with label, HaGRID label, user ID and the 63 features. Up to 1,500 hands per class. |
| `train.py` | Splits by person (80% / 20% of users, so test people never appear in training), doubles the training set with mirrored hands, trains the MLP (scikit-learn, Adam, early stopping), exports `models/gesture_mlp.npz`, and evaluates the exported numpy model and the rule on the test users (`results/metrics.json`, `results/cm_hagrid_*.png`). |
| `experiments.py` | The comparisons on the final slides: rule vs. MLP vs. logistic regression / k-NN / random forest, 5 model sizes, with and without mirroring, 5 training-set sizes, the hybrid, and the confidence of mistakes. Every model is scored on HaGRID test users **and** our 120 Arducam photos. Writes `results/final/experiments.json`. |
| `make_figs.py` | Turns `experiments.json` into the slide figures in `results/final/`. |
| `visualize.py` | Raw image vs. stick-figure pictures for the slides: `python visualize.py hagrid` / `ours`. |
| `plotting.py` | Confusion-matrix printing and plotting helpers (numpy + matplotlib only, so they also run on the Pi). |

**Environment files**

| File | What it is |
|---|---|
| `requirements-pi-lock.txt` | **Exact package versions that work on our Pi** (Python 3.12, mediapipe 0.10.18). Use this one. |
| `requirements-pi312.txt` | The short version of the same (mediapipe pinned to 0.10.18). |
| `requirements-pi.txt` | Older midterm notes. Do not use on the Pi 4: newer MediaPipe crashes there with "Illegal instruction". |
| `requirements-mac.txt` | What the Mac needs for training and analysis. |
| `setup_models.sh` | Downloads `models/hand_landmarker.task`. |

**Results (committed)**

| Folder | What is in it |
|---|---|
| `results/` | HaGRID test results of the deployed model (`metrics.json`, confusion matrices) and the stick-figure pictures. |
| `results_pi/` | The run on the Pi with our 120 photos: metrics, every prediction, confusion matrices, gallery. |
| `results/final/` | Comparison experiments and figures used on the final slides. |

**Not in git (local only):** `data/` (HaGRID download, features CSV, our photos),
`models/hand_landmarker.task`, `.venv/`.

### `mac_controller/` (C++; runs on the MacBook)

Detailed notes are in `mac_controller/README.md`.

| File | What it is |
|---|---|
| `include/gesture.h` | The `Gesture` enum (`Previous`, `Next`, `Pause`, `Shuffle`, `VolumeUp`, `VolumeDown`, `None`) and `toString()`. These strings are the network protocol. |
| `include/player.h`, `src/player.cpp` | `Player`: a thin wrapper around libmpdclient. `handle(Gesture)` runs one command on MPD, clamps volume to 0 to 100 in steps of 15, starts playback if MPD is stopped, and reconnects and retries once if the connection was dropped (MPD drops idle clients after 60 s). Knows nothing about cameras or the network. |
| `src/gesture_server.cpp` | **The program you run for the demo on the Mac.** Listens on TCP port 5005, reads one action name per line from the Pi, and calls `Player::handle()`. Logs every command with a timestamp. It is `test_player.cpp` with the network instead of the keyboard. |
| `src/test_player.cpp` | Keyboard test without the Pi: `n` next, `p` previous, `t` pause, `s` shuffle, `u` / `d` volume, `q` quit and stop MPD. |
| `CMakeLists.txt` | Builds the `player` library and the `test_player` and `gesture_server` programs. |
| `scripts/mpd.sh` | `start`: writes a project-only MPD config, (re)starts MPD, queues every song in `music/`, turns repeat on and starts playing. `stop`, `status`. |
| `config/mpd.*.conf` | MPD config templates per audio output: `mac` (default on macOS), `pi` (PipeWire), `pi-alsa` (wired), `null` (silent, for testing). |
| `music/` | The 5 short mp3s MPD plays. MPD sees only this folder. |

## 4. One-time setup

### Both machines on the same network

Campus and dorm Wi-Fi block devices from talking to each other. **Put the Pi and the Mac on the
same phone hotspot.** On an iPhone, keep the Personal Hotspot page open while the Pi boots.
Find the IPs:

- Mac: `ipconfig getifaddr en0` (ours was `172.20.10.10`)
- Pi: it was `172.20.10.11`. If not, scan from the Mac:
  `for i in $(seq 2 14); do ping -c1 -W 300 172.20.10.$i >/dev/null && echo 172.20.10.$i; done`
- `raspberrypi.local` does not resolve over the hotspot; use the IP: `ssh <user>@<PI_IP>`.

The hotspot can give a device a different IP next time: always check before a session.

### MacBook (music side)

```bash
# Homebrew, if `brew` is missing (then run the "Next steps" lines it prints)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

brew install mpd mpc libmpdclient pkg-config cmake   # tested: MPD 0.25.1, libmpdclient 2.27
git clone https://github.com/dongbosun/touchless-music-controller.git
cd touchless-music-controller/mac_controller
mkdir -p build && cd build && cmake .. && make && cd ..
```

### Raspberry Pi (recognizer side)

Tested on a Raspberry Pi 4 Model B (4 GB), Raspberry Pi OS 64-bit (Debian 13), Arducam CSI camera.

```bash
sudo apt install -y python3-picamera2 git        # camera library for the system Python
curl -LsSf https://astral.sh/uv/install.sh | sh  # uv, to get a Python 3.12 venv
git clone https://github.com/dongbosun/touchless-music-controller.git
cd touchless-music-controller/pi_recognizer
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-pi-lock.txt
bash setup_models.sh                              # downloads models/hand_landmarker.task
```

Check: `source .venv/bin/activate && python live_demo.py --image <some hand photo>` prints a
prediction.

## 5. Running the full system (demo checklist)

1. Phone hotspot on, page open. Pi powered and on the hotspot. Mac on the hotspot.
2. **Mac, Terminal window 1, music:**
   ```bash
   cd touchless-music-controller/mac_controller
   scripts/mpd.sh start          # music starts playing, repeat on
   ```
3. **Mac, Terminal window 2, receiver:**
   ```bash
   cd touchless-music-controller/mac_controller
   ./build/gesture_server        # "Waiting for the Pi on port 5005"
   ```
   The first time, macOS asks whether to accept incoming connections: Allow.
4. **Mac, window 3:** `ipconfig getifaddr en0`, then `ssh <user>@<PI_IP>`.
5. **Pi (in the SSH window):**
   ```bash
   cd ~/touchless-music-controller && git pull
   cd pi_recognizer && source .venv/bin/activate
   python live_demo.py --mac <MAC_IP>
   ```
6. Show 1 to 5 fingers about 1 m from the camera. The Pi prints `GESTURE: four` and
   `-> Mac: Next sent`; the Mac prints `[time] <PI_IP>: Next ok`; the music changes.
   Lower the hand between repeats.
7. To watch the player state in another Mac window:
   `while true; do clear; mpc status; sleep 1; done`

**Stopping:** Ctrl+C (if it does not work in your terminal: switch the keyboard to an English
input source, or use Ctrl+\, or press Enter then `~` then `.` to close the SSH session).
`scripts/mpd.sh stop` stops the music server.

## 6. Testing each half alone

| What | Where | Command | Expected |
|---|---|---|---|
| MPD + Kenny's `Player`, no network | Mac | `./build/test_player`, then type `n`, `u`, `s` + Enter | `Next ok` etc., music changes |
| Mac receiver, no Pi | Mac | `printf 'Next\nVolumeUp\n' \| nc localhost 5005` | two `ok` lines in the `gesture_server` window |
| Pi to Mac link, no camera | Pi | `python mac_link.py --mac <MAC_IP> Next VolumeUp` | `Next sent`, `VolumeUp sent`, music changes |
| Recognizer on one photo | Pi | `python live_demo.py --image data/arducam_test/four/four_1m_000.jpg` | `Prediction: four` |
| Recognizer on all 120 photos | Pi | `python eval_testset.py --root data/arducam_test` | `acc_mlp_all: 0.8` (MLP alone), confusion matrices |
| Camera, no Mac | Pi | `python live_demo.py` | `GESTURE: ...` lines, about 8 fps |

`eval_testset.py` writes into `results/`; do not commit those files (the reported Pi run is in
`results_pi/`).

## 7. Training, evaluation and the slide figures (Mac)

Use a Python environment with the packages in `pi_recognizer/requirements-mac.txt`.

```bash
cd pi_recognizer
bash setup_models.sh                                   # MediaPipe hand model
bash download_data.sh                                  # HaGRID sample, about 1 GB
python extract_landmarks.py --root data/raw --out data/hagrid_features.csv
python train.py --features data/hagrid_features.csv    # -> models/gesture_mlp.npz, results/
python experiments.py && python make_figs.py           # -> results/final/ (needs data/arducam_test/)
python visualize.py hagrid && python visualize.py ours # stick-figure pictures
```

Training details: 7,505 hands from 3,254 people; split by person into 6,023 training hands
(2,603 people) and 1,482 test hands (651 other people); training set doubled with mirrored
hands (12,046 rows); MLP 63 > 128 > 64 > 6 with ReLU, Adam (learning rate 0.001, batch 200),
L2 penalty 0.001, early stopping on 10% of the training rows with patience 10 (about 30
epochs); training takes 0.5 s. The deployed model was trained with Python 3.11 (library
versions not recorded); a re-run with scikit-learn 1.9.1, numpy 2.5.3 and pandas 3.0.5 on the
same split gives 96.3% (deployed: 96.4%). After retraining, commit the new `models/gesture_mlp.npz` and
`git pull` on the Pi.

## 8. Results

| Test | Result |
|---|---|
| HaGRID test users (1,482 hands), our MLP | **96.4%** accuracy, macro F1 0.963 |
| HaGRID test users, finger-count rule (no training) | 82.1% |
| Our 120 Arducam photos on the Pi, MLP alone | 80.0% (95.0% on gestures 1 to 5; 'none' 5%) |
| Our 120 Arducam photos, MLP + rule hybrid (default) | **94.2%** ('none' 90%) |
| Live, one session | 13 of 13 gestures delivered and executed |
| Speed on the Pi | 7.5 to 8 fps; 96 to 124 ms per frame (MediaPipe); MLP 0.46 ms |

Other classifiers on the same features: logistic regression 86.8%, k-NN 95.5% (stores all 12k
training rows), random forest 95.2% (100k tree nodes). Details and figures: `results/final/`.

## 9. How we work with this repo

- Both machines have the **whole** repo; the Pi only runs `pi_recognizer/`, the Mac only runs
  `mac_controller/`.
- Edit code on a laptop, then `git add`, `git commit`, `git push`. The Pi only does `git pull`
  and never edits, so it never needs a GitHub login and never conflicts.
- `git pull` before you start, `git push` when you are done. Simon owns `pi_recognizer/`, Kenny
  owns `mac_controller/`; tell the other person before changing their folder.
- Change the action names in section 2 only together.

## 10. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Pi: `Cannot reach the Mac` | Not on the same hotspot, wrong IP, or macOS firewall: check `ipconfig getifaddr en0`, allow `gesture_server` in System Settings > Network > Firewall. |
| Mac: `MPD error: Connection closed by the server` / `Broken pipe`, then `ok` | Normal: MPD drops connections idle for 60 s and `Player` reconnects. |
| Mac: `Not playing` | Started without `scripts/mpd.sh start` (which turns repeat on). Run it again. |
| `Could not reach MPD` | MPD is not running: `scripts/mpd.sh start`. |
| Mac: `bind/listen: Address already in use` | An older `gesture_server` is still running: close its window or run `pkill -f gesture_server`, then start it again. |
| Pi: camera error or no frames | A previous run still holds the camera: `pkill -f live_demo.py; pkill -f cam_stream.py`. |
| Pi: `Illegal instruction` when importing mediapipe | Wrong MediaPipe version: use the `.venv` built from `requirements-pi-lock.txt` (mediapipe 0.10.18, Python 3.12). |
| Pi: `Error in cpuinfo`, `W0000 ... feedback manager` lines | Harmless MediaPipe start-up messages. |
| A gesture does not repeat | By design: lower the hand, then show it again. |
| Volume changes but sounds the same | The Mac's own volume is low: MPD's software volume scales the Mac output. |
