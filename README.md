# Touchless Music Controller

CS 244 (Fall 2026) final project, Kenny Kim and Simon Sun.

Show 1 to 5 fingers to a Raspberry Pi camera, and the music playing on a MacBook changes.

```
 RASPBERRY PI  (pi_recognizer/, Python, Simon)              MACBOOK  (mac_controller/, C++, Kenny)
 ┌─────────────────────────────────────────────┐            ┌──────────────────────────────────────────┐
 │ Arducam -> MediaPipe -> our MLP -> 3-frame  │  Wi-Fi     │ gesture_server -> Player::handle() -> MPD │ -> speaker
 │ confirm -> "four" -> "Next"                 │ ─────────> │                                          │
 └─────────────────────────────────────────────┘ "Next\n"   └──────────────────────────────────────────┘
```

## The one contract between the two halves

Plain text over TCP, port **5005**, **one action name per line**, spelled exactly as
`toString()` in `mac_controller/include/gesture.h`:

`VolumeUp`, `VolumeDown`, `Previous`, `Next`, `Shuffle`, `Pause`

As long as both sides keep this format, each of us can change our own folder freely.

| Finger count (Pi classifier) | Action sent | What MPD does |
|---|---|---|
| one | `VolumeUp` | volume +15 |
| two | `VolumeDown` | volume -15 |
| three | `Previous` | previous song |
| four | `Next` | next song |
| five | `Shuffle` | shuffle, then jump to a new song |
| none (fist, no hand) | nothing | nothing |
| (no gesture yet) | `Pause` | toggle pause |

The mapping lives on the Pi side, in `GESTURE_TO_ACTION` in `pi_recognizer/mac_link.py`.

## Who owns what

| Folder | Runs on | Owner | Details |
|---|---|---|---|
| `pi_recognizer/` | Raspberry Pi (training on the Mac) | Simon | `pi_recognizer/README.md` |
| `mac_controller/` | MacBook | Kenny | `mac_controller/README.md` |

Glue code (new for the final): `pi_recognizer/mac_link.py` (sender), the `--mac` option in
`pi_recognizer/live_demo.py`, and `mac_controller/src/gesture_server.cpp` (receiver, the network
version of `test_player.cpp`).

## Run the full system

**1. MacBook: start the music and the receiver**
```
cd mac_controller
brew install mpd mpc libmpdclient pkg-config cmake   # first time only
scripts/mpd.sh start && mpc play
mkdir -p build && cd build && cmake .. && make && cd ..
./build/gesture_server                 # prints "Waiting for the Pi on port 5005"
ipconfig getifaddr en0                 # the Mac's IP address, needed on the Pi
```
The first time, macOS may ask whether `gesture_server` can accept incoming connections: allow it.

**2. Raspberry Pi: start the recognizer**
```
cd pi_recognizer
# first-time setup: see pi_recognizer/README.md, section 3 (venv, mediapipe, setup_models.sh)
python live_demo.py --mac <MAC_IP>
```
Each confirmed gesture prints `GESTURE: four` and `-> Mac: Next sent`, and the Mac prints
`[12:03:41] <PI_IP>: Next ok`.

## Test each half alone

- **Mac side without the Pi** (on the Mac): `printf 'Next\nVolumeUp\n' | nc localhost 5005`
- **Link without the camera** (on the Pi or any laptop): `python pi_recognizer/mac_link.py --mac <MAC_IP> Next VolumeUp`
- **Controller without the network**: `./build/test_player`, then type `n p t s u d`

## Network note

Both machines must be on the same network and able to reach each other. Campus Wi-Fi
often blocks device-to-device traffic. If the Pi prints `Cannot reach the Mac`, put both
the Pi and the Mac on a phone hotspot.

## Tested

The full chain (Python sender -> TCP -> `gesture_server` -> `Player` -> MPD) was tested on Linux
with a silent MPD output: all five gestures map to the right MPD commands, `none` sends
nothing, unknown text is ignored, and the Pi side reconnects after the Mac server restarts.
Not yet run on the real Pi + MacBook over Wi-Fi.
