# Music Controller (MPD)

The music-controller half of the touchless music player. It controls MPD (Music Player Daemon)
through libmpdclient. There is no camera or OpenCV here yet.

```
test_player (client)  --commands-->  MPD (server, plays the audio)  -->  speaker
                                         |
                                         +-- plays ONLY the files in music/
```

MPD is the server and must be running. `test_player` is a client that sends it commands.

## Features

| Key | `Gesture` | MPD action |
|---|---|---|
| `n` | `Next` | next song |
| `p` | `Previous` | previous song |
| `t` | `Pause` | toggle pause/resume |
| `s` | `Shuffle` | shuffle the current queue once |
| `u` | `VolumeUp` | volume +5 (max 100) |
| `d` | `VolumeDown` | volume -5 (min 0) |

The `Gesture` enum (`include/gesture.h`) is the interface to the future camera code: the
recognizer will output a `Gesture`, and `Player::handle(Gesture)` does the rest.

## The music folder

MPD plays only the files in this project's `music/` folder, so everyone who clones the repository
hears the same songs. `scripts/mpd.sh` writes a project-specific MPD config (`.mpd/mpd.conf`,
not committed) that points at it, so you never edit paths by hand.

- Put `.mp3` files (or subfolders of them) into `music/`, then run `scripts/mpd.sh start` again.
- Five short mp3s are included so it works right after cloning.
- Only commit music you have the right to share (royalty-free or Creative Commons). Keep it to
  about 5-10 songs.
- Nothing else on your computer is visible to MPD.

## Mac setup (laptop speaker)

```
brew install mpd mpc libmpdclient pkg-config
scripts/mpd.sh start       # starts MPD, queues everything in music/, repeat on, starts playing
mpc volume 40
```

`start` also restarts any MPD you already had running, so the project config is the one in use.

## Build and run the controller

Without CMake:
```
g++ -std=c++17 -Iinclude src/player.cpp src/test_player.cpp \
    $(pkg-config --cflags --libs libmpdclient) -o test_player
```
Or with CMake: `mkdir build && cd build && cmake .. && make`.

With MPD running (from this folder):
```
./build/test_player        # or ./test_player if you built with g++
```
Type `n`, `p`, `t`, `s`, `u`, `d` (then Enter), or `q` to quit and stop the MPD server.
In another terminal, `mpc status` shows the track and volume, and `mpc playlist` shows the queue order.

## Raspberry Pi

The C++ code is unchanged. On the Pi:
```
sudo apt install build-essential pkg-config libmpdclient-dev mpd mpc
sudo systemctl disable --now mpd        # turn off the system-wide MPD; ours runs as your user
scripts/mpd.sh start                    # Bluetooth/desktop audio (PipeWire template)
MPD_TEMPLATE=pi-alsa scripts/mpd.sh start   # wired: 3.5 mm jack, HDMI, USB speaker
```
Audio templates are in `config/`: `mac`, `pi` (PipeWire; use `pulse` instead of `pipewire` in the
file if your OS needs it), `pi-alsa`, and `null` (silent, for testing). The default is `mac` on
macOS and `pi` elsewhere. Pair the Bluetooth speaker with `bluetoothctl` first.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `Could not reach MPD` / `Connection refused` | MPD is not running or not ready: `scripts/mpd.sh start` |
| `Songs queued: 0` | `music/` has no audio files. Add some and run `start` again |
| `MPD has no mixer` | The config needs `mixer_type "software"` (all templates have it) |
| Next/previous do nothing | Nothing queued: `scripts/mpd.sh start`. If MPD was stopped, the first next/previous/pause starts playback |
| `Connection closed by the server` | Normal: MPD drops clients idle for 60 s. `Player` reconnects and retries automatically |
| `exception: ... database: No such file` on first start | Normal. MPD creates its database on the first scan |
| Shuffle seems to do nothing | It reorders the queue once; look at `mpc playlist`, not the current song |
| `Address already in use` (Pi) | The system MPD is running: `sudo systemctl disable --now mpd` |
| MPD dies shortly after `mpc play` | Run `mpd --no-daemon --verbose .mpd/mpd.conf` and read the last lines |

## Design notes

- `Player` knows nothing about cameras or debouncing. Hold-time and cooldown belong in the
  gesture code, not here.
- If MPD restarts or drops an idle connection (after 60 s), `Player` reconnects and retries
  the command once. On macOS the socket is set to `SO_NOSIGPIPE`, so a closed connection
  cannot kill the program before it reconnects.
- If MPD is stopped (the queue ran out), next/previous/pause start playback instead of failing.
  `scripts/mpd.sh start` turns repeat on, so the queue normally never runs out.

## Tested

On Ubuntu with a real MPD server and a silent audio output: the project's `music/` folder is the
only library MPD sees (also when another MPD was already running), next, previous, shuffle,
volume +/-5, clamping at 0 and 100, reconnect after an MPD restart, and the empty-folder and
bad-template messages. Not yet run on macOS or a Raspberry Pi by me.
