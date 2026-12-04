#!/bin/sh
# Usage: scripts/mpd.sh start | stop | status
#
# start: builds .mpd/mpd.conf for THIS project, (re)starts MPD with it, scans music/,
#        queues every song in music/, turns repeat on and starts playing.
#        MPD only sees the files in this project's music/ folder.
#        Any MPD you already started as the same user is restarted with the project config.
#
# Audio output template (config/mpd.<name>.conf), chosen by OS unless you set MPD_TEMPLATE:
#   mac (default on macOS), pi (default elsewhere, PipeWire/Bluetooth), pi-alsa (wired), null (silent)
#   example: MPD_TEMPLATE=pi-alsa scripts/mpd.sh start
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="$ROOT/.mpd"
CONF="$STATE/mpd.conf"
if [ -n "$MPD_TEMPLATE" ]; then
    TEMPLATE="$MPD_TEMPLATE"
elif [ "$(uname)" = "Darwin" ]; then
    TEMPLATE=mac
else
    TEMPLATE=pi
fi

stop_mpd() {
    if pgrep -u "$(id -u)" -x mpd >/dev/null; then
        pkill -u "$(id -u)" -x mpd || true
        i=0
        while pgrep -u "$(id -u)" -x mpd >/dev/null; do
            i=$((i + 1))
            [ "$i" -gt 20 ] && break
            sleep 0.25
        done
        return 0
    fi
    return 1
}

case "${1:-start}" in
start)
    TEMPLATE_FILE="$ROOT/config/mpd.$TEMPLATE.conf"
    if [ ! -f "$TEMPLATE_FILE" ]; then
        echo "No such template: $TEMPLATE_FILE" >&2
        exit 1
    fi
    mkdir -p "$ROOT/music" "$STATE/playlists"
    sed "s|@ROOT@|$ROOT|g" "$TEMPLATE_FILE" > "$CONF"

    stop_mpd || true
    mpd "$CONF"
    i=0
    until mpc status >/dev/null 2>&1; do
        i=$((i + 1))
        if [ "$i" -gt 20 ]; then
            echo "MPD did not start. Run: mpd --no-daemon --verbose $CONF" >&2
            echo "On a Raspberry Pi, 'Address already in use' means the system service is" >&2
            echo "running: sudo systemctl disable --now mpd" >&2
            exit 1
        fi
        sleep 0.5
    done
    mpc update --wait >/dev/null
    mpc clear >/dev/null
    mpc add / >/dev/null 2>&1 || true
    mpc repeat on >/dev/null   # loop the queue, so playback never runs out and stops
    N=$(mpc playlist | wc -l | tr -d ' ')
    echo "MPD is running (audio template: $TEMPLATE). Music folder: $ROOT/music"
    echo "Songs queued: $N"
    if [ "$N" -eq 0 ]; then
        echo "No songs found. Add audio files (mp3, wav, ...) to music/ and run this again."
    else
        mpc play >/dev/null
        echo "Playing (repeat on). Check with: mpc status"
    fi
    ;;
stop)
    stop_mpd && echo "MPD stopped" || echo "MPD was not running"
    ;;
status)
    mpc status
    ;;
*)
    echo "Usage: $0 start|stop|status" >&2
    exit 1
    ;;
esac
