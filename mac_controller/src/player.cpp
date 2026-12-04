#include "player.h"

#include <mpd/client.h>
#include <sys/socket.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

Player::Player(std::string host, unsigned port) : host_(std::move(host)), port_(port) {
    ensureConnection();
}

Player::~Player() {
    if (conn_) mpd_connection_free(conn_);
}

bool Player::ensureConnection() {
    if (conn_) return true;
    conn_ = mpd_connection_new(host_.c_str(), port_, 3000 /* ms timeout */);
    if (!conn_) {
        std::fprintf(stderr, "MPD: out of memory\n");
        return false;
    }
    if (mpd_connection_get_error(conn_) != MPD_ERROR_SUCCESS) {
        std::fprintf(stderr, "MPD connect failed: %s\n", mpd_connection_get_error_message(conn_));
        mpd_connection_free(conn_);
        conn_ = nullptr;
        return false;
    }
#ifdef SO_NOSIGPIPE
    // macOS: writing to a connection MPD already closed (it drops clients idle for 60 s)
    // raises SIGPIPE, which kills the program before the reconnect below can run.
    // Linux needs nothing here: libmpdclient already sends with MSG_NOSIGNAL.
    int one = 1;
    setsockopt(mpd_connection_get_fd(conn_), SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    return true;
}

bool Player::handle(Gesture g) {
    if (g == Gesture::None) return false;
    const bool wasConnected = conn_ != nullptr;
    bool ok = execute(g);
    // MPD restarted or the socket died: execute() dropped the connection, so retry once.
    if (!ok && wasConnected && !conn_) ok = execute(g);
    return ok;
}

bool Player::stopServer() {
#ifndef MC_ROOT
#define MC_ROOT "."  // built without CMake: run from the project folder
#endif
    // Absolute path (set by CMake), so this also works when run from build/.
    const std::string cmd = std::string("\"") + MC_ROOT + "/scripts/mpd.sh\" stop";
    int result = std::system(cmd.c_str());
    if (result != 0) {
        std::fprintf(stderr, "Could not stop MPD server\n");
        return false;
    }
    return true;
}

bool Player::execute(Gesture g) {
    if (!ensureConnection()) return false;

    bool ok = true;
    switch (g) {
    case Gesture::Next:
    case Gesture::Previous:
    case Gesture::Pause: {
        // When MPD is stopped (e.g. the queue ran out), it refuses next/previous with
        // "Not playing" and pause does nothing. Then any of these just starts playback.
        mpd_status* st = mpd_run_status(conn_);
        if (!st) { ok = false; break; }
        const bool stopped = mpd_status_get_state(st) == MPD_STATE_STOP;
        mpd_status_free(st);
        if (stopped)                      ok = mpd_run_play(conn_);
        else if (g == Gesture::Next)      ok = mpd_run_next(conn_);
        else if (g == Gesture::Previous)  ok = mpd_run_previous(conn_);
        else                              ok = mpd_run_toggle_pause(conn_);
        break;
    }
    case Gesture::Shuffle: {
        // Shuffling only reorders the queue behind the current song, which you cannot
        // hear. So shuffle, then jump to the next song of the new order.
        mpd_status* st = mpd_run_status(conn_);
        if (!st) { ok = false; break; }
        const bool stopped = mpd_status_get_state(st) == MPD_STATE_STOP;
        mpd_status_free(st);
        ok = mpd_run_shuffle(conn_) && (stopped ? mpd_run_play(conn_) : mpd_run_next(conn_));
        break;
    }
    case Gesture::VolumeUp:
    case Gesture::VolumeDown: {
        mpd_status* st = mpd_run_status(conn_);
        if (!st) { ok = false; break; }
        int vol = mpd_status_get_volume(st);  // -1 means MPD has no mixer
        mpd_status_free(st);
        if (vol < 0) {
            std::fprintf(stderr, "MPD has no mixer; set mixer_type \"software\" in mpd.conf\n");
            return false;
        }
        vol += (g == Gesture::VolumeUp) ? kVolumeStep : -kVolumeStep;
        vol = std::clamp(vol, 0, 100);
        ok = mpd_run_set_volume(conn_, static_cast<unsigned>(vol));
        break;
    }
    default:
        break;
    }

    if (!ok) {
        std::fprintf(stderr, "MPD error: %s\n", mpd_connection_get_error_message(conn_));
        // Recoverable errors (e.g. "no next song") keep the connection; fatal ones drop it.
        if (!mpd_connection_clear_error(conn_)) {
            mpd_connection_free(conn_);
            conn_ = nullptr;
        }
    }
    return ok;
}
