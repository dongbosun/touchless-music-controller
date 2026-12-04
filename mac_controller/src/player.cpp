#include "player.h"

#include <mpd/client.h>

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
    int result = std::system("./scripts/mpd.sh stop");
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
        ok = mpd_run_next(conn_);
        break;
    case Gesture::Previous:
        ok = mpd_run_previous(conn_);
        break;
    case Gesture::Pause:
        ok = mpd_run_toggle_pause(conn_);
        break;
    case Gesture::Shuffle:
        ok = mpd_run_shuffle(conn_);  // reorders the current queue once
        break;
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
