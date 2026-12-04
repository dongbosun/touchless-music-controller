#pragma once
#include <string>
#include "gesture.h"

struct mpd_connection;

// Thin wrapper around libmpdclient. Knows nothing about cameras or debouncing.
class Player {
public:
    explicit Player(std::string host = "localhost", unsigned port = 6600);
    ~Player();
    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    bool connected() const { return conn_ != nullptr; }
    // Executes the action for a gesture. Returns true on success.
    bool handle(Gesture g);
    // Stops the MPD server process.
    bool stopServer();

private:
    bool ensureConnection();
    bool execute(Gesture g);  // one attempt; drops the connection on fatal errors

    mpd_connection* conn_ = nullptr;
    std::string host_;
    unsigned port_;
    static constexpr int kVolumeStep = 15;  // 5 was hard to hear
};
