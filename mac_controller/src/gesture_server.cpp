// Network version of test_player: instead of reading keys from the keyboard, it reads
// gesture names sent by the Raspberry Pi over Wi-Fi and passes them to Player::handle().
//
// Protocol: plain text over TCP, one action name per line, exactly as toString() spells it:
//   VolumeUp, VolumeDown, Previous, Next, Shuffle, Pause
//
// Usage (MPD must be running: scripts/mpd.sh start):
//   ./gesture_server            # listens on port 5005
//   ./gesture_server 6000       # another port
// Test without the Pi, from another terminal on the Mac:
//   printf 'Next\nVolumeUp\n' | nc localhost 5005
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

#include "player.h"

// The reverse of toString() in gesture.h.
static Gesture fromString(const std::string& s) {
    for (Gesture g : {Gesture::Previous, Gesture::Next, Gesture::Pause, Gesture::Shuffle,
                      Gesture::VolumeUp, Gesture::VolumeDown}) {
        if (s == toString(g)) return g;
    }
    return Gesture::None;
}

static void logLine(const char* who, const std::string& msg, const char* result) {
    std::time_t t = std::time(nullptr);
    char ts[16];
    std::strftime(ts, sizeof ts, "%H:%M:%S", std::localtime(&t));
    std::printf("[%s] %s: %s %s\n", ts, who, msg.c_str(), result);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    const int port = argc > 1 ? std::atoi(argv[1]) : 5005;
    std::signal(SIGPIPE, SIG_IGN);  // a Pi that disconnects must not kill the server

    Player p;
    if (!p.connected()) {
        std::fprintf(stderr, "Could not reach MPD. Is it running? (try: scripts/mpd.sh start)\n");
        return 1;
    }

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);  // accept connections from other machines
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof addr) < 0 || listen(srv, 1) < 0) {
        std::perror("bind/listen");
        return 1;
    }
    std::printf("Waiting for the Pi on port %d (Ctrl+C to quit)\n", port);
    std::fflush(stdout);

    while (true) {
        sockaddr_in peer{};
        socklen_t len = sizeof peer;
        int c = accept(srv, reinterpret_cast<sockaddr*>(&peer), &len);
        if (c < 0) continue;
        char who[INET_ADDRSTRLEN];
        inet_ntop(AF_INET, &peer.sin_addr, who, sizeof who);
        std::printf("Connected: %s\n", who);
        std::fflush(stdout);

        std::string buf;
        char chunk[256];
        ssize_t n;
        while ((n = read(c, chunk, sizeof chunk)) > 0) {
            buf.append(chunk, static_cast<size_t>(n));
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty()) continue;
                Gesture g = fromString(line);
                if (g == Gesture::None) {
                    logLine(who, line, "(unknown, ignored)");
                } else {
                    logLine(who, line, p.handle(g) ? "ok" : "FAILED");
                }
            }
        }
        close(c);
        std::printf("Disconnected: %s\n", who);
        std::fflush(stdout);
    }
}
