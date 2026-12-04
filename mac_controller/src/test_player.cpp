// Keyboard test for the music controller. No camera needed.
#include <cstdio>
#include <iostream>

#include "player.h"

int main() {
    Player p;
    if (!p.connected()) {
        std::fprintf(stderr, "Could not reach MPD. Is it running? (try: mpc status)\n");
        return 1;
    }
    std::cout << "n=next p=previous t=pause/resume s=shuffle u=volume up d=volume down q=quit\n";
    char c;
    while (std::cin >> c && c != 'q') {
        Gesture g = Gesture::None;
        switch (c) {
        case 'n': g = Gesture::Next; break;
        case 'p': g = Gesture::Previous; break;
        case 't': g = Gesture::Pause; break;
        case 's': g = Gesture::Shuffle; break;
        case 'u': g = Gesture::VolumeUp; break;
        case 'd': g = Gesture::VolumeDown; break;
        default: continue;
        }
        std::cout << toString(g) << (p.handle(g) ? " ok\n" : " FAILED\n");
    }
    if (std::cin.eof()) {
        return 0;
    }
    std::cout << "Stopping MPD server...\n";
    return p.stopServer() ? 0 : 1;
}
