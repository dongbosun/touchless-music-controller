#pragma once

// The only thing the recognizer and the player need to agree on.
enum class Gesture { None, Previous, Next, Pause, Shuffle, VolumeUp, VolumeDown };

inline const char* toString(Gesture g) {
    switch (g) {
    case Gesture::Previous:   return "Previous";
    case Gesture::Next:       return "Next";
    case Gesture::Pause:      return "Pause";
    case Gesture::Shuffle:    return "Shuffle";
    case Gesture::VolumeUp:   return "VolumeUp";
    case Gesture::VolumeDown: return "VolumeDown";
    default:                  return "None";
    }
}
