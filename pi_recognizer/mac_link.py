"""Send confirmed gestures from the Pi to the MacBook (mac_controller/gesture_server).

Protocol: plain text over TCP, one action name per line, e.g. "VolumeUp\\n".
The action names match toString() in mac_controller/include/gesture.h.

Test from any machine, without the camera:
    python mac_link.py --mac 192.168.1.20 Next VolumeUp
"""
import argparse
import select
import socket
import time

# Our classifier's classes -> the controller's actions. 'none' never sends anything.
GESTURE_TO_ACTION = {
    "one": "VolumeUp",
    "two": "VolumeDown",
    "three": "Previous",
    "four": "Next",
    "five": "Shuffle",
}
PORT = 5005


class MacLink:
    """Keeps one TCP connection to the Mac and reconnects if it drops."""

    def __init__(self, host, port=PORT):
        self.addr = (host, port)
        self.sock = None

    def _connect(self):
        try:
            self.sock = socket.create_connection(self.addr, timeout=2)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"Connected to the Mac at {self.addr[0]}:{self.addr[1]}")
        except OSError as e:
            print(f"Cannot reach the Mac at {self.addr[0]}:{self.addr[1]} ({e})")
            self.sock = None

    def _peer_closed(self):
        """The Mac never sends data, so a readable socket means it closed the connection."""
        try:
            readable, _, _ = select.select([self.sock], [], [], 0)
            return bool(readable) and self.sock.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def send(self, action):
        """Send one action name. Returns True if it was sent."""
        if self.sock is not None and self._peer_closed():
            self.sock.close()
            self.sock = None
        for _ in range(2):  # second try after a reconnect
            if self.sock is None:
                self._connect()
                if self.sock is None:
                    return False
            try:
                self.sock.sendall((action + "\n").encode())
                return True
            except OSError:
                self.sock.close()
                self.sock = None
        return False

    def send_gesture(self, gesture):
        """Map a classifier label (one..five) to an action and send it."""
        action = GESTURE_TO_ACTION.get(gesture)
        return self.send(action) if action else False

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mac", required=True, help="the MacBook's IP address")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("actions", nargs="+", help="VolumeUp VolumeDown Previous Next Shuffle Pause")
    a = ap.parse_args()
    link = MacLink(a.mac, a.port)
    for act in a.actions:
        print(act, "sent" if link.send(act) else "NOT sent")
        time.sleep(0.3)
    link.close()
