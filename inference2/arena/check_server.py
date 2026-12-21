"""Check this container's own private server through its normal Steam query interface."""
import socket
from pathlib import Path
import struct
import time

frame = Path("/frames/game.rgb")
stamp = 0
if frame.exists():
    with frame.open("rb") as f:
        stamp = struct.unpack("<Q", f.read(8))[0]
age = (time.monotonic_ns() - stamp) / 1e6
print(f"Game frame age {age:.1f} ms" if 0 <= age < 200 else "Game capture inactive")

with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
    client.settimeout(4)
    client.connect(("arena-server", 27015))
    request = b"\xff\xff\xff\xffTSource Engine Query\0"
    client.send(request)
    data = client.recv(4096)
    if data[4:5] == b"A":
        client.send(request + data[5:9])
        data = client.recv(4096)
    assert data[:5] == b"\xff\xff\xff\xffI", "Invalid query response"
    title, level, game, description, body = data[6:].split(b"\0", 4)
    # This CS2 LAN build reports visibility=0 even with a nonempty sv_password.
    # The plugin separately checks the server convar without logging its value.
    print(f"{title.decode()} / {level.decode()}, players {body[2]}, bots {body[4]}")
    assert title == b"Arena - Dust II" and level == b"de_dust2"
