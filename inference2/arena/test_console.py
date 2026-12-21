"""Check the real TLS console on initial setup. Successful login replaces the current viewer."""
import asyncio
import os
from pathlib import Path
import ssl

import aiohttp


async def check():
    url = os.environ["ORIGIN"]
    context = ssl.create_default_context(cafile="/secure/cert.pem")
    jar = aiohttp.CookieJar(unsafe=True)  # private IP literal
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context),
                                     cookie_jar=jar, base_url=url) as s:
        origin = {"Origin": url}
        assert "Unlock desktop" in await (await s.get("/")).text()
        assert (await s.get("/desktop", headers=origin)).status == 401
        assert (await s.get("/core/rfb.js")).status == 401
        assert (await s.post("/login")).status == 403
        assert "Unlock desktop" in await (await s.post("/login", headers=origin, data={"password":"bad"})).text()
        ok = await s.post("/login", headers=origin, data={"password": Path("/secure/password.txt").read_text().strip()})
        assert "Lock console" in await ok.text()
        assert (await s.get("/desktop", headers={"Origin":"https://other.invalid"})).status == 403
        assert (await s.get("/core/rfb.js")).status == 200
        assert (await s.get("/console.js")).status == 200
        async with s.ws_connect("/desktop", origin=url, protocols=["binary"]) as ws:
            greeting = await ws.receive_bytes()
            assert greeting.startswith(b"RFB ")
            await s.post("/logout", headers=origin)
            assert (await ws.receive(timeout=3)).type == aiohttp.WSMsgType.CLOSE
        assert (await s.get("/desktop", headers=origin)).status == 401
        print("TLS, login, origin, RFB handshake, revocation passed")


if __name__ == "__main__":
    asyncio.run(check())
