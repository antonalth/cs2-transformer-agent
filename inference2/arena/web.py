"""One private Steam console. No direct VNC, Docker socket or Steam volume here."""
import asyncio
from collections import deque
import os
from pathlib import Path
import secrets
import ssl
import time

from aiohttp import web, WSMsgType

ORIGIN = os.environ["ORIGIN"]
PASSWORD = Path("/secure/password.txt").read_bytes().strip()
if len(PASSWORD) < 24:
    raise ValueError("Generate a strong console password with arena init")
COOKIE = "__Host-arena"
TTL = 8 * 3600
failures = deque()
sessions = {}


def authorized(request):
    return sessions.get(request.cookies.get(COOKIE), 0) > time.monotonic()


@web.middleware
async def protect(request, handler):
    if "https://" + request.host != ORIGIN:
        raise web.HTTPForbidden()
    if request.method == "POST" or request.path == "/desktop":
        if request.headers.get("Origin") != ORIGIN:
            raise web.HTTPForbidden()
    if request.path not in {"/", "/login", "/screen.css"} and not authorized(request):
        raise web.HTTPUnauthorized()
    return await handler(request)


async def headers(request, response):
    response.headers.update({
        "Cache-Control": "no-store",
        "X-Frame-Options": "DENY",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "same-origin",
        "Content-Security-Policy": "default-src 'self'; connect-src 'self' " +
            ORIGIN.replace("https:", "wss:") + "; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; frame-ancestors 'none'; form-action 'self'; base-uri 'none'",
    })


async def index(request):
    return web.FileResponse("console.html" if authorized(request) else "login.html")


async def login(request):
    supplied = (await request.post()).get("password", "")
    now = time.monotonic()
    while failures and failures[0] < now - 60:
        failures.popleft()
    if len(failures) >= 8:
        raise web.HTTPTooManyRequests(text="Please wait a minute and try again.")
    if not isinstance(supplied, str) or not secrets.compare_digest(supplied.encode(), PASSWORD):
        failures.append(now)
        raise web.HTTPSeeOther("/#retry")
    token = secrets.token_urlsafe(32)
    sessions.clear()  # a new login disconnects any other viewer
    sessions[token] = now + TTL
    response = web.HTTPSeeOther("/")
    response.set_cookie(COOKIE, token, max_age=TTL, httponly=True, secure=True, samesite="Strict")
    raise response


async def logout(request):
    sessions.pop(request.cookies.get(COOKIE), None)
    response = web.HTTPSeeOther("/")
    response.del_cookie(COOKIE, secure=True, samesite="Strict")
    raise response


async def desktop(request):
    ws = web.WebSocketResponse(protocols=("binary",), compress=False, heartbeat=20)
    if not ws.can_prepare(request).ok:
        raise web.HTTPBadRequest()
    reader, writer = await asyncio.open_connection("127.0.0.1", 5900)
    tasks = set()

    async def output():
        while authorized(request) and (buf := await reader.read(65536)):
            await ws.send_bytes(buf)

    async def inputs():
        async for message in ws:
            if not authorized(request) or message.type != WSMsgType.BINARY:
                break
            writer.write(message.data)
            await writer.drain()

    async def expiry():
        while authorized(request):
            await asyncio.sleep(1)

    try:
        await ws.prepare(request)
        tasks = {asyncio.create_task(fn()) for fn in (output, inputs, expiry)}
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        await ws.close()
    return ws


def application():
    app = web.Application(middlewares=[protect], client_max_size=1024)
    app.on_response_prepare.append(headers)
    app.router.add_get("/", index)
    app.router.add_post("/login", login)
    app.router.add_post("/logout", logout)
    app.router.add_get("/desktop", desktop)
    for name in ("screen.css", "console.js"):
        app.router.add_get("/" + name, lambda request, path=name: web.FileResponse(path))
    for name in ("core", "vendor"):
        app.router.add_static("/" + name, Path("/opt/novnc") / name)
    return app


if __name__ == "__main__":
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain("/secure/cert.pem", "/secure/key.pem")
    web.run_app(application(), host="0.0.0.0", port=8443, ssl_context=context, access_log=None)
