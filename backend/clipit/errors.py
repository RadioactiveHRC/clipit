"""Errors that are safe to show to the athlete."""

import logging

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)

CRASHED = "Something went wrong on ClipIt's side. Please try again."


class FriendlyError(Exception):
    """A problem whose message is written for the athlete, so the website can show it as-is.

    Why a special type? Job records are readable through the API. A normal crash message can
    contain ffmpeg's output or file paths on the server (which include the computer's user name).
    So jobs only show the message of a FriendlyError; anything else gets a general message, and
    the full details go to the server log.
    """


class PlainCrashes:
    """Turns a crash nobody planned for into one plain sentence (the details go to the server log).

    It has to sit INSIDE the CORS middleware (app.py). The framework's own "500" page is made outside of
    it, so it has no CORS headers, the browser hides it from the website, and the website can only say
    that ClipIt isn't running.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, watched_send)
        except Exception:
            if started:  # half an answer is already on its way: too late to send another one
                raise
            logger.exception("Crash while answering %s", scope["path"])
            await JSONResponse({"detail": CRASHED}, status_code=500)(scope, receive, send)
