"""Errors that are safe to show to the athlete."""


class FriendlyError(Exception):
    """A problem whose message is written for the athlete, so the website can show it as-is.

    Why a special type? Job records are readable through the API. A normal crash message can
    contain ffmpeg's output or file paths on the server (which include the computer's user name).
    So jobs only show the message of a FriendlyError; anything else gets a general message, and
    the full details go to the server log.
    """
