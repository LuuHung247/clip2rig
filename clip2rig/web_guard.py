"""What every request passes first, and what every answer tells the browser."""

from flask import request

READING = ("GET", "HEAD", "OPTIONS")
HEADERS = {"Content-Security-Policy": "frame-ancestors 'none'", "X-Content-Type-Options": "nosniff"}


def install(app):
    """Before any other before_request of the app: those already act on the request."""
    app.before_request(own_page_only)
    app.after_request(say_headers)


def own_page_only():
    """No login stands before the API, so a page of another site or port may not change anything through the
    browser. A program sends neither header."""
    if request.method in READING:
        return None
    origin = request.headers.get("Origin")
    if (origin and origin.partition("://")[2] != request.host
            or request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")):
        return {"error": "The request came from another page and was refused. Open the clip2rig page."}, 403
    return None


def say_headers(response):
    for name, value in HEADERS.items():
        response.headers.setdefault(name, value)
    return response
