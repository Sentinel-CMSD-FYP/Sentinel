"""Compression of large JSON answers.

The replay of ten minutes at one sample a second is about 90 MB of JSON (576 cells in each of 600
frames). Through the tunnel that took 26 s and the screen gave up. JSON compresses about 16 times,
so a plain answer above ``MIN_BYTES`` is gzipped when the client accepts it. Streaming answers
(live video) are never touched, and neither is anything that is already encoded.
"""

from __future__ import annotations

import gzip

from django.utils.cache import patch_vary_headers

MIN_BYTES = 64 * 1024


class GzipLargeJsonMiddleware:
    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        response = self.get_response(request)
        if (response.streaming or response.has_header("Content-Encoding")
                or "gzip" not in request.headers.get("Accept-Encoding", "")
                or not response.get("Content-Type", "").startswith("application/json")
                or len(response.content) < MIN_BYTES):
            return response
        response.content = gzip.compress(response.content, compresslevel=1)
        response["Content-Encoding"] = "gzip"
        response["Content-Length"] = str(len(response.content))
        patch_vary_headers(response, ("Accept-Encoding",))
        return response
