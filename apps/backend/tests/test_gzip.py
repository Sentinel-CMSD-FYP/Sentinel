import gzip
import json

from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from django.test import RequestFactory

from apps.ops.middleware import MIN_BYTES, GzipLargeJsonMiddleware


def run(response, accept="gzip, deflate"):
    request = RequestFactory().get("/x", HTTP_ACCEPT_ENCODING=accept)
    return GzipLargeJsonMiddleware(lambda r: response)(request)


def big():
    return JsonResponse([{"cellId": "C-001-001", "densityPerSqM": 0.5}] * 4000, safe=False)


def test_large_json_is_gzipped_and_decodes_to_the_same_data():
    plain = json.loads(big().content)
    out = run(big())
    assert out["Content-Encoding"] == "gzip"
    assert len(out.content) < MIN_BYTES
    assert int(out["Content-Length"]) == len(out.content)
    assert "Accept-Encoding" in out["Vary"]
    assert json.loads(gzip.decompress(out.content)) == plain


def test_small_json_is_left_alone():
    out = run(JsonResponse({"status": "ok"}))
    assert not out.has_header("Content-Encoding")


def test_client_without_gzip_gets_plain_json():
    out = run(big(), accept="identity")
    assert not out.has_header("Content-Encoding")
    assert len(json.loads(out.content)) == 4000


def test_streaming_and_other_types_are_not_compressed():
    stream = StreamingHttpResponse(iter([b"x" * 100]), content_type="application/json")
    assert not run(stream).has_header("Content-Encoding")
    video = HttpResponse(b"x" * (MIN_BYTES + 10), content_type="video/mp4")
    assert not run(video).has_header("Content-Encoding")
