from django.conf import settings
from django.urls import include, path

urlpatterns = [
    # First, so its /health (liveness without a token, SRS system health with one) answers.
    path("api/v1/", include("apps.ops.urls")),  # the site map of apps/web (SRS 3.1)
]
if settings.TIER1_API:  # no sign in on these, so not mounted on a deployed backend (settings.py)
    urlpatterns += [
        path("api/v1/", include("apps.pipeline.urls")),  # upload + runs; GET /clips unchanged
        path("api/v1/", include("apps.clips.urls")),
    ]
