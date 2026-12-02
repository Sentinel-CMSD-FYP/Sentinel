"""Settings of the test suite: the development settings, whatever DJANGO_DEBUG the shell has.

CI runs with DJANGO_DEBUG=0 (production like) for the lint and migration checks; the tests build
their own requests (host ``testserver``, no https) and so need the development settings."""

import os

os.environ["DJANGO_DEBUG"] = "1"

from .settings import *  # noqa: E402, F401, F403
