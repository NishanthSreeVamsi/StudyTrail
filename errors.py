"""Common base so callers (UI, future agent tools) can handle every expected failure uniformly.
Messages on TutorError subclasses are safe to show to the user."""


class TutorError(Exception):
    pass
