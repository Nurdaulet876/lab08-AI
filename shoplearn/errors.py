"""The one exception type the command line turns into a short message and a non-zero exit."""


class ShoplearnError(Exception):
    """A problem the user can fix: a bad argument, a missing or damaged checkpoint, a mismatch."""
