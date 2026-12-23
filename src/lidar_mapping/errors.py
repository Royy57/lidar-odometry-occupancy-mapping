"""Exceptions that stop a run. Each one leaves a usable partial result behind."""


class LidarMappingError(Exception):
    """Base class for expected failures."""


class ConfigError(LidarMappingError):
    """A configuration value is unknown, has the wrong type or is out of range."""


class DataError(LidarMappingError):
    """Input data is missing, unreadable or inconsistent."""


class MapBoundsError(LidarMappingError):
    """The sensor left the fixed map area."""
