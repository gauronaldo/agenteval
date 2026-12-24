class InfrastructureError(Exception):
    """API failure, rate limit or timeout. The run is retried and never counted as an agent failure."""


class ConfigurationError(Exception):
    """Bad key, unknown model and so on. Retrying cannot help, so the whole batch stops."""
