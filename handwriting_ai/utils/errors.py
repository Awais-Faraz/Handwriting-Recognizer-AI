"""Project specific exceptions with user-friendly messages."""


class HandwritingAIError(Exception):
    """Base class for all expected errors."""


class ImageLoadError(HandwritingAIError):
    pass


class ModelNotAvailableError(HandwritingAIError):
    pass


class DatasetNotFoundError(HandwritingAIError):
    pass
