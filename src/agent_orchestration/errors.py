"""Exceptions raised by the orchestrator, tools, and providers."""


class OrchestrationError(Exception):
    """Base class for every error this package raises deliberately."""


class PlanError(OrchestrationError):
    """The model returned a plan that is not valid, runnable JSON."""


class StateError(OrchestrationError):
    """An action was attempted in a state that does not allow it."""


class ToolError(OrchestrationError):
    """Base class for tool failures."""


class UnknownToolError(ToolError):
    pass


class ToolPermissionError(ToolError):
    """The calling agent is not on the tool's allow-list."""


class ToolValidationError(ToolError):
    """Arguments did not match the tool's schema."""


class ToolTimeoutError(ToolError):
    pass


class ToolExecutionError(ToolError):
    """The tool itself raised, after all retries were exhausted."""


class ProviderError(OrchestrationError):
    """A model provider was misconfigured or returned something unusable."""
