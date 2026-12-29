"""LangSmith tracing if the `langsmith` package is installed, otherwise nothing.

It only sends when LANGSMITH_TRACING=true. Every traced function names the inputs it sends
(`process_inputs`), so objects holding an API key are never serialised.
"""
from functools import wraps

try:
    from langsmith import traceable
except ImportError:
    def traceable(**_):
        def decorate(function):
            @wraps(function)
            def untraced(*args, langsmith_extra=None, **kwargs):
                return function(*args, **kwargs)
            return untraced
        return decorate
