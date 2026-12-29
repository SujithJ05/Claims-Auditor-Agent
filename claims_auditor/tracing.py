"""LangSmith tracing if the `langsmith` package is installed, otherwise nothing.

It only sends when LANGSMITH_TRACING=true. Every traced function names the inputs it sends
(`process_inputs`), so objects holding an API key are never serialised.
"""
try:
    from langsmith import traceable
except ImportError:
    def traceable(**_):
        return lambda function: function
