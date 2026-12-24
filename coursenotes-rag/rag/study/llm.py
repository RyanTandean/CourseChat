"""One place for the study loop's model calls: JSON in, JSON out, with a limit."""
import json
import logging
import re

from groq import BadRequestError, Groq, GroqError, RateLimitError

from rag.config import GROQ_MODEL_NAME


log = logging.getLogger("llm")
MAX_RETRIES = 5  # the free tier's limit is per minute, and the client waits as long as it is told to


class LLMError(Exception):
    """The model could not be reached or gave an unusable reply."""


class RequestLimit:
    """Counts requests, so one action can never use up the daily quota."""

    def __init__(self, maximum: int):
        self.left = maximum

    def use(self) -> None:
        if self.left <= 0:
            raise LLMError("This took too many model requests, so it was stopped.")
        self.left -= 1


def complete_json(prompt: str, limit: RequestLimit, effort: str = "low", retry: bool = True) -> dict:
    limit.use()
    options = {"reasoning_effort": effort} if GROQ_MODEL_NAME.startswith("openai/gpt-oss") else {}
    try:
        response = Groq(max_retries=MAX_RETRIES).chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
            **options,
        )
    except BadRequestError as e:
        if retry and "json_validate_failed" in str(e):  # now and then a reply is cut off
            return complete_json(prompt, limit, effort, retry=False)
        raise unavailable(e) from e
    except GroqError as e:
        raise unavailable(e) from e
    return parse_json(response.choices[0].message.content or "")


def unavailable(error: GroqError) -> LLMError:
    """A message for the student. The original can name the account, so it is only logged."""
    log.warning("Model request failed: %s", error)
    if isinstance(error, RateLimitError):
        return LLMError("The model has reached its usage limit. Try again in a few minutes.")
    return LLMError("The model could not be reached. Try again in a minute.")


def parse_json(text: str) -> dict:
    """Parse a reply, repairing LaTeX whose backslashes were not escaped.

    \\sum is invalid JSON. \\frac is worse: it parses, but as a form feed and "rac".
    """
    text = re.sub(r"\\(.)", lambda m: m[0] if m[1] in '"\\/bfnrtu' else "\\" + m[0], text)
    # \u is only valid before four hex digits, so \underline needs escaping too
    text = re.sub(r"(?<!\\)((?:\\\\)*)\\u(?![0-9a-fA-F]{4})", r"\1\\\\u", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError("The model's reply was not valid JSON.") from e
    if not isinstance(data, dict):
        raise LLMError("The model's reply was not in the expected format.")
    return _restore_latex(data)


def _restore_latex(value):
    if isinstance(value, dict):
        return {k: _restore_latex(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_latex(v) for v in value]
    if isinstance(value, str):
        for control, letter in (("\f", "f"), ("\b", "b"), ("\t", "t"), ("\r", "r")):
            value = re.sub(control + r"(?=[a-z])", lambda _: "\\" + letter, value)
        # a newline is usually real, so only undo it before known commands
        value = re.sub(r"\n(?=(?:u|eq|e|abla|otin|mid|leq|geq)\b)", lambda _: r"\n", value)
    return value
