import copy
from types import SimpleNamespace


def text(value):
    return SimpleNamespace(type="text", text=value)


def thinking(value=""):
    return SimpleNamespace(type="thinking", thinking=value, signature="sig")


def tool(name, arguments, id_):
    return SimpleNamespace(type="tool_use", name=name, input=arguments, id=id_)


def fallback(from_model, to_model):
    return SimpleNamespace(type="fallback", from_={"model": from_model}, to={"model": to_model})


def response(*content, stop="tool_use", model="claude-opus-5-5", category=None):
    details = SimpleNamespace(category=category) if stop == "refusal" else None
    return SimpleNamespace(content=list(content), stop_reason=stop, model=model,
                           stop_details=details)


class _Stream:
    def __init__(self, final):
        self._final = final

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        if isinstance(self._final, Exception):
            raise self._final
        for block in self._final.content:
            yield SimpleNamespace(type="content_block_start", content_block=block)

    def get_final_message(self):
        return self._final


class FakeClient:
    """Answers each analyst turn from `turns` in order, and the reader from `reader`.
    Every request is recorded with a deep copy of what it sent."""

    def __init__(self, turns=(), reader="COMPANY: a fictional company [term-sheet.md]"):
        self.turns = list(turns)
        self.reader = reader
        self.requests = []
        self.reader_requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self.messages = SimpleNamespace(create=self._create)

    def _stream(self, **request):
        self.requests.append(copy.deepcopy(request))
        if not self.turns:
            raise AssertionError("The loop asked for more turns than the test scripted.")
        return _Stream(self.turns.pop(0))

    def _create(self, **request):
        self.reader_requests.append(copy.deepcopy(request))
        if isinstance(self.reader, Exception):
            raise self.reader
        return response(text(self.reader), stop="end_turn", model=request["model"])
