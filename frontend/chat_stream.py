import json
from collections.abc import Iterable, Iterator


def iter_sse_events(
    lines: Iterable[str],
) -> Iterator[tuple[str, dict[str, object]]]:
    event_name = "message"
    data_lines: list[str] = []

    for line in lines:
        if not line:
            if data_lines:
                data = json.loads("\n".join(data_lines))
                if not isinstance(data, dict):
                    raise ValueError("SSE event data must be a JSON object.")
                yield event_name, data
            event_name = "message"
            data_lines = []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event_name = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].lstrip())

    if data_lines:
        data = json.loads("\n".join(data_lines))
        if not isinstance(data, dict):
            raise ValueError("SSE event data must be a JSON object.")
        yield event_name, data
