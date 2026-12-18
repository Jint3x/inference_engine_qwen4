"""Record Qwen's reference output for every case in chat_template_cases.py.

Usage:
    python3 -I tests/make_chat_template_fixtures.py /path/to/encoding_qwen4.py

``encoding_qwen4.py`` comes from the Hugging Face repo ``Qwen/Qwen4-35B-A3B``.
It only uses the standard library. The result is written to
``tests/fixtures/chat_template_reference.json``: for each case, the list of
segments as [text, allow_special], with empty segments dropped (they produce
no tokens).
"""

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chat_template_cases import CASES  # noqa: E402


def load_reference(path: str):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = module  # dataclasses look the module up here
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ref = load_reference(sys.argv[1])
    encoder = ref.Qwen4ChatEncoder(tokenizer=None)  # segments need no tokenizer
    out = {}
    for name, messages, tools, options in CASES:
        opts = dict(options)
        opts.setdefault("add_generation_prompt", True)  # our default
        segments = encoder.encode(messages, tools, **opts)
        out[name] = [[s.text, s.allow_special] for s in segments if s.text]
    target = HERE / "fixtures" / "chat_template_reference.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} cases to {target}")


if __name__ == "__main__":
    main()
