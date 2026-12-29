"""Unit tests for InProcessLocalQwenBackend (lazy GPU stubs) and WS1/F-01/F-04 branches."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from simulafork.admin.api import _is_host_allowed, extract_host_hostname
from simulafork.config import GatewayConfig
from simulafork.proxy.correlation import (
    CorrelationContext,
    GatewayHandleStrategy,
    sign_gateway_handle,
    verify_gateway_handle,
)
from simulafork.proxy.pipeline import GatewayPipeline
from simulafork.shadow.local_decoy import (
    InProcessLocalQwenBackend,
    LocalDecoyError,
    LocalQwenDecoy,
    _build_json_logits_and_stopping,
    extract_and_repair_decoy_json,
)


class _FakeTensor:
    def __init__(self, data: list[list[float]]) -> None:
        self._data = [list(row) for row in data]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._data), len(self._data[0]) if self._data else 0)

    def to(self, device: Any) -> _FakeTensor:
        del device
        return self

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple):
            rows, cols = key
            selected_rows = self._data[rows] if isinstance(rows, slice) else [self._data[rows]]
            if isinstance(cols, slice):
                out = [r[cols] for r in selected_rows]
                if isinstance(rows, slice):
                    return _FakeTensor(out)
                vec = types.SimpleNamespace(shape=(len(out[0]),), data=out[0])
                return vec
            if isinstance(cols, list):
                out = [[r[c] for c in cols] for r in selected_rows]
                return _FakeTensor(out)
            return [r[cols] for r in selected_rows]
        return self._data[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        rows, cols = key
        row_indices = range(len(self._data))[rows] if isinstance(rows, slice) else [rows]
        for r_i, val_row in zip(row_indices, value._data, strict=False):
            for c_i, v in zip(cols, val_row, strict=False):
                self._data[r_i][c_i] = v


class _FakeEncoded(dict[str, Any]):
    def __init__(self, ids: _FakeTensor, mask: _FakeTensor) -> None:
        super().__init__(input_ids=ids, attention_mask=mask)
        self.input_ids = ids
        self.attention_mask = mask


class _FakeInferenceCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> bool:
        del args
        return False


def _install_fake_hf_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = True,
    bf16: bool = True,
    decoded_output: str = '{"output":"ok","facts":[]}',
    with_outlines: bool = False,
    with_lmfe: bool = False,
    fail_guided: bool = False,
    typeerror_chat_template: bool = False,
) -> dict[str, Any]:
    calls: dict[str, Any] = {"bnb": None, "peft": False, "generate_kwargs": None}

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_bf16_supported=lambda: bf16,
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.inference_mode = _FakeInferenceCtx  # type: ignore[attr-defined]
    fake_torch.full_like = lambda t, fill: _FakeTensor(  # type: ignore[attr-defined]
        [[float(fill)] * t.shape[1] for _ in range(t.shape[0])]
    )

    class _FakeBaseModel:
        device = "cpu"

        def eval(self) -> _FakeBaseModel:
            return self

        def generate(self, **kwargs: Any) -> _FakeTensor:
            calls["generate_kwargs"] = dict(kwargs)
            return _FakeTensor([[1.0, 2.0, 3.0, 4.0]])

    class _FakeTokenizer:
        pad_token: str | None = None
        eos_token = "</s>"  # noqa: S105
        pad_token_id = 0

        def get_vocab(self) -> dict[str, int]:
            return {"{": 10, "a": 11, "}": 12}

        def decode(self, tokens: Any, skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            if isinstance(tokens, list) and len(tokens) == 1:
                return "{" if tokens[0] == 10 else "a"
            return decoded_output

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            del tokenize, add_generation_prompt
            if typeerror_chat_template and "enable_thinking" in kwargs:
                raise TypeError("enable_thinking unsupported")
            return json.dumps(messages)

        def __call__(self, text: str, return_tensors: str = "pt") -> _FakeEncoded:
            del text, return_tensors
            return _FakeEncoded(_FakeTensor([[1.0, 2.0]]), _FakeTensor([[1.0, 1.0]]))

    fake_tf = types.ModuleType("transformers")

    class _FakeBnB:
        def __init__(self, **kwargs: Any) -> None:
            calls["bnb"] = kwargs

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: Any) -> _FakeBaseModel:
            calls["model_id"] = model_id
            calls["model_kwargs"] = kwargs
            return _FakeBaseModel()

    class _FakeAutoTok:
        @staticmethod
        def from_pretrained(tok_id: str) -> _FakeTokenizer:
            calls["tok_id"] = tok_id
            return _FakeTokenizer()

    fake_tf.BitsAndBytesConfig = _FakeBnB  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
    fake_tf.AutoTokenizer = _FakeAutoTok  # type: ignore[attr-defined]
    fake_tf.LogitsProcessor = object  # type: ignore[attr-defined]
    fake_tf.StoppingCriteria = object  # type: ignore[attr-defined]
    fake_tf.LogitsProcessorList = list  # type: ignore[attr-defined]
    fake_tf.StoppingCriteriaList = list  # type: ignore[attr-defined]

    fake_peft = types.ModuleType("peft")

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: _FakeBaseModel, adapter_path: str) -> _FakeBaseModel:
            calls["peft"] = True
            calls["adapter_path"] = adapter_path
            return base

    fake_peft.PeftModel = _FakePeftModel  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    if with_outlines:
        fake_outlines = types.ModuleType("outlines")

        def _gen_json(wrapped: Any, schema: str) -> Any:
            del wrapped, schema
            if fail_guided:
                raise RuntimeError("outlines fail")
            return lambda prompt: {"output": "outlines-ok", "facts": []}

        fake_outlines.models = types.SimpleNamespace(Transformers=lambda m, t: (m, t))  # type: ignore[attr-defined]
        fake_outlines.generate = types.SimpleNamespace(json=_gen_json)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "outlines", fake_outlines)
    else:
        monkeypatch.setitem(sys.modules, "outlines", None)  # type: ignore[arg-type]

    if with_lmfe:
        fake_lmfe = types.ModuleType("lmformatenforcer")
        fake_lmfe_int = types.ModuleType("lmformatenforcer.integrations")
        fake_lmfe_tf = types.ModuleType("lmformatenforcer.integrations.transformers")

        def _parser(schema: Any) -> Any:
            if fail_guided:
                raise RuntimeError("lmfe fail")
            return schema

        fake_lmfe.JsonSchemaParser = _parser  # type: ignore[attr-defined]
        fake_lmfe_tf.build_transformers_prefix_allowed_tokens_fn = (  # type: ignore[attr-defined]
            lambda tok, parser: lambda bid, sent: [10, 11, 12]
        )
        monkeypatch.setitem(sys.modules, "lmformatenforcer", fake_lmfe)
        monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations", fake_lmfe_int)
        monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations.transformers", fake_lmfe_tf)
    else:
        monkeypatch.setitem(sys.modules, "lmformatenforcer", None)  # type: ignore[arg-type]
        monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations.transformers", None)  # type: ignore[arg-type]

    return calls


def test_inprocess_backend_4bit_peft_and_logits_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_hf_modules(
        monkeypatch,
        cuda_available=True,
        bf16=True,
        with_outlines=False,
        with_lmfe=False,
        typeerror_chat_template=True,
    )
    backend = InProcessLocalQwenBackend(
        base_model="Qwen/Qwen3-4B",
        adapter_path="/tmp/fake-adapter",  # noqa: S108
        quantize_4bit=True,
        enforce_json_schema=True,
        temperature=0.2,
    )
    resp = backend(
        "local://inprocess",
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
        5.0,
    )
    assert json.loads(resp["choices"][0]["message"]["content"])["output"] == "ok"
    assert calls["peft"] is True
    assert calls["bnb"]["load_in_4bit"] is True
    assert backend.guided_mode == "logits_brace_constrained"
    assert backend.base_model == "Qwen/Qwen3-4B"
    assert backend.adapter_path == "/tmp/fake-adapter"  # noqa: S108
    assert backend.quantize_4bit is True
    assert backend.enforce_json_schema is True
    assert calls["generate_kwargs"]["temperature"] == 0.2

    # Exercise LogitsProcessor & StoppingCriteria directly.
    lp, sc = _build_json_logits_and_stopping(backend._tokenizer, prompt_len=2)
    scores = _FakeTensor([[1.0, 2.0, 3.0] + [0.0] * 10])
    masked = lp[0](_FakeTensor([[1.0, 2.0]]), scores)
    assert masked._data[0][0] == float("-inf")
    assert masked._data[0][10] == 0.0
    assert lp[0](_FakeTensor([[1.0, 2.0, 3.0]]), scores) is scores
    assert sc[0](_FakeTensor([[1.0, 2.0, 3.0]]), scores) is False
    assert sc[0](_FakeTensor([[1.0, 2.0, 3.0, 4.0]]), scores) is True


def test_inprocess_backend_fp16_outlines_lmfe_and_unconstrained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_hf_modules(monkeypatch, cuda_available=False, with_outlines=True)
    b_out = InProcessLocalQwenBackend(quantize_4bit=False, enforce_json_schema=True)
    r_out = b_out("local://inprocess", {"messages": [{"role": "user", "content": "hi"}]}, 5.0)
    assert "outlines-ok" in r_out["choices"][0]["message"]["content"]
    assert b_out.guided_mode == "outlines"

    _install_fake_hf_modules(monkeypatch, cuda_available=False, with_lmfe=True)
    b_lmfe = InProcessLocalQwenBackend(quantize_4bit=False, enforce_json_schema=True)
    b_lmfe("local://inprocess", {"messages": [{"role": "user", "content": "hi"}]}, 5.0)
    assert b_lmfe.guided_mode == "lmformatenforcer"

    _install_fake_hf_modules(
        monkeypatch, cuda_available=False, with_outlines=True, with_lmfe=True, fail_guided=True
    )
    b_fail = InProcessLocalQwenBackend(quantize_4bit=False, enforce_json_schema=True)
    b_fail("local://inprocess", {"messages": [{"role": "user", "content": "hi"}]}, 5.0)
    assert b_fail.guided_mode == "logits_brace_constrained"

    b_unc = InProcessLocalQwenBackend(quantize_4bit=False, enforce_json_schema=False)
    r_unc = b_unc("local://inprocess", {"messages": [{"role": "user", "content": "hi"}]}, 5.0)
    assert b_unc.guided_mode == "unconstrained"
    assert "output" in r_unc["choices"][0]["message"]["content"]


def test_extract_and_repair_decoy_json_edge_cases() -> None:
    # `<think>` wrapper, markdown fence, trailing comma, and RLVR text/artifacts schema.
    raw = (
        "<think>reasoning</think>\n```json\n"
        '{"text": "done", "artifacts": [{"kind":"file","key":"a","value":"b",},],}\n```'
    )
    norm = extract_and_repair_decoy_json(raw)
    assert norm["output"] == "done"
    assert norm["facts"] == [{"kind": "file", "key": "a", "value": "b", "mutable": False}]

    for bad in (
        "   ",
        "no braces here",
        "{broken json",
        "[1, 2, 3]",
        '{"foo": "bar"}',
        '{"output": 123, "facts": []}',
        '{"output": "x", "facts": "nope"}',
        '{"output": "x", "facts": ["not-obj"]}',
        '{"output": "x", "facts": [{"kind": 1, "key": "k", "value": "v"}]}',
        '{"output": "x", "facts": [{"kind":"f","key":"k","value":"v","mutable":"no"}]}',
        '{"output": "x", "facts": [], "referenced_entities": [1]}',
        '{"output": "x", "facts": [], "is_error": "yes"}',
    ):
        with pytest.raises(LocalDecoyError):
            extract_and_repair_decoy_json(bad)


def test_local_decoy_from_hf_adapter_stats_and_reset(tmp_path: Path) -> None:
    del tmp_path
    decoy = LocalQwenDecoy.from_hf_adapter(
        "Qwen/Qwen3-4B",
        generate_fn=lambda msgs, payload: '{"output":"hello","facts":[]}',
    )
    assert decoy.stats()["calls"] == 0
    decoy.reset_stats()
    assert decoy.last_fallback_used is False
    assert decoy.last_error is None


def test_gateway_handle_and_host_parsing_edge_cases() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        sign_gateway_handle(b"", "t1")
    with pytest.raises(ValueError, match="non-empty"):
        sign_gateway_handle(b"sec", "   ")
    assert verify_gateway_handle(b"sec", "unsigned") is None
    assert verify_gateway_handle(b"sec", "sfkh1.noperiod") is None
    assert verify_gateway_handle(b"sec", "sfkh1.task.short") is None

    s_nosec = GatewayHandleStrategy(secret=None, require_signature=False)
    ctx_signed = CorrelationContext(
        principal="u",
        audience="a",
        meta={"simulafork_handle": "sfkh1.t1.0123456789abcdef01234567"},
        headers={},
        connection_id="c",
    )
    assert s_nosec.extract_task_id(ctx_signed) is None
    ctx_empty = CorrelationContext(
        principal="u",
        audience="a",
        meta={"simulafork_handle": "   "},
        headers={},
        connection_id="c",
    )
    assert s_nosec.extract_task_id(ctx_empty) is None
    ctx_non_str = CorrelationContext(
        principal="u",
        audience="a",
        meta={"simulafork_handle": 123},
        headers={},
        connection_id="c",
    )
    assert s_nosec.extract_task_id(ctx_non_str) is None

    assert extract_host_hostname("   ") == ""
    assert extract_host_hostname("[invalid") == ""
    assert _is_host_allowed("", frozenset()) is True
    assert _is_host_allowed("", frozenset({"*"})) is True
    assert _is_host_allowed("sub.onrender.com", frozenset({"*.onrender.com"})) is True
    assert _is_host_allowed("other.example", frozenset({"*.onrender.com"})) is False

    # Cover GatewayConfig.effective_honeytool_disclosure_mode & _resolve_honeytools across modes.
    assert GatewayConfig(enable_honeytools=False).effective_honeytool_disclosure_mode == "off"
    assert (
        GatewayConfig(
            enable_honeytools=True, compact_honeytools=True
        ).effective_honeytool_disclosure_mode
        == "compact"
    )
    assert (
        GatewayConfig(
            enable_honeytools=True, compact_honeytools=False
        ).effective_honeytool_disclosure_mode
        == "always"
    )
    assert len(GatewayPipeline._resolve_honeytools(GatewayConfig(enable_honeytools=False))) == 0
    assert (
        len(
            GatewayPipeline._resolve_honeytools(
                GatewayConfig(enable_honeytools=True, honeytool_disclosure_mode="always")
            )
        )
        == 4
    )
