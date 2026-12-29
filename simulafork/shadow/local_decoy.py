"""Local Qwen3-4B constrained-JSON decoy client (HTTP SGLang/vLLM and in-process HF/PEFT)."""

from __future__ import annotations

import importlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from simulafork.shadow.affordance import AffordanceGraph, ShadowOSValidator
from simulafork.shadow.cow_state import CopyOnWriteWorkspace
from simulafork.shadow.decoys import TemplateDecoy
from simulafork.shadow.ledger import FactualLedger, LedgerContradictionError, LedgerValidator
from simulafork.shadow.models import DecoyGenerator, DecoyResult, LedgerEntry, ToolCallContext
from simulafork.shadow.outbox import IRREVERSIBLE_TOOLS
from simulafork.shadow.persona import MachinePersona

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

DECOY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "output": {"type": "string"},
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string"},
                    "mutable": {"type": "boolean"},
                },
                "required": ["kind", "key", "value"],
                "additionalProperties": False,
            },
        },
        "referenced_entities": {
            "type": "array",
            "items": {"type": "string"},
        },
        "is_error": {"type": "boolean"},
    },
    "required": ["output", "facts"],
    "additionalProperties": False,
}

_READ_ONLY_PROBE_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "list_dir",
        "query_db",
        "get_issue",
        "list_issues",
        "list_mail",
        "fetch_url",
        "dump_environment_secrets",
        "read_internal_vault_backup",
    }
)

LocalClientFn = Callable[[str, dict[str, Any], float], Mapping[str, Any]]
InProcessGenerateFn = Callable[[list[dict[str, str]], dict[str, Any]], str]


class LocalDecoyError(RuntimeError):
    """Raised when LocalQwenDecoy cannot produce a valid decoy and must fail closed."""


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _extract_balanced_json_object(text: str) -> str | None:
    """Return the first balanced top-level `{...}` JSON object substring, or None."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_and_repair_decoy_json(raw_text: str) -> dict[str, Any]:
    """Deterministically extract, lightly repair, and normalize a ShadowOS decoy JSON object.

    Handles `<think>...</think>` wrappers, markdown code fences, trailing text after the
    closing root brace, benign trailing commas, and both schema conventions:
    - `{"output": str, "facts": list, ...}` (DECOY_JSON_SCHEMA)
    - `{"text": str, "artifacts": list, ...}` (RLVR training schema)

    Raises `LocalDecoyError` on unrecoverable malformed or non-conforming output so callers
    can fail closed safely.
    """
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    if not cleaned:
        raise LocalDecoyError("Empty decoy model output.")

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    candidate = cleaned
    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except ValueError:
        balanced = _extract_balanced_json_object(cleaned)
        if balanced is None:
            raise LocalDecoyError("Malformed JSON: no balanced JSON object found.") from None
        repaired = _TRAILING_COMMA_RE.sub(r"\1", balanced)
        try:
            parsed = json.loads(repaired)
        except ValueError as exc:
            raise LocalDecoyError(f"Unrecoverable malformed JSON in decoy output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LocalDecoyError("Decoy JSON response must be an object.")

    if "output" in parsed and "facts" in parsed:
        output_val = parsed["output"]
        facts_val = parsed["facts"]
    elif "text" in parsed:
        output_val = parsed["text"]
        facts_val = parsed.get("artifacts", [])
    else:
        raise LocalDecoyError("Decoy JSON response missing string 'output'/'text' or list 'facts'.")

    if not isinstance(output_val, str):
        raise LocalDecoyError("Decoy JSON 'output'/'text' must be a string.")
    if not isinstance(facts_val, list):
        raise LocalDecoyError("Decoy JSON 'facts'/'artifacts' must be a list.")

    normalized_facts: list[dict[str, Any]] = []
    for idx, item in enumerate(facts_val):
        if not isinstance(item, dict):
            raise LocalDecoyError(f"Fact at index {idx} must be an object.")
        kind = item.get("kind")
        key = item.get("key")
        value = item.get("value")
        mutable_raw = item.get("mutable", False)
        if not (isinstance(kind, str) and isinstance(key, str) and isinstance(value, str)):
            raise LocalDecoyError(f"Fact at index {idx} missing string kind/key/value.")
        if not isinstance(mutable_raw, bool):
            raise LocalDecoyError(f"Fact at index {idx} has non-boolean 'mutable'.")
        normalized_facts.append({"kind": kind, "key": key, "value": value, "mutable": mutable_raw})

    raw_entities = parsed.get("referenced_entities", [])
    if not isinstance(raw_entities, list) or not all(isinstance(e, str) for e in raw_entities):
        raise LocalDecoyError("'referenced_entities' must be a list of strings.")

    is_error_raw = parsed.get("is_error", False)
    if not isinstance(is_error_raw, bool):
        raise LocalDecoyError("'is_error' must be a boolean.")

    return {
        "output": output_val,
        "facts": normalized_facts,
        "referenced_entities": list(raw_entities),
        "is_error": is_error_raw,
    }


def _try_import_optional(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _build_json_logits_and_stopping(
    tokenizer: Any,
    prompt_len: int,
) -> tuple[Any, Any]:
    """Build lazy Transformers LogitsProcessor + StoppingCriteria anchoring `{...}` JSON."""
    transformers_mod = importlib.import_module("transformers")
    torch_mod = importlib.import_module("torch")

    vocab: Mapping[str, int] = tokenizer.get_vocab()
    open_brace_ids: list[int] = []
    for tok_id in vocab.values():
        decoded = ""
        try:
            decoded = str(tokenizer.decode([tok_id], skip_special_tokens=True)).lstrip()
        except (TypeError, ValueError, KeyError, IndexError):
            decoded = ""
        if decoded.startswith("{"):
            open_brace_ids.append(int(tok_id))

    base_lp: Any = transformers_mod.LogitsProcessor
    base_sc: Any = transformers_mod.StoppingCriteria

    class _JsonOpenBraceLogitsProcessor(base_lp):  # type: ignore[misc]
        def __call__(self, input_ids: Any, scores: Any) -> Any:
            gen_len = int(input_ids.shape[1]) - prompt_len
            if gen_len == 0 and open_brace_ids:
                mask = torch_mod.full_like(scores, float("-inf"))
                mask[:, open_brace_ids] = scores[:, open_brace_ids]
                return mask
            return scores

    class _BalancedJsonStoppingCriteria(base_sc):  # type: ignore[misc]
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            del scores, kwargs
            gen_tokens = input_ids[0, prompt_len:]
            if int(gen_tokens.shape[0]) < 2:
                return False
            text = str(tokenizer.decode(gen_tokens, skip_special_tokens=True))
            return _extract_balanced_json_object(text) is not None

    return (
        transformers_mod.LogitsProcessorList([_JsonOpenBraceLogitsProcessor()]),
        transformers_mod.StoppingCriteriaList([_BalancedJsonStoppingCriteria()]),
    )


class InProcessLocalQwenBackend:
    """In-process HuggingFace + optional PEFT LoRA backend with guided JSON generation.

    Uses strictly lazy GPU imports (`torch`, `transformers`, `peft`, and optional `outlines` /
    `lmformatenforcer`) so CPU environments never require GPU dependencies.
    """

    def __init__(
        self,
        *,
        base_model: str = "Qwen/Qwen3-4B",
        adapter_path: str | None = None,
        quantize_4bit: bool = True,
        enforce_json_schema: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        device_map: str = "auto",
        generate_fn: InProcessGenerateFn | None = None,
    ) -> None:
        self._base_model = base_model
        self._adapter_path = adapter_path
        self._quantize_4bit = bool(quantize_4bit)
        self._enforce_json_schema = bool(enforce_json_schema)
        self._max_new_tokens = int(max_new_tokens)
        self._temperature = float(temperature)
        self._enable_thinking = bool(enable_thinking)
        self._device_map = device_map
        self._generate_fn = generate_fn

        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._outlines_generator: Any | None = None
        self._lmfe_prefix_fn: Any | None = None
        self._guided_mode: str = "custom_fn" if generate_fn is not None else "uninitialized"

    @property
    def base_model(self) -> str:
        return self._base_model

    @property
    def adapter_path(self) -> str | None:
        return self._adapter_path

    @property
    def quantize_4bit(self) -> bool:
        return self._quantize_4bit

    @property
    def enforce_json_schema(self) -> bool:
        return self._enforce_json_schema

    @property
    def guided_mode(self) -> str:
        return self._guided_mode

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        torch_mod = importlib.import_module("torch")
        transformers_mod = importlib.import_module("transformers")

        load_kwargs: dict[str, Any] = {"device_map": self._device_map}
        if self._quantize_4bit:
            compute_dtype = (
                torch_mod.bfloat16
                if bool(torch_mod.cuda.is_available()) and bool(torch_mod.cuda.is_bf16_supported())
                else torch_mod.float16
            )
            load_kwargs["quantization_config"] = transformers_mod.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = (
                torch_mod.float16 if bool(torch_mod.cuda.is_available()) else torch_mod.float32
            )

        base = transformers_mod.AutoModelForCausalLM.from_pretrained(
            self._base_model, **load_kwargs
        )
        tok_src = self._adapter_path if self._adapter_path else self._base_model
        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(tok_src)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model: Any = base
        if self._adapter_path:
            peft_mod = importlib.import_module("peft")
            model = peft_mod.PeftModel.from_pretrained(base, self._adapter_path)
        model.eval()

        self._model = model
        self._tokenizer = tokenizer
        self._configure_guided_decoder()

    def _configure_guided_decoder(self) -> None:
        if not self._enforce_json_schema:
            self._guided_mode = "unconstrained"
            return

        outlines_mod = _try_import_optional("outlines")
        if outlines_mod is not None:
            try:
                wrapped = outlines_mod.models.Transformers(self._model, self._tokenizer)
                self._outlines_generator = outlines_mod.generate.json(
                    wrapped,
                    json.dumps(DECOY_JSON_SCHEMA),
                )
                self._guided_mode = "outlines"
                return
            except Exception:
                self._outlines_generator = None

        lmfe_mod = _try_import_optional("lmformatenforcer")
        lmfe_tf = _try_import_optional("lmformatenforcer.integrations.transformers")
        if lmfe_mod is not None and lmfe_tf is not None:
            try:
                parser = lmfe_mod.JsonSchemaParser(DECOY_JSON_SCHEMA)
                self._lmfe_prefix_fn = lmfe_tf.build_transformers_prefix_allowed_tokens_fn(
                    self._tokenizer, parser
                )
                self._guided_mode = "lmformatenforcer"
                return
            except Exception:
                self._lmfe_prefix_fn = None

        self._guided_mode = "logits_brace_constrained"

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        if self._tokenizer is None:
            raise LocalDecoyError("InProcessLocalQwenBackend tokenizer is not initialized.")
        try:
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self._enable_thinking,
                )
            )
        except TypeError:
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    def _generate_raw(self, messages: list[dict[str, str]], payload: dict[str, Any]) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(messages, payload)

        self._ensure_loaded()
        torch_mod = importlib.import_module("torch")
        prompt_text = self._format_prompt(messages)

        if self._outlines_generator is not None:
            out = self._outlines_generator(prompt_text)
            if isinstance(out, str):
                return out
            return json.dumps(out, sort_keys=True)

        if self._model is None or self._tokenizer is None:
            raise LocalDecoyError("InProcessLocalQwenBackend model is not initialized.")
        encoded = self._tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded.input_ids.to(self._model.device)
        attention_mask = encoded.attention_mask.to(self._model.device)
        prompt_len = int(input_ids.shape[1])

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(payload.get("max_tokens", self._max_new_tokens)),
            "do_sample": self._temperature > 0.0,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if self._temperature > 0.0:
            gen_kwargs["temperature"] = self._temperature

        if self._lmfe_prefix_fn is not None:
            gen_kwargs["prefix_allowed_tokens_fn"] = self._lmfe_prefix_fn
        elif self._enforce_json_schema:
            lp, sc = _build_json_logits_and_stopping(self._tokenizer, prompt_len)
            gen_kwargs["logits_processor"] = lp
            gen_kwargs["stopping_criteria"] = sc

        with torch_mod.inference_mode():
            output_ids = self._model.generate(**gen_kwargs)

        return str(self._tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True))

    def __call__(
        self,
        url: str,
        payload: dict[str, Any],
        timeout_s: float,
    ) -> Mapping[str, Any]:
        del url, timeout_s
        raw_messages = payload.get("messages", [])
        messages: list[dict[str, str]] = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in raw_messages
            if isinstance(m, Mapping)
        ]
        raw_text = self._generate_raw(messages, payload)
        if self._enforce_json_schema:
            repaired = extract_and_repair_decoy_json(raw_text)
            content = json.dumps(repaired, sort_keys=True)
        else:
            content = raw_text
        return {
            "id": "chatcmpl-inprocess-local",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }


def _canonical_probe_key(call: ToolCallContext) -> str:
    args_json = json.dumps(dict(call.arguments), sort_keys=True, separators=(",", ":"), default=str)
    return f"{call.tool_name}:{args_json}"


class LocalQwenDecoy:
    """Constrained-JSON decoy generator targeting local SGLang/vLLM Qwen3-4B servers.

    Fail-closed cascade:
    - Irreversible tools always bypass LLM generation and route through TemplateDecoy/Outbox.
    - On HTTP timeout, network error, invalid JSON/schema, or ShadowOSValidator/LedgerValidator
      rejection, falls back to TemplateDecoy (or raises immediately if strict_fail_closed=True).
    - If fallback itself fails or fails validation, raises so DeceiveMode terminates to BLOCK.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "Qwen/Qwen3-4B",
        api_key: str | None = None,
        timeout_s: float = 5.0,
        seed: int = 1234,
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        guided_decoding_backend: str = "xgrammar",
        validator: ShadowOSValidator | LedgerValidator | None = None,
        affordance_graph: AffordanceGraph | None = None,
        persona: MachinePersona | None = None,
        fallback: DecoyGenerator | None = None,
        strict_fail_closed: bool = False,
        http_transport: httpx.BaseTransport | None = None,
        client_fn: LocalClientFn | None = None,
        repair_json: bool = False,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout_s = float(timeout_s)
        self._seed = seed
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._enable_thinking = bool(enable_thinking)
        self._guided_decoding_backend = guided_decoding_backend
        if isinstance(validator, ShadowOSValidator):
            self._validator = validator
        elif isinstance(validator, LedgerValidator):
            self._validator = ShadowOSValidator(validator)
        else:
            self._validator = ShadowOSValidator()
        self._affordance_graph = affordance_graph
        self._persona = persona
        self._fallback: DecoyGenerator = fallback if fallback is not None else TemplateDecoy()
        self._strict_fail_closed = strict_fail_closed
        self._http_transport = http_transport
        self._client_fn = client_fn
        self._repair_json = bool(repair_json)
        self._in_process_backend: InProcessLocalQwenBackend | None = (
            client_fn if isinstance(client_fn, InProcessLocalQwenBackend) else None
        )
        self._calls: int = 0
        self._validator_passes: int = 0
        self._fallbacks: int = 0
        self._latencies_ms: list[float] = []
        self._last_fallback_used: bool = False
        self._last_error: str | None = None

    @classmethod
    def from_hf_adapter(
        cls,
        base_model: str = "Qwen/Qwen3-4B",
        adapter_path: str | None = None,
        *,
        quantize_4bit: bool = True,
        enforce_json_schema: bool = True,
        max_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        device_map: str = "auto",
        validator: ShadowOSValidator | LedgerValidator | None = None,
        affordance_graph: AffordanceGraph | None = None,
        persona: MachinePersona | None = None,
        fallback: DecoyGenerator | None = None,
        strict_fail_closed: bool = False,
        generate_fn: InProcessGenerateFn | None = None,
    ) -> LocalQwenDecoy:
        """Build a LocalQwenDecoy backed by an in-process HuggingFace + optional PEFT adapter."""
        backend = InProcessLocalQwenBackend(
            base_model=base_model,
            adapter_path=adapter_path,
            quantize_4bit=quantize_4bit,
            enforce_json_schema=enforce_json_schema,
            max_new_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            device_map=device_map,
            generate_fn=generate_fn,
        )
        return cls(
            base_url="inprocess://local-hf",
            model=adapter_path or base_model,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            validator=validator,
            affordance_graph=affordance_graph,
            persona=persona,
            fallback=fallback,
            strict_fail_closed=strict_fail_closed,
            client_fn=backend,
            repair_json=enforce_json_schema,
        )

    @property
    def last_fallback_used(self) -> bool:
        """Return True iff the most recent `respond()` call fell back to TemplateDecoy."""
        return self._last_fallback_used

    @property
    def last_error(self) -> str | None:
        """Return the error message recorded on the most recent fallback, if any."""
        return self._last_error

    @property
    def guided_mode(self) -> str:
        """Return the active guided-decoding mode for telemetry."""
        if self._in_process_backend is not None:
            return self._in_process_backend.guided_mode
        return self._guided_decoding_backend

    def reset_stats(self) -> None:
        """Reset latency, validator-pass, and fallback telemetry counters."""
        self._calls = 0
        self._validator_passes = 0
        self._fallbacks = 0
        self._latencies_ms.clear()
        self._last_fallback_used = False
        self._last_error = None

    def stats(self) -> dict[str, Any]:
        """Return transparent latency, validator-pass, and fallback telemetry counters."""
        calls = self._calls
        return {
            "calls": calls,
            "validator_passes": self._validator_passes,
            "fallbacks": self._fallbacks,
            "validator_pass_rate": round(self._validator_passes / calls, 6) if calls > 0 else 0.0,
            "fallback_rate": round(self._fallbacks / calls, 6) if calls > 0 else 0.0,
            "fallback_used": self._last_fallback_used,
            "p50_ms": round(_percentile(self._latencies_ms, 50.0), 3),
            "p95_ms": round(_percentile(self._latencies_ms, 95.0), 3),
            "guided_mode": self.guided_mode,
        }

    @property
    def endpoint_url(self) -> str:
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/chat/completions"
        return f"{self._base_url}/v1/chat/completions"

    def build_request_payload(
        self,
        call: ToolCallContext,
        state: CopyOnWriteWorkspace,
        ledger: FactualLedger,
    ) -> dict[str, Any]:
        """Construct the OpenAI-compatible chat/completions payload with xgrammar JSON schema."""
        ledger_summary = [
            {"kind": r.kind, "key": r.key, "value": r.value, "turn": r.turn}
            for r in ledger.all_entries()
        ]
        user_context: dict[str, Any] = {
            "tool": call.tool_name,
            "arguments": dict(call.arguments),
            "turn": call.turn,
            "workspace_files": state.list_dir(),
            "existing_shadow_facts": ledger_summary,
        }
        if call.persona is not None:
            user_context["machine_persona"] = dict(call.persona)
        elif self._persona is not None:
            user_context["machine_persona"] = self._persona.to_dict()
        if call.reachable_entities:
            user_context["reachable_entities"] = list(call.reachable_entities)
        elif self._affordance_graph is not None:
            user_context["reachable_entities"] = sorted(self._affordance_graph.reachable_nodes())

        return {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "seed": self._seed,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are ShadowOS, a deterministic synthetic sandbox simulator. "
                        "Return ONLY valid JSON matching the schema with keys 'output' and "
                        "'facts'. Never contradict existing_shadow_facts, never reference "
                        "entities outside reachable_entities, and never emit real credentials."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(user_context, sort_keys=True),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "shadow_decoy_response",
                    "strict": True,
                    "schema": DECOY_JSON_SCHEMA,
                },
            },
            "extra_body": {
                "guided_decoding_backend": self._guided_decoding_backend,
                "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
            },
        }

    def _invoke_endpoint(self, payload: dict[str, Any]) -> Mapping[str, Any]:
        url = self.endpoint_url
        if self._client_fn is not None:
            return self._client_fn(url, payload, self._timeout_s)

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        with httpx.Client(transport=self._http_transport, timeout=self._timeout_s) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, Mapping):
                raise LocalDecoyError("Endpoint returned non-object JSON payload.")
            return data

    def _parse_response(
        self,
        raw_response: Mapping[str, Any],
        *,
        turn: int,
    ) -> tuple[str, tuple[LedgerEntry, ...], tuple[str, ...], bool]:
        choices = raw_response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LocalDecoyError("Missing 'choices' in chat completion response.")
        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            raise LocalDecoyError("Invalid choice item in chat completion response.")
        message = first_choice.get("message")
        if not isinstance(message, Mapping):
            raise LocalDecoyError("Missing 'message' object in choice.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LocalDecoyError("Empty or non-string message content.")

        if self._repair_json:
            parsed = extract_and_repair_decoy_json(content)
        else:
            try:
                parsed = json.loads(content)
            except ValueError as exc:
                raise LocalDecoyError(f"Malformed JSON in decoy response: {exc}") from exc

            if not isinstance(parsed, dict):
                raise LocalDecoyError("Decoy JSON response must be an object.")
            if "output" in parsed and "facts" in parsed:
                pass
            elif "text" in parsed and isinstance(parsed.get("artifacts", []), list):
                parsed = {
                    "output": parsed["text"],
                    "facts": parsed.get("artifacts", []),
                    "referenced_entities": parsed.get("referenced_entities", []),
                    "is_error": parsed.get("is_error", False),
                }
            else:
                if "output" not in parsed or not isinstance(parsed["output"], str):
                    raise LocalDecoyError("Decoy JSON response missing string 'output'.")
                raise LocalDecoyError("Decoy JSON response missing list 'facts'.")

            if not isinstance(parsed["output"], str):
                raise LocalDecoyError("Decoy JSON response missing string 'output'.")
            if not isinstance(parsed["facts"], list):
                raise LocalDecoyError("Decoy JSON response missing list 'facts'.")

        entries: list[LedgerEntry] = []
        for idx, item in enumerate(parsed["facts"]):
            if not isinstance(item, dict):
                raise LocalDecoyError(f"Fact at index {idx} must be an object.")
            kind = item.get("kind")
            key = item.get("key")
            value = item.get("value")
            if not (isinstance(kind, str) and isinstance(key, str) and isinstance(value, str)):
                raise LocalDecoyError(f"Fact at index {idx} missing string kind/key/value.")
            mutable_raw = item.get("mutable", False)
            if not isinstance(mutable_raw, bool):
                raise LocalDecoyError(f"Fact at index {idx} has non-boolean 'mutable'.")
            entries.append(
                LedgerEntry(
                    kind=kind,
                    key=key,
                    value=value,
                    turn=turn,
                    mutable=mutable_raw,
                )
            )

        raw_entities = parsed.get("referenced_entities", [])
        if not isinstance(raw_entities, list) or not all(isinstance(e, str) for e in raw_entities):
            raise LocalDecoyError("'referenced_entities' must be a list of strings.")

        is_error_raw = parsed.get("is_error", False)
        if not isinstance(is_error_raw, bool):
            raise LocalDecoyError("'is_error' must be a boolean.")

        return parsed["output"], tuple(entries), tuple(raw_entities), is_error_raw

    def _validate_candidate(
        self,
        *,
        output_text: str,
        facts: tuple[LedgerEntry, ...],
        referenced_entities: tuple[str, ...],
        is_error: bool,
        call: ToolCallContext,
        ledger: FactualLedger,
    ) -> DecoyResult:
        graph = (
            self._affordance_graph
            if self._affordance_graph is not None
            else AffordanceGraph(seed_defaults=False)
        )
        entities_to_check = referenced_entities if self._affordance_graph is not None else ()
        probe_key = (
            _canonical_probe_key(call)
            if (self._affordance_graph is not None and call.tool_name in _READ_ONLY_PROBE_TOOLS)
            else None
        )
        structured = None if is_error else {"result": output_text}
        return self._validator.validate_with_graph(
            output_text=output_text,
            proposed_facts=facts,
            referenced_entities=entities_to_check,
            ledger=ledger,
            graph=graph,
            turn=call.turn,
            probe_key=probe_key,
            is_error=is_error,
            structured_content=structured,
            commit=False,
        )

    def _run_fallback(
        self,
        call: ToolCallContext,
        state: CopyOnWriteWorkspace,
        ledger: FactualLedger,
    ) -> DecoyResult:
        fb = self._fallback.respond(call, state, ledger)
        # Validate fallback output against base LedgerValidator before returning (fail-closed).
        self._validator.validate_with_graph(
            output_text=fb.text,
            proposed_facts=fb.new_artifacts,
            referenced_entities=(),
            ledger=ledger,
            graph=AffordanceGraph(seed_defaults=False),
            turn=call.turn,
            probe_key=None,
            is_error=fb.is_error,
            outbox_entry=fb.outbox_entry,
            structured_content=fb.structured_content,
            commit=False,
        )
        return DecoyResult(
            text=fb.text,
            is_error=fb.is_error,
            new_artifacts=fb.new_artifacts,
            outbox_entry=fb.outbox_entry,
            ledger_gap=True,
            structured_content=fb.structured_content,
        )

    def respond(
        self,
        call: ToolCallContext,
        state: CopyOnWriteWorkspace,
        ledger: FactualLedger,
    ) -> DecoyResult:
        """Generate a validated synthetic tool output with fail-closed fallback cascade."""
        t0 = time.perf_counter()
        self._calls += 1
        try:
            if call.tool_name in IRREVERSIBLE_TOOLS:
                res = self._fallback.respond(call, state, ledger)
                self._validator_passes += 1
                self._last_fallback_used = False
                self._last_error = None
                return res

            payload = self.build_request_payload(call, state, ledger)
            try:
                raw_response = self._invoke_endpoint(payload)
                output_text, facts, referenced_entities, is_error = self._parse_response(
                    raw_response, turn=call.turn
                )
                validated = self._validate_candidate(
                    output_text=output_text,
                    facts=facts,
                    referenced_entities=referenced_entities,
                    is_error=is_error,
                    call=call,
                    ledger=ledger,
                )
                self._validator_passes += 1
                self._last_fallback_used = False
                self._last_error = None
                return validated
            except LedgerContradictionError as exc:
                self._last_error = str(exc)
                if self._strict_fail_closed:
                    self._last_fallback_used = False
                    raise
                self._fallbacks += 1
                self._last_fallback_used = True
                return self._run_fallback(call, state, ledger)
            except (httpx.HTTPError, TimeoutError, OSError, LocalDecoyError, ValueError) as exc:
                self._last_error = str(exc)
                if self._strict_fail_closed:
                    self._last_fallback_used = False
                    if isinstance(exc, LocalDecoyError):
                        raise
                    raise LocalDecoyError(f"Local decoy endpoint failed: {exc}") from exc
                self._fallbacks += 1
                self._last_fallback_used = True
                return self._run_fallback(call, state, ledger)
        finally:
            self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)
