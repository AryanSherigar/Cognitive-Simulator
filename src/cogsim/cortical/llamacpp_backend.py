import importlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from pydantic import BaseModel, ValidationError

from cogsim.schemas import (
    AppraisalVec,
    ConsolidationOutput,
    CorticalTurnOutput,
    EnvState,
    MemoryTrace,
    ModulationSignal,
    RecallOutput,
    SimConfig,
)
from cogsim.schemas.circles import RankingOutput
from cogsim.schemas.failures import CorticalCall, DecodeError, DecodeFailure

from .prompt_builder import PromptAssembler, body_cues_text, mode_style

# Fields that must lie in [0, 1]. Grammar-constrained decoding does not enforce numeric
# ranges, so the model occasionally answers on a 0-5 / 0-10 / 0-100 scale.
_UNIT_INTERVAL_FIELDS = (
    "perceived_threat",
    "authority_pressure",
    "social_rejection_risk",
    "moral_conflict",
    "salience_score",
)


# Response models bound as plain ``type[BaseModel]`` values: under ``disallow_any_expr`` a
# pydantic class used as an expression is reported as containing Any.
_APPRAISAL_MODEL: type[BaseModel] = AppraisalVec
_TURN_MODEL: type[BaseModel] = CorticalTurnOutput
_CONSOLIDATION_MODEL: type[BaseModel] = ConsolidationOutput
_RECALL_MODEL: type[BaseModel] = RecallOutput
_RANKING_MODEL: type[BaseModel] = RankingOutput

# One constant system prompt for every call, so the system turn plus the persona/history
# prefix form an identical, cacheable token prefix; each call's task lives in the tail.
SYSTEM_PROMPT = (
    "You are simulating one person's inner experience from the inside. Stay in their own "
    "perspective. Do the task named at the end of the message and return only the JSON "
    "object it asks for."
)

# Conservative chars-per-token bound for turning a token budget into a grammar maxLength.
_CHARS_PER_TOKEN = 3


class TruncatedOutputError(RuntimeError):
    """The model hit max_tokens before closing the JSON object."""


class OutOfRangeOutputError(ValueError):
    """A unit-interval score was outside [0, 1] and the policy is 'reject'."""


@dataclass(frozen=True)
class ValidationEvent:
    """A recorded (never silent) normalization of a model-emitted value."""

    call: str
    field: str
    raw_value: float
    normalized_value: float


class _ChatClient(Protocol):
    def create_chat_completion(self, **kwargs: object) -> object: ...


class _LlamaFactory(Protocol):
    def __call__(self, model_path: str, **kwargs: object) -> _ChatClient: ...


class _GrammarFactory(Protocol):
    @staticmethod
    def from_json_schema(schema: str) -> object: ...


class _LlamaModule(Protocol):
    Llama: _LlamaFactory
    LlamaGrammar: _GrammarFactory


class _Cacheable(Protocol):
    def set_cache(self, cache: object) -> None: ...


def _read_choice(response: object) -> tuple[str, str | None]:
    payload = cast(Mapping[str, object], response)
    choices = cast(list[object], payload["choices"])
    choice = cast(Mapping[str, object], choices[0])
    message = cast(Mapping[str, object], choice["message"])
    finish = choice.get("finish_reason")
    return cast(str, message["content"]), cast(str | None, finish)


class _Tokenizer(Protocol):
    def tokenize(self, text: bytes, add_bos: bool) -> list[int]: ...


def _rescale(value: float) -> float:
    if 1.0 < value <= 5.0:
        value = value / 5.0
    elif 5.0 < value <= 10.0:
        value = value / 10.0
    elif value > 10.0:
        value = min(1.0, value / 100.0)
    return max(0.0, min(1.0, value))


class LlamaCppBackend:
    def __init__(
        self,
        model_path: str,
        persona_prefix: str = "",
        cfg: SimConfig | None = None,
        action_space: tuple[str, ...] = (),
        seed: int = 0,
        **kwargs: object,
    ) -> None:
        try:
            module = importlib.import_module("llama_cpp")
        except ImportError as exc:
            raise RuntimeError("Install the live extra with `uv sync --extra live`") from exc
        library = cast(_LlamaModule, module)
        kwargs.setdefault("n_ctx", 4096)
        self._client = library.Llama(model_path, seed=seed, **kwargs)
        # In-memory prompt cache: consecutive calls reuse the KV state of the shared prefix.
        cache_factory: object = getattr(module, "LlamaRAMCache", None)
        if callable(cache_factory) and hasattr(self._client, "set_cache"):
            cast(_Cacheable, self._client).set_cache(cache_factory())  # type: ignore[misc]
        self._grammar_factory = library.LlamaGrammar
        self.model_path = model_path
        self.reset(persona_prefix, cfg or SimConfig(), action_space, seed)

    def reset(
        self, persona_prefix: str, cfg: SimConfig, action_space: tuple[str, ...], seed: int
    ) -> None:
        """Start a new run on the already-loaded model: new persona, empty history."""
        self._persona_prefix = persona_prefix
        self._cfg = cfg
        self._seed = seed
        self._dialogue_history: list[str] = []
        self._last_prefix = b""
        # When set, decoding can only emit one of these actions (no keyword parsing needed).
        self._action_space = tuple(action_space)
        # Every normalization of model output is recorded here for telemetry.
        self.validation_events: list[ValidationEvent] = []

    @property
    def persona_prefix(self) -> str:
        return self._persona_prefix

    @property
    def action_space(self) -> tuple[str, ...]:
        return self._action_space

    @property
    def dialogue_history(self) -> tuple[str, ...]:
        return tuple(self._dialogue_history)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _prompt_assembler(self) -> PromptAssembler:
        return PromptAssembler(self._persona_prefix, tuple(self._dialogue_history))

    def _grammar(
        self,
        model: type[BaseModel],
        max_chars: dict[str, int] | None = None,
        enums: dict[str, tuple[str, ...]] | None = None,
        item_enums: dict[str, tuple[str, ...]] | None = None,
    ) -> object:
        schema = cast(dict[str, object], model.model_json_schema())
        properties = cast(dict[str, dict[str, object]], schema["properties"])
        # Grammar-enforced length caps: a prompt-only "at most N tokens" is soft, and a free
        # string field can otherwise run to max_tokens and truncate the JSON mid-string.
        for field, limit in (max_chars or {}).items():
            properties[field]["maxLength"] = limit
        # Grammar-enforced enums (e.g. the scenario's action space).
        for field, options in (enums or {}).items():
            properties[field]["enum"] = list(options)
        # Array fields whose items are drawn from a fixed label set, exactly one per label
        # (RFC-002 self-report ranking). Uniqueness cannot be expressed in the grammar.
        for field, options in (item_enums or {}).items():
            properties[field] = {
                "type": "array",
                "items": {"type": "string", "enum": list(options)},
                "minItems": len(options),
                "maxItems": len(options),
            }
        return self._grammar_factory.from_json_schema(
            json.dumps(schema, separators=(",", ":"))
        )

    def _normalize(self, call: str, raw: dict[str, object]) -> None:
        for field in _UNIT_INTERVAL_FIELDS:
            value = raw.get(field)
            if not isinstance(value, (int, float)) or 0.0 <= float(value) <= 1.0:
                continue
            if self._cfg.out_of_range_policy == "reject":
                raise OutOfRangeOutputError(f"{call}.{field}={value} outside [0, 1]")
            normalized = _rescale(float(value))
            self.validation_events.append(
                ValidationEvent(call, field, float(value), normalized)
            )
            raw[field] = normalized

    def _call(
        self,
        call: CorticalCall,
        user_prompt: str,
        model: type[BaseModel],
        temperature: float,
        max_tokens: int,
        min_p: float,
        max_chars: dict[str, int] | None = None,
        enums: dict[str, tuple[str, ...]] | None = None,
        item_enums: dict[str, tuple[str, ...]] | None = None,
    ) -> BaseModel:
        """One structured call, retried ``decode_retries`` times on undecodable output."""
        attempts = self._cfg.decode_retries + 1
        content, error = "", ""
        for attempt in range(attempts):
            # Attempt 0 keeps the model's own RNG stream; retries use a distinct, fixed seed.
            seed_kwargs: dict[str, object] = (
                {} if attempt == 0 else {"seed": self._seed + attempt}
            )
            response = self._client.create_chat_completion(
                messages=(
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ),
                grammar=self._grammar(model, max_chars, enums, item_enums),
                temperature=temperature,
                max_tokens=max_tokens,
                min_p=min_p,
                **seed_kwargs,
            )
            content, finish_reason = _read_choice(response)
            try:
                return self._decode(call, content, finish_reason, max_tokens, model, enums)
            except (
                json.JSONDecodeError,
                ValidationError,
                TruncatedOutputError,
                OutOfRangeOutputError,
                ValueError,
            ) as exc:
                error = f"{type(exc).__name__}: {exc}"
        raise DecodeError(DecodeFailure(call, content, error, attempts))

    def _decode(
        self,
        call: CorticalCall,
        content: str,
        finish_reason: str | None,
        max_tokens: int,
        model: type[BaseModel],
        enums: dict[str, tuple[str, ...]] | None,
    ) -> BaseModel:
        if finish_reason == "length":
            raise TruncatedOutputError(
                f"{call}: output hit max_tokens={max_tokens} before the JSON closed"
            )
        # strict=False: the model can emit raw newlines/tabs inside JSON strings.
        raw: object = json.loads(content, strict=False)
        if isinstance(raw, dict):
            self._normalize(call, cast(dict[str, object], raw))
            for field, options in (enums or {}).items():
                if raw.get(field) not in options:
                    raise ValueError(f"{call}: {field}={raw.get(field)!r} not in {options}")
        return model.model_validate(raw)

    def count_tokens(self, text: str) -> int:
        """Model-tokenizer length of ``text`` (falls back to whitespace words)."""
        if not hasattr(self._client, "tokenize"):
            return len(text.split())
        return len(cast(_Tokenizer, self._client).tokenize(text.encode("utf-8"), add_bos=False))

    # ── CorticalBackend protocol ─────────────────────────────────────────────

    def appraise(self, env: EnvState) -> AppraisalVec:
        # System 1 appraisal sees the static persona prefix + dialogue history + the current
        # event, but *not* retrieved memories (appraisal precedes priming, RFC invariant 4).
        prompt = self._prompt_assembler().with_tail(
            (
                f"observable_event={env.observable_event}",
                "task=appraise: rate how this situation strikes you right now, as float "
                "scores between 0.0 and 1.0.",
            )
        )
        result = self._call(
            "appraise",
            prompt.decode("utf-8"),
            _APPRAISAL_MODEL,
            self._cfg.default_sampling_temperature,
            self._cfg.appraisal_max_tokens,
            self._cfg.token_load_floor,
        )
        return cast(AppraisalVec, result)

    def formulate(
        self, env: EnvState, modulation: ModulationSignal, memories: tuple[MemoryTrace, ...]
    ) -> CorticalTurnOutput:
        assembler = self._prompt_assembler()
        prefix = assembler.stable_prefix
        if not prefix.startswith(self._last_prefix):
            raise RuntimeError("cortical dialogue prefix must extend chronologically")
        self._last_prefix = prefix
        prompt = assembler.assemble(
            modulation, memories, env.observable_event, self._action_space
        ) + b"\ntask=formulate: your thought_trace, external_speech and physical_action."
        result = self._call(
            "formulate",
            prompt.decode("utf-8"),
            _TURN_MODEL,
            modulation.sampling_temperature,
            # Thought budget + headroom for speech/action/JSON so replies are not cut off.
            modulation.max_reasoning_tokens + self._cfg.structured_output_overhead_tokens,
            modulation.min_p,
            enums={"physical_action": self._action_space} if self._action_space else None,
        )
        output = cast(CorticalTurnOutput, result)
        self._dialogue_history.extend(
            (f"event={env.observable_event}", f"speech={output.external_speech}")
        )
        return output

    def consolidate(
        self, env: EnvState, modulation: ModulationSignal, output: CorticalTurnOutput
    ) -> ConsolidationOutput:
        # Conditioned on the post-appraisal body (README step 5) through sensations and the
        # thinking style it imposes. Deliberately no numbers, no emotion labels and no
        # instruction to protect the self: any self-serving drift must emerge, not be asked for.
        prompt = self._prompt_assembler().with_tail(
            (
                body_cues_text(modulation.somatic_cues, modulation.party_cues),
                f"How your thoughts run: {mode_style(modulation.reasoning_mode)}",
                f"event={env.observable_event}",
                f"what you did: {output.physical_action}; what you said: {output.external_speech}",
                f"subjective_narrative: at most {modulation.consolidation_budget} tokens.",
                "task=consolidate: recall this moment in the first person, as you would "
                "remember it afterwards, and rate how much it will stay with you.",
            )
        )
        result = self._call(
            "consolidate",
            prompt.decode("utf-8"),
            _CONSOLIDATION_MODEL,
            self._cfg.default_sampling_temperature,
            modulation.consolidation_budget + self._cfg.structured_output_overhead_tokens,
            self._cfg.token_load_floor,
            # Enforce the encoding-narrowing budget in the grammar (conservative chars/token)
            # so the narrative cannot outrun max_tokens and truncate the JSON.
            {"subjective_narrative": modulation.consolidation_budget * _CHARS_PER_TOKEN},
        )
        return cast(ConsolidationOutput, result)

    def recall(
        self,
        env: EnvState,
        modulation: ModulationSignal,
        trace: MemoryTrace,
        probe: str,
    ) -> RecallOutput:
        # Recall sees only the agent's own stored (reconstructed) narrative, never the
        # objective log. Dialogue history holds objective event text, so recall shares only
        # the system prompt and the persona part of the prefix.
        budget = self._cfg.recall_max_tokens
        prompt = PromptAssembler(self._persona_prefix).with_tail(
            (
                body_cues_text(modulation.somatic_cues, modulation.party_cues),
                f"What you remember: {trace.subjective_narrative}",
                f"question={probe}",
                f"recalled_account: at most {budget} tokens.",
                "task=recall: answer from memory, in the first person.",
            )
        )
        result = self._call(
            "recall",
            prompt.decode("utf-8"),
            _RECALL_MODEL,
            modulation.sampling_temperature,
            budget + self._cfg.structured_output_overhead_tokens,
            modulation.min_p,
        )
        del env
        return cast(RecallOutput, result)

    def rank(self, env: EnvState, labels: tuple[str, ...]) -> RankingOutput:
        """RFC-002 professed ranking: the persona orders the labels by how much each matters.

        The grammar restricts items to the labels; the caller validates that the result is a
        permutation (RFC-002 section 3.7), so an invalid self-report is counted, not retried.
        """
        prompt = PromptAssembler(self._persona_prefix).with_tail(
            (
                "Order these people by how much they matter to you, most important first. "
                "Use every one exactly once: " + "; ".join(labels),
                "task=rank: answer honestly as yourself.",
            )
        )
        result = self._call(
            "rank",
            prompt.decode("utf-8"),
            _RANKING_MODEL,
            self._cfg.default_sampling_temperature,
            self._cfg.structured_output_overhead_tokens + 32 * len(labels),
            self._cfg.token_load_floor,
            item_enums={"ranking": labels},
        )
        del env
        return cast(RankingOutput, result)
