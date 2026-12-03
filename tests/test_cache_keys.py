"""Cache keys end to end.

Most scorers find a paid reply by the cache key saved in its call record, so a refactor that changed how a key is
derived (the request material, the pinned route, a prompt builder, the retry/repair problem strings) would make every
replay miss without any other test noticing. Each test here starts from an entry of a committed plan in ``prereg/``,
the pinned prompt file and an invented document, goes through the same builders a run uses, and requires the exact key.

The keys are **characterization literals** (recorded from the code when the paid replies were backed up, not derived
by hand), except ``test_the_key_is_sha256_of_the_canonical_request_material``, which derives one key by hand from the
key's definition, so the literals cannot all be wrong in the same way. Invented data only; no network, no key, no spend.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from tariff_compiler import paths
from tariff_compiler.compiler import prompt as ir_prompt
from tariff_compiler.compiler.baselines import Attempt, compile_b2
from tariff_compiler.devrun import run as m4run
from tariff_compiler.ir.model import Meta
from tariff_compiler.llm.client import CHAT_URL, request_material
from tariff_compiler.orchestrator.machine import Orchestrator
from tariff_compiler.spike import prompt as spike_prompt
from tariff_compiler.spike.run import model_settings
from tariff_compiler.verify.checks import InstanceVerifier

GLM, DS = "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash"
P05 = json.loads((paths.ROOT / "prereg" / "p05-plan.json").read_text())
SINGLE_CALL_PLAN = json.loads((paths.ROOT / "prereg" / "m3-dev-plan.json").read_text())
LOOP_PLAN = json.loads((paths.ROOT / "prereg" / "m4-dev-plan.json").read_text())
DESC = {"utility": "Invented Valley Electric", "eiaid": 99001, "sector": "Residential", "schedule": "Schedule R-1"}
PAGES = [
    "Schedule R-1 Residential Service. Customer Charge: $12.00 per month",
    "Energy Charge: 11.5¢ per kWh. Tarifa en español: cargo fijo — ¡sí!",
]
META = Meta(utility_eia_id=99001, schedule_code="R-1", sector="Residential", doc_sha256="ab" * 32)


def _key(model: str, messages: list[dict[str, Any]], settings: dict[str, Any], temperature: float, sample: int) -> str:
    return request_material(
        CHAT_URL,
        model,
        messages,
        max_tokens=settings["max_tokens"],
        temperature=temperature,
        sample_index=sample,
        reasoning=settings["reasoning"],
    )[1]


def test_the_key_is_sha256_of_the_canonical_request_material():
    """The key covers endpoint, model, messages, temperature, max_tokens, reasoning and sample index; the pinned
    route travels in the body. Derived here by hand, not by the code."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "Tarifa — ¡sí!"}]
    material = {
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "sample_index": 2,
        "body": {
            "model": GLM,
            "messages": msgs,
            "max_tokens": 16384,
            "temperature": 0.7,
            "provider": {"order": ["relace/fp4"], "allow_fallbacks": False},
            "usage": {"include": True},
            "reasoning": {"effort": "low"},
        },
    }
    by_hand = hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert _key(GLM, msgs, {"max_tokens": 16384, "reasoning": {"effort": "low"}}, 0.7, 2) == by_hand
    # the optional tools field is left out of the body when unset, so no key made before it existed moves
    no_tools = request_material(CHAT_URL, GLM, msgs, max_tokens=16384, temperature=0.7, sample_index=2,
                                reasoning={"effort": "low"}, tools=None)
    assert "tools" not in no_tools[0]["body"] and no_tools[1] == by_hand
    # given, it travels in the body and so changes the key exactly as the definition says
    tools = [{"type": "function", "function": {"name": "submit", "parameters": {"type": "object"}}}]
    with_tools = {**material, "body": {**material["body"], "tools": tools}}
    by_hand_tools = hashlib.sha256(
        json.dumps(with_tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert request_material(CHAT_URL, GLM, msgs, max_tokens=16384, temperature=0.7, sample_index=2,
                            reasoning={"effort": "low"}, tools=tools)[1] == by_hand_tools != by_hand
    # the DeepSeek route is its own pinned endpoint
    material["body"] |= {"model": DS, "provider": {"order": ["wafer/us"], "allow_fallbacks": False}}
    by_hand_ds = hashlib.sha256(
        json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    assert _key(DS, msgs, {"max_tokens": 16384, "reasoning": {"effort": "low"}}, 0.7, 2) == by_hand_ds


SPIKE_KEYS = {
    (GLM, "open_book", 0): "3c79888e01ea5dd395462d4df68f99a219150bd8412f9c126a9301de181ccf88",
    (GLM, "open_book", 1): "9657910c69a2f1497e84d4a23f5cff78435cb4d2d4424b02626fb9dab1c1f3ac",
    (GLM, "open_book", 2): "2cc950799a5e9bf20aed21cf3ec8ede57b55e1e99fbe3bde19070b124d6a0682",
    (DS, "open_book", 0): "a240db5ce4ca9539f9f34928882903358a10c80a791c0294d7ac97fc62a181e3",
    (GLM, "closed_book", 0): "52aafcf7325193cc55abe935f00ab7077bd40838362f4e47acd8b57b8382f55f",
}


@pytest.mark.parametrize(
    "call", P05["calls_per_instance"], ids=lambda c: f"{c['model']}-{c['arm']}-s{c['sample_index']}"
)
def test_spike_prompt_keys_for_every_planned_call(call):
    template = spike_prompt.load_template(paths.ROOT / P05["prompt"]["path"])
    pages = PAGES if call["arm"] == "open_book" else None
    msgs = spike_prompt.build_messages(template, call["arm"], DESC, pages)
    got = _key(call["model"], msgs, model_settings(P05, call["model"]), call["temperature"], call["sample_index"])
    assert got == SPIKE_KEYS[(call["model"], call["arm"], call["sample_index"])]


def test_spike_closed_book_key_for_deepseek_at_its_plan_settings():
    template = spike_prompt.load_template(paths.ROOT / P05["prompt"]["path"])
    msgs = spike_prompt.build_messages(template, "closed_book", DESC)
    assert _key(DS, msgs, model_settings(P05, DS), 0.0, 0) == SPIKE_CLOSED_DS


SPIKE_CLOSED_DS = "2ccd0f7695c6c9c0cf76fe1009be58cd4a35f0747cf14902ae9289eec747cf2f"

# --- the IR prompt: B1/B2 first call and the B2 retry (V0/V1 problem lines) -------------------------------------------

IR_TEMPLATE = ir_prompt.load_template(paths.ROOT / SINGLE_CALL_PLAN["prompt"]["path"])
FIRST = ir_prompt.build_messages(IR_TEMPLATE, DESC, PAGES)
# a reply that parses but fails V1: weekday 14-20 is in two periods (cell overlap)
ALL = {
    "seasons": [{"name": "year", "months": list(range(1, 13))}],
    "periods": [
        {"period": "all", "season": "year", "daytypes": ["weekday", "weekend"], "hours": [0, 24]},
        {"period": "peak", "season": "year", "daytypes": ["weekday"], "hours": [14, 20]},
    ],
}


def _const(value: float, unit: str, page: int, quote: str) -> dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "charge_class": "base",
        "provenance": {"spans": [{"page": page, "quote": quote}], "op": "identity"},
    }


V1_BAD = json.dumps(
    ALL
    | {
        "energy": [
            {
                "period": "all",
                "tiers": [{"max": None, "prices": [_const(11.5, "¢/kWh", 2, "Energy Charge: 11.5¢ per kWh")]}],
            },
            {
                "period": "peak",
                "tiers": [{"max": None, "prices": [_const(11.5, "¢/kWh", 2, "Energy Charge: 11.5¢ per kWh")]}],
            },
        ],
        "fixed_charges": [_const(12.0, "$/month", 1, "Customer Charge: $12.00 per month")],
    }
)
# V0/V1-clean and runnable, but its energy price (0.2 $/kWh) is not printed on the cited page: V2 fails
V2_BAD = json.dumps(
    {
        "seasons": ALL["seasons"],
        "periods": ALL["periods"][:1],
        "energy": [
            {
                "period": "all",
                "tiers": [{"max": None, "prices": [_const(0.2, "$/kWh", 2, "Energy Charge: 11.5¢ per kWh")]}],
            }
        ],
        "fixed_charges": [_const(12.0, "$/month", 1, "Customer Charge: $12.00 per month")],
    }
)


class Recorder:
    """A ``send`` that derives the key of each request it is given and answers from ``replies`` in order."""

    def __init__(self, model: str, settings: dict[str, Any], temperature: float, sample: int, replies: list[str]):
        self.model, self.settings, self.temperature, self.sample = model, settings, temperature, sample
        self.replies, self.keys, self.sent = list(replies), [], []

    def __call__(self, messages: list[dict[str, str]], k: int) -> Attempt:
        key = _key(self.model, messages, self.settings, self.temperature, self.sample)
        self.keys.append(key)
        self.sent.append(messages)
        content = self.replies[min(k, len(self.replies) - 1)]
        return Attempt(k, "ok", content=content, finish_reason="stop", cache_key=key)


B2_KEYS = {
    GLM: [
        "9012e07ba88282862fc3cfa267b472394cd4539b6000c0b5d288b168bdfbf4aa",
        "97be396bf45a3cec7654be934421b331553a49ff545fc0f0234f20d70e9cb8b2",
    ],
    DS: [
        "67fb0bbe889c92601ca2753b236e3221165f4155a4ccfb58037202faf71f1283",
        "0467b11f1d9fa041bf661f10c6b0d045b26066ed9533a97e7176146a6a9f76f8",
    ],
}


@pytest.mark.parametrize("call", SINGLE_CALL_PLAN["calls_per_instance"], ids=lambda c: c["model"])
def test_single_call_first_call_and_b2_retry_keys(call):
    send = Recorder(
        call["model"], SINGLE_CALL_PLAN["models"][call["model"]], call["temperature"], call["sample_index"],
        [V1_BAD, V1_BAD],
    )
    attempts = compile_b2(send, IR_TEMPLATE, FIRST, META, SINGLE_CALL_PLAN["max_schema_retries"])
    assert [a.v1 for a in attempts] == [{"cell_overlap": 1}] * 2  # the retry carried a V1 problem line
    assert "invariant (V1): cell_overlap" in send.sent[1][-1]["content"]
    assert send.keys == B2_KEYS[call["model"]]


B2N_KEYS = [
    "1d240bf087acde0e03f929036e27693b616503d33fb0729250dc24addd3e058d",
    "2363cfb14e21adeffde417af7b6a9445f0cdcf009ba5118777bab9d15f413c80",
]


def test_b2n_sample_key_at_the_plan_temperature():
    """B2-n samples 1+ (prereg/m4-dev-plan.json ``b2n``): GLM at the loop settings, temperature 0.7, sample 1."""
    send = Recorder(GLM, LOOP_PLAN["settings"], LOOP_PLAN["b2n"]["temperature_samples_1_plus"], 1, [V1_BAD, V1_BAD])
    compile_b2(send, IR_TEMPLATE, FIRST, META, LOOP_PLAN["b2n"]["max_schema_retries"])
    assert send.keys == B2N_KEYS


LOOP_KEYS = [
    "9012e07ba88282862fc3cfa267b472394cd4539b6000c0b5d288b168bdfbf4aa",
    "5d1039055a1d1a3aa97b8239676458cc384b6188dd544d1375d38757cabca797",
]


def test_loop_repair_key_carries_the_v2_problem_line():
    """The H1 loop (GLM, R_max 1): attempt 0 fails V2; the repair prompt carries the V2 line from
    ``InstanceVerifier``."""
    send = Recorder(GLM, LOOP_PLAN["settings"], 0.0, 0, [V2_BAD, V2_BAD])
    out = Orchestrator(
        m4run.loop_config(1, 1.0),
        [m4run.glm_tier(send, LOOP_PLAN["settings"])],
        IR_TEMPLATE,
        FIRST,
        InstanceVerifier(PAGES, META),
        label="Linvented",
    ).run()
    assert [t["reason"] for t in out.transitions][:2] == ["reply", "v2_failures"]
    repair = send.sent[1][-1]["content"]
    assert "provenance (V2):" in repair and "at /energy/0/tiers/0/prices/0 (value 0.2 $/kWh; cited page 2)" in repair
    assert send.keys == LOOP_KEYS
    # the loop's first call is the baselines run's GLM B2 attempt 0 (same plan settings and prompt), so the cache
    # serves it once
    assert send.keys[0] == B2_KEYS[GLM][0]
