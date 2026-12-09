from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

class Phase(str,Enum):
    ENCODE='encode'
    PREFILL='prefill'
    GENERATE='generate'
    DONE='done'

@dataclass
class Request:
    rid: str
    arrival_ms: float
    prompt_tokens: int
    max_new_tokens: int = 256
    encoder_layer: int = 0
    prefill_done: int = 0
    generated: int = 0
    phase: Phase = Phase.ENCODE
    last_emit_ms: float|None = None
    first_emit_ms: float|None = None
    cache: dict[str,Any] = field(default_factory=dict)
    @property
    def context(self): return self.prefill_done+self.generated

@dataclass(frozen=True)
class EncodeWork:
    rid: str
    start: int
    stop: int

@dataclass(frozen=True)
class PrefillWork:
    rid: str
    start: int
    stop: int

@dataclass
class Plan:
    encode: list[EncodeWork] = field(default_factory=list)
    prefill: list[PrefillWork] = field(default_factory=list)
    ongoing: list[str] = field(default_factory=list)
    predicted_ms: float = 0
    budget_ms: float = 0
    started_ms: float = 0
    predicted_deadline_miss: bool = False
