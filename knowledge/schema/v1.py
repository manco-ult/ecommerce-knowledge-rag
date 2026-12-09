from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


class DTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Id = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"\S")]
Label = Annotated[str, StringConstraints(min_length=1, max_length=256, pattern=r"\S")]
Intent = Literal["product_info", "order_info", "refund_policy", "return_policy",
                 "shipping_policy", "platform_rule", "general_ecommerce_info"]


class Focus(DTO):
    type: Literal["product", "order"]
    id: Id
    title: Label | None


class HistoryEntry(DTO):
    role: Literal["user", "bot"]
    text: str = Field(min_length=1, max_length=2048, pattern=r"\S")


class KnowledgeRequest(DTO):
    message_id: Id
    session_id: Id
    sender_id: Id
    query: str = Field(min_length=1, max_length=4096, pattern=r"\S")
    intents: list[Intent] = Field(min_length=1, json_schema_extra={"uniqueItems": True})
    focused_object: Focus | None
    recent_messages: list[HistoryEntry] = Field(max_length=12)

    @field_validator("intents")
    @classmethod
    def unique_intents(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("重复的知识意图")
        return values


class Source(DTO):
    kind: Literal["order", "logistics", "product", "faq", "document"]
    ref: Id
    label: Label


class KnowledgeAnswer(DTO):
    message_id: Id
    outcome: Literal["answered", "partial", "needs_clarification", "no_evidence"]
    answer: str = Field(min_length=1, max_length=8192, pattern=r"\S")
    sources: list[Source] = Field(max_length=24)

    @model_validator(mode="after")
    def check_sources(self):
        if bool(self.sources) != (self.outcome in {"answered", "partial"}):
            raise ValueError("回答状态与来源不匹配")
        if len({(s.kind, s.ref) for s in self.sources}) != len(self.sources):
            raise ValueError("重复来源")
        return self
