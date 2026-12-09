from typing import Literal
from typing_extensions import Required, TypedDict
from pydantic import Field

from knowledge.schema.v1 import DTO, Id, Intent, KnowledgeAnswer, KnowledgeRequest, Label, Source


class RetrievalHit(DTO):
    ref: Id
    label: Label
    content: str = Field(pattern=r"\S")
    score: float | None


class Evidence(DTO):
    source: Source
    content: str = Field(pattern=r"\S")
    intents: list[Intent] = Field(min_length=1)


Issue = Literal["missing", "unavailable", "timeout", "upstream_failure", "not_found"]


class KnowledgeGraphState(TypedDict, total=False):
    request: Required[KnowledgeRequest]
    rewritten_query: str
    item_names: list[str]
    commerce_evidence: list[Evidence]
    policy_evidence: list[Evidence]
    manual_evidence: list[Evidence]
    commerce_issue: Issue
    manual_issue: Issue
    policy_issue: Issue
    result: KnowledgeAnswer
