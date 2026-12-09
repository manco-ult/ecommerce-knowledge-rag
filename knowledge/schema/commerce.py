from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

Id = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"\S")]
Status = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"\S")]
Description = Annotated[str, StringConstraints(min_length=1, max_length=2048, pattern=r"\S")]
Money = Annotated[str, StringConstraints(pattern=r"^[0-9]+(\.[0-9]+)?$")]


class DTO(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class OrderItem(DTO):
    product_id: Id
    title: str = Field(min_length=1, max_length=512, pattern=r"\S")
    quantity: int = Field(ge=1)
    price: Money


class OrderFacts(DTO):
    order_id: Id
    status: Status
    status_desc: Description
    amount: Money
    created_at: AwareDatetime
    items: list[OrderItem]


class Trace(DTO):
    time: AwareDatetime
    desc: Description


class Shipment(DTO):
    logistics_company: Id
    status: Status
    status_desc: Description
    traces: list[Trace]


class LogisticsFacts(DTO):
    order_id: Id
    shipment: Shipment | None


class ProductData(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")
    product_id: Id
    title: str
    description: str
    price: str
    stock_status: str
    cover_url: str | None = None
    attributes: dict[str, Any]


T = TypeVar("T")


class Response(DTO, Generic[T]):
    code: Literal[0]
    message: str
    data: T
