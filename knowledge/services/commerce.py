from urllib.parse import quote

import httpx
from pydantic import ValidationError

from knowledge.core.http import ServiceError
from knowledge.schema.commerce import LogisticsFacts, OrderFacts, ProductData, Response


class CommerceReader:
    def __init__(self, settings, http):
        self.settings = settings
        self.http = http

    async def read(self, request, kind):
        focus_id = request.focused_object.id
        # A dot-only segment would be normalized as navigation by HTTP clients.
        if focus_id in {".", ".."} or request.sender_id in {".", ".."}:
            raise ServiceError(404, "not_found", "请重新选择业务对象。")
        key = quote(focus_id, safe="")
        headers = {"X-Message-Id": request.message_id} if request.message_id.isascii() and request.message_id.isprintable() else {}
        if kind == "product":
            route, schema = f"/products/{key}", ProductData
        else:
            user = quote(request.sender_id, safe="")
            route = f"/v1/users/{user}/orders/{key}"
            headers["Authorization"] = f"Bearer {self.settings.commerce_service_token.get_secret_value()}"
            schema = OrderFacts
            if kind == "logistics":
                route += "/logistics"
                schema = LogisticsFacts
        try:
            response = await self.http.get(self.settings.commerce_api_base_url.rstrip("/") + route,
                                           headers=headers, timeout=self.settings.commerce_timeout)
            if response.status_code == 404:
                raise ServiceError(404, "not_found", "请重新选择业务对象。")
            response.raise_for_status()
            data = Response[schema].model_validate_json(response.content).data
            entity_id = data.product_id if kind == "product" else data.order_id
            if entity_id != focus_id:
                raise ValueError("对象标识不匹配")
            return data
        except httpx.TimeoutException as exc:
            raise ServiceError(504, "timeout", "中台查询超时。") from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code == 504:
                raise ServiceError(504, "timeout", "中台查询超时。") from exc
            if code in {401, 403, 503}:
                raise ServiceError(503, "unavailable", "中台暂不可用。") from exc
            raise ServiceError(502, "upstream_failure", "中台响应无效。") from exc
        except httpx.RequestError as exc:
            raise ServiceError(503, "unavailable", "中台暂不可用。") from exc
        except (ValidationError, ValueError) as exc:
            raise ServiceError(502, "upstream_failure", "中台数据与契约不符。") from exc
