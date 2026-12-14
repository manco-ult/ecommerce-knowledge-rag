import asyncio
import json
import logging

from fastapi.responses import StreamingResponse

from fastapi import APIRouter, Depends, Request

from knowledge.core.http import ServiceError, authorize, bearer
from knowledge.schema.v1 import KnowledgeAnswer, KnowledgeRequest

router = APIRouter()


async def authenticate(request: Request, credentials=Depends(bearer)):
    authorize(credentials, request.app.state.settings.knowledge_service_token.get_secret_value())


async def stream_query(body, app):
    def frame(event, **data):
        payload = json.dumps({"message_id": body.message_id, **data}, ensure_ascii=False)
        return f"event: {event}\ndata: {payload}\n\n"

    try:
        async with asyncio.timeout(app.state.settings.query_timeout):
            result = None
            async for mode, value in app.state.graph.astream(
                {"request": body}, stream_mode=["custom", "values"]
            ):
                if mode == "custom" and isinstance(value, str):
                    yield frame("progress", stage=value)
                elif mode == "values" and "result" in value:
                    result = value["result"]
            answer = KnowledgeAnswer.model_validate(result)
            if answer.message_id != body.message_id:
                raise ValueError("知识响应关联号不匹配")
        yield frame("done", **answer.model_dump(mode="json", exclude={"message_id"}))
    except TimeoutError:
        yield frame("error", code="timeout")
    except ServiceError as exc:
        yield frame("error", code=exc.code)
    except Exception:
        logging.getLogger(__name__).exception("knowledge stream failed, id=%s", body.message_id)
        yield frame("error", code="upstream_failure")


@router.post("/v1/knowledge/query", response_model=KnowledgeAnswer, dependencies=[Depends(authenticate)],
             responses={200: {"content": {"text/event-stream": {}}}})
async def query(body: KnowledgeRequest, request: Request):
    request.state.message_id = body.message_id
    if request.headers.get("accept") == "text/event-stream":
        return StreamingResponse(stream_query(body, request.app), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})
    try:
        async with asyncio.timeout(request.app.state.settings.query_timeout):
            state = await request.app.state.graph.ainvoke({"request": body})
        return state["result"]
    except TimeoutError as exc:
        raise ServiceError(504, "timeout", "知识查询超时，请稍后重试。") from exc
