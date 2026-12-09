import asyncio

from fastapi import APIRouter, Depends, Request

from knowledge.core.http import ServiceError, authorize, bearer
from knowledge.schema.v1 import KnowledgeAnswer, KnowledgeRequest

router = APIRouter()


async def authenticate(request: Request, credentials=Depends(bearer)):
    authorize(credentials, request.app.state.settings.knowledge_service_token.get_secret_value())


@router.post("/v1/knowledge/query", response_model=KnowledgeAnswer, dependencies=[Depends(authenticate)])
async def query(body: KnowledgeRequest, request: Request):
    request.state.message_id = body.message_id
    try:
        async with asyncio.timeout(request.app.state.settings.query_timeout):
            state = await request.app.state.graph.ainvoke({"request": body})
        return state["result"]
    except TimeoutError as exc:
        raise ServiceError(504, "timeout", "知识查询超时，请稍后重试。") from exc
