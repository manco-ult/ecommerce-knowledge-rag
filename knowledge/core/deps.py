from contextlib import AsyncExitStack, asynccontextmanager

import httpx

from knowledge.core.settings import get_settings
from knowledge.processor.query_process.v1_graph import build_graph
from knowledge.services.commerce import CommerceReader
from knowledge.services.model import AnswerModel
from knowledge.services.retrieval import Retrieval
from knowledge.services.retrieval_cache import RetrievalCache


@asynccontextmanager
async def lifespan(app):
    settings = get_settings()
    app.state.settings = settings
    async with AsyncExitStack() as resources:
        http = await resources.enter_async_context(httpx.AsyncClient())
        cache = RetrievalCache(settings)
        resources.push_async_callback(cache.close)
        model = AnswerModel(settings, http)
        retrieval = Retrieval(settings, model, cache)
        resources.callback(retrieval.close)
        app.state.graph = build_graph(CommerceReader(settings, http), retrieval, model, settings)
        yield
