from contextlib import asynccontextmanager

import httpx

from knowledge.core.settings import Settings
from knowledge.processor.query_process.v1_graph import build_graph
from knowledge.services.commerce import CommerceReader
from knowledge.services.model import AnswerModel
from knowledge.services.retrieval import Retrieval


@asynccontextmanager
async def lifespan(app):
    settings = Settings()
    app.state.settings = settings
    async with httpx.AsyncClient() as http:
        model = AnswerModel(settings, http)
        retrieval = Retrieval(settings, model)
        app.state.graph = build_graph(CommerceReader(settings, http), retrieval, model, settings)
        try:
            yield
        finally:
            retrieval.close()
