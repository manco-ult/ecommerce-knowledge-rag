from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from knowledge.api.query_router import router
from knowledge.core.deps import lifespan
from knowledge.core.http import ServiceError, error_response, validation_response

app = FastAPI(title="电商知识服务", version="1.0.0", lifespan=lifespan)
app.include_router(router)
app.add_exception_handler(RequestValidationError, validation_response)


@app.exception_handler(ServiceError)
async def handle_error(request: Request, exc: ServiceError):
    return error_response(request, exc)


@app.get("/health")
async def health():
    return {"status": "ok"}
