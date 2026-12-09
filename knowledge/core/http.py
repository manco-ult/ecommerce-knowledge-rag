from secrets import compare_digest

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer = HTTPBearer(auto_error=False)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message


def authorize(credentials: HTTPAuthorizationCredentials | None, token: str):
    if not token:
        raise ServiceError(503, "unavailable", "服务凭据尚未配置。")
    if credentials is None or not compare_digest(credentials.credentials.encode(), token.encode()):
        raise ServiceError(401, "unauthorized", "服务认证失败。")


def error_response(request: Request, error: ServiceError, message_id=None):
    mid = message_id or getattr(request.state, "message_id", None) or request.headers.get("X-Message-Id")
    if not isinstance(mid, str) or not mid.strip() or len(mid) > 128:
        mid = None
    return JSONResponse({"code": error.code, "message": error.message, "message_id": mid}, status_code=error.status)


def validation_response(request: Request, exc: RequestValidationError):
    mid = exc.body.get("message_id") if isinstance(exc.body, dict) else None
    return error_response(request, ServiceError(422, "invalid_request", "请求参数不符合知识服务契约。"), mid)
