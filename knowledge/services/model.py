import json

import httpx

from knowledge.core.http import ServiceError


class AnswerModel:
    def __init__(self, settings, http):
        self.settings = settings
        self.http = http

    async def complete(self, instruction, payload, *, structured=False):
        settings = self.settings
        key = settings.openai_api_key.get_secret_value()
        if not key:
            raise ServiceError(503, "unavailable", "回答模型尚未配置。")
        body = {"model": settings.llm_model, "temperature": 0, "messages": [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]}
        if structured:
            body["response_format"] = {"type": "json_object"}
        try:
            response = await self.http.post(settings.llm_base_url.rstrip("/") + "/chat/completions",
                                            headers={"Authorization": f"Bearer {key}"}, json=body,
                                            timeout=settings.query_timeout)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError()
            return json.loads(content) if structured else content.strip()
        except httpx.TimeoutException as exc:
            raise ServiceError(504, "timeout", "回答模型超时。") from exc
        except httpx.HTTPError as exc:
            raise ServiceError(503, "unavailable", "回答模型暂不可用。") from exc
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ServiceError(502, "upstream_failure", "回答模型返回格式无效。") from exc
