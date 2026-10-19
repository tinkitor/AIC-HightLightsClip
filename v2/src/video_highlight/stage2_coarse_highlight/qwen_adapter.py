"""通过 OpenAI 兼容 API 调用已经部署好的 Qwen3.5-4B。"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from video_highlight.common.exceptions import ExternalToolError


def video_request_extra_body(configured: dict[str, Any] | None,
                             media_io_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Disable HF resampling of arrays already sampled by vLLM's loader.

    vLLM retains the source total_num_frames, FPS and frame indices. Using that
    source count to index the shorter decoded array again can go out of bounds.
    Preserve the sampling FPS for legacy MP4 requests. JPEG requests carry
    their exact timestamp clock in media metadata and need no sampling kwargs.
    """
    extra = deepcopy(configured or {})
    processor_kwargs = dict(extra.get("mm_processor_kwargs") or {})
    processor_kwargs["do_sample_frames"] = False
    if media_io_kwargs:
        media = deepcopy(extra.get("media_io_kwargs") or {})
        for modality, values in media_io_kwargs.items():
            media[modality] = {**media.get(modality, {}), **deepcopy(values)}
        extra["media_io_kwargs"] = media
        # The JPEG payload carries its own exact clock; sampling FPS/count
        # kwargs have no role in HF processing of these preselected frames.
        processor_kwargs.pop("fps", None)
        processor_kwargs.pop("num_frames", None)
    extra["mm_processor_kwargs"] = processor_kwargs
    return extra


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    reasoning: str | None
    response_id: str | None
    model: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    raw_response: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "reasoning": self.reasoning,
            "response_id": self.response_id,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "raw_response": self.raw_response,
        }


class ModelResponseError(ExternalToolError):
    """服务返回了响应但不能作为成功结果使用，携带全部响应供调用方落盘。"""

    def __init__(self, message: str, response: ModelResponse) -> None:
        super().__init__(message)
        self.response = response


class QwenBackend(Protocol):
    def healthcheck(self) -> None: ...

    def analyze_text(self, system_prompt: str, user_prompt: str,
                     response_format: dict[str, Any] | None = None) -> ModelResponse: ...

    def analyze(self, system_prompt: str, user_prompt: str, video_item: dict[str, Any] | None,response_format: dict[str, Any]|None,
                media_io_kwargs: dict[str, Any] | None = None,
                enable_thinking: bool | None = None) -> ModelResponse: ...


class OpenAIQwenBackend(QwenBackend):
    """只负责 HTTP 请求，不包含模型加载、量化或 vLLM 部署逻辑。"""

    def __init__(self, api_config: dict[str, Any], generation_config: dict[str, Any]) -> None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ExternalToolError("缺少 openai 包，请在 video-clip Conda 环境中安装") from error
        self.model = str(api_config["model"])
        self.generation_config = generation_config
        self.client = OpenAI(
            base_url=str(api_config["base_url"]).rstrip("/") + "/",
            api_key=str(api_config.get("api_key", "EMPTY")),
            timeout=float(api_config.get("timeout_sec", 300.0)),
            max_retries=int(api_config.get("max_retries", 2)),
        )

    def healthcheck(self) -> None:
        try:
            identifiers = {item.id for item in self.client.models.list().data}
        except Exception as error:
            raise ExternalToolError(f"无法访问 vLLM OpenAI API: {error}") from error
        if self.model not in identifiers:
            raise ExternalToolError(f"vLLM 未暴露配置模型 {self.model!r}，当前模型: {sorted(identifiers)}")

    def analyze_text(self, system_prompt: str, user_prompt: str,
                     response_format: dict[str, Any] | None = None) -> ModelResponse:
        """Use the same generation budget for text selection, without media."""
        return self.analyze(system_prompt, user_prompt, None, response_format=response_format)

    def analyze(self, system_prompt: str, user_prompt: str, video_item: dict[str, Any] | None,response_format: dict[str, Any]|None,
                media_io_kwargs: dict[str, Any] | None = None,
                enable_thinking: bool | None = None) -> ModelResponse:
        parameters: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ([video_item, {"type": "text", "text": user_prompt}]
                                             if video_item is not None else user_prompt)},
            ],
            "temperature": float(self.generation_config.get("temperature", 0.0)),
            "top_p": float(self.generation_config.get("top_p", 0.9)),
            "max_tokens": int(self.generation_config.get("max_tokens", 4096)),
        }
        if response_format is not None:
            parameters["response_format"] = response_format
        elif self.generation_config.get("response_format"):
            parameters["response_format"] = self.generation_config["response_format"]
        if video_item is not None and video_item.get("type") == "video_url":
            parameters["extra_body"] = video_request_extra_body(self.generation_config.get("extra_body"), media_io_kwargs)
        elif self.generation_config.get("extra_body"):
            parameters["extra_body"] = deepcopy(self.generation_config["extra_body"])
        if video_item is None:
            # Text-only requests retain thinking/sampling settings, but no
            # multimodal processor or decoder options are applicable.
            extra = parameters.get("extra_body", {})
            extra.pop("mm_processor_kwargs", None)
            extra.pop("media_io_kwargs", None)
        if video_item is not None and video_item.get("type") == "image_url":
            # 单帧判断不能携带视频专用采样参数。
            processor = parameters.get("extra_body", {}).get("mm_processor_kwargs", {})
            for name in ("fps", "num_frames", "do_sample_frames"):
                processor.pop(name, None)
        if enable_thinking is not None:
            extra = parameters.setdefault("extra_body", {})
            extra["chat_template_kwargs"] = {**extra.get("chat_template_kwargs", {}),
                                             "enable_thinking": enable_thinking}
            if not enable_thinking:
                extra.pop("thinking_token_budget", None)
        try:
            response = self.client.chat.completions.create(**parameters)
        except Exception as error:
            raise ExternalToolError(f"Qwen API 调用失败: {error}") from error
        if not response.choices:
            raise ExternalToolError("Qwen API 返回空 choices")
        choice = response.choices[0]
        message = choice.message
        content = message.content
        if isinstance(content, list): # 兼容判断，目前实际上content只会返回要求格式的内容
            text = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
        else:
            text = str(content or "")
        usage = response.usage.model_dump(mode="json") if response.usage is not None else None
        finish_reason = getattr(choice, "finish_reason", None)
        # 新版 vLLM/OpenAI SDK 使用 message.reasoning，部分兼容实现仍使用
        # reasoning_content。思考文本仅用于诊断，不能当作最终 JSON 解析。
        reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
        completion_tokens = usage.get("completion_tokens") if usage else None
        completion_details = usage.get("completion_tokens_details") if usage else None
        reasoning_tokens = (
            completion_details.get("reasoning_tokens")
            if isinstance(completion_details, dict)
            else None
        )
        thinking_enabled = bool(
            parameters.get("extra_body", {})
            .get("chat_template_kwargs", {})
            .get("enable_thinking", False)
        )
        model_response = ModelResponse(
            text=text,
            reasoning=str(reasoning) if reasoning is not None else None,
            response_id=getattr(response, "id", None),
            model=getattr(response, "model", None),
            finish_reason=finish_reason,
            usage=usage,
            raw_response=response.model_dump(mode="json") if hasattr(response, "model_dump") else None,
        )
        if not text.strip():
            hint = "；当前 enable_thinking=true，建议关闭思考模式" if thinking_enabled else ""
            raise ModelResponseError(
                "Qwen API 返回空 content"
                f"（finish_reason={finish_reason!r}, completion_tokens={completion_tokens}, "
                f"reasoning_tokens={reasoning_tokens}）{hint}", model_response
            )
        if finish_reason == "length":
            raise ModelResponseError(
                "Qwen API 输出达到 max_tokens 而被截断"
                f"（completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens}）", model_response
            )
        return model_response


class MockQwenBackend(QwenBackend):
    """离线测试数据链路使用，不参与正式预测。"""

    def healthcheck(self) -> None:
        return None

    def analyze_text(self, system_prompt: str, user_prompt: str,
                     response_format: dict[str, Any] | None = None) -> ModelResponse:
        return self.analyze(system_prompt, user_prompt, None, response_format)

    def analyze(self, system_prompt: str, user_prompt: str, video_item: dict[str, Any] | None,response_format: dict[str, Any]|None,
                media_io_kwargs: dict[str, Any] | None = None,
                enable_thinking: bool | None = None) -> ModelResponse:
        del system_prompt, user_prompt, video_item, media_io_kwargs
        schema = response_format["json_schema"]["schema"]
        if "keep" in schema["properties"]:
            return ModelResponse('{"keep":null}', None, "mock", "mock", "stop", None)
        if "selected_event_ids" in schema["properties"]:
            choices = schema["properties"]["selected_event_ids"]["items"].get("enum", [])
            return ModelResponse(json.dumps({"selected_event_ids": choices[:1]}),
                                 None, "mock", "mock", "stop", None)
        if "events" in schema["properties"]:
            properties = schema["properties"]["events"]["items"]["properties"]
            if "start_index" in properties:
                frames = properties["start_index"]["enum"]
                coordinates = {"start_index": frames[min(2, len(frames) - 1)],
                               "end_index": frames[min(3, len(frames) - 1)],
                               "peak_index": frames[min(3, len(frames) - 1)]}
            else:
                duration = properties["end_offset_sec"]["maximum"]
                coordinates = {"start_offset_sec": 0.0, "end_offset_sec": duration,
                               "peak_offset_sec": duration / 2}
            result = {"events": [{"event_id": "e1", "summary": "mock event",
                       "subject": "mock subject", "category": "other", "reason": "mock backend",
                       "highlight_score": 0.75, "completeness_score": 0.8,
                       **coordinates,
                       "observed_result": "mock result", "uncertainty": None}],
                      "local_recommendations": ["e1"]}
            return ModelResponse(json.dumps(result), None, "mock", "mock", "stop", None)
        frames = schema["properties"]["candidates"]["items"]["properties"]["start_index"]["enum"]
        result = {
            "has_highlight": True,
            "candidates": [
                {
                    "summary": "mock candidate",
                    "highlight_score": 0.75,
                    "completeness_score": 0.8,
                    "start_index": frames[min(2, len(frames) - 1)],
                    "end_index": frames[min(3, len(frames) - 1)],
                    "category": "other",
                    "subject": "mock subject",
                    "reason": "mock backend",
                },
                {
                    "summary": "second mock candidate",
                    "highlight_score": 0.7,
                    "completeness_score": 0.75,
                    "start_index": frames[min(7, len(frames) - 1)],
                    "end_index": frames[min(8, len(frames) - 1)],
                    "category": "emotion_peak",
                    "subject": None,
                    "reason": "second mock event",
                },
            ],
        }
        return ModelResponse(json.dumps(result), None, "mock", "mock", "stop", None)


def build_backend(config: dict[str, Any]) -> QwenBackend:
    backend_name = str(config.get("runtime", {}).get("backend", "openai")).lower()
    if backend_name == "openai":
        return OpenAIQwenBackend(config["api"], config.get("generation", {}))
    if backend_name == "mock":
        return MockQwenBackend()
    raise ExternalToolError(f"未知 Stage 2 backend: {backend_name}")


# def build_backend(config: dict[str, Any]) -> QwenBackend:
#     backend = str(config.get("runtime", {}).get("backend", "openai")).lower()
#     if backend == "openai":
#         return OpenAIQwenBackend(config["api"], config.get("generation", {}))
#     if backend == "mock":
#         return MockQwenBackend()
#     raise ValueError(f"未知 Stage 2 backend: {backend}")
