from fastapi import HTTPException

from backend.app.agent.prompts import SYSTEM_PROMPT
from backend.app.core.admin_store import AdminStore
from backend.app.core.config import settings
from backend.app.core.schemas import ChatRequest, ChatResponse
from backend.app.providers.openai_compatible import (
    ProviderConfigurationError,
    ProviderRequestError,
)
from backend.app.providers.registry import get_provider


class LearningAgent:
    def __init__(self, store: AdminStore | None = None) -> None:
        self.store = store or AdminStore()

    async def respond(self, request: ChatRequest) -> ChatResponse:
        defaults = {
            "provider": settings.ai_provider,
            "model": settings.ai_model or "",
            "base_url": settings.ai_base_url or "",
            "system_prompt": SYSTEM_PROMPT,
            "language": "mixed",
            "context_limit": 4000,
        }
        config = self.store.read_settings(defaults)
        try:
            provider = get_provider(
                config.get("provider", "disabled"),
                model=config.get("model", ""),
                base_url=config.get("base_url", ""),
            )
            system_prompt = config.get("system_prompt") or SYSTEM_PROMPT
            system_prompt += (
                "\n\nLearner profile: Grade "
                f"{request.grade}; subject: {request.subject or 'not specified'}; "
                f"learning track: {request.track}; response language: "
                f"{request.language}. "
                "No verified curriculum retrieval is connected yet. Do not claim "
                "that a topic or answer is confirmed by Nepal CDC. Clearly distinguish "
                "general educational explanations from verified syllabus content."
            )
            answer = await provider.generate(
                system_prompt=system_prompt,
                user_message=request.message.strip(),
            )
        except ProviderConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ProviderRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return ChatResponse(
            answer=answer,
            mode="explain",
            sources=[],
            next_question="Would you like a simpler explanation or a practice question?",
            curriculum_verified=False,
        )
