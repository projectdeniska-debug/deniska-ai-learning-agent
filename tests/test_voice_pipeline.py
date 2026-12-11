import asyncio
import json
import struct

import httpx
from pydantic import SecretStr

from backend.app.core.config import settings
from backend.app.voice.providers.cloudflare_azure import (
    AudioTurnDetector,
    CloudflareAzureVoiceProvider,
    pcm_to_wav,
    response_locale,
)


def test_pcm_audio_is_wrapped_as_mono_16khz_wav():
    wav = pcm_to_wav(b"\x01\x00" * 256)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    assert int.from_bytes(wav[22:24], "little") == 1
    assert int.from_bytes(wav[24:28], "little") == 16_000


def test_output_voice_is_selected_for_english_and_nepali():
    assert response_locale("Let us study physics.") == ("en-US", "en-US-JennyNeural")
    assert response_locale("आज भौतिकशास्त्र पढौँ।") == ("ne-NP", "ne-NP-HemkalaNeural")


def test_server_vad_finishes_a_turn_after_silence():
    detector = AudioTurnDetector(threshold=100)
    voice = struct.pack("<h", 1200) * 256
    silence = b"\x00\x00" * 256
    completed = None
    for _ in range(10):
        completed = detector.feed(voice) or completed
    for _ in range(50):
        completed = detector.feed(silence) or completed
    assert completed is not None
    assert voice in completed
    assert len(completed) < 16_000 * 2 * 12


def test_full_bilingual_turn_uses_mocked_cloudflare_and_azure(monkeypatch):
    monkeypatch.setattr(settings, "live_voice_student_terms_confirmed", True)
    monkeypatch.setattr(settings, "live_voice_model", "@cf/qwen/qwen3-30b-a3b-fp8")
    monkeypatch.setattr(settings, "live_voice_cloudflare_account_id", "a" * 32)
    monkeypatch.setattr(settings, "live_voice_cloudflare_api_token", SecretStr("test-cloudflare"))
    monkeypatch.setattr(settings, "live_voice_azure_speech_key", SecretStr("test-azure"))
    monkeypatch.setattr(settings, "live_voice_azure_speech_region", "eastus")
    monkeypatch.setattr(settings, "live_voice_vad_threshold", 100)
    monkeypatch.setattr(settings, "live_voice_max_turns_per_session", 6)
    requests_seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request.url.path)
        if "/ai/run/@cf/openai/whisper-large-v3-turbo" in request.url.path:
            payload = json.loads(request.content)
            assert payload["audio"][:4] == [82, 73, 70, 70]
            return httpx.Response(200, json={"success": True, "result": {"text": "नमस्ते"}})
        if request.url.path.endswith("/ai/v1/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "नमस्ते, आज भौतिकशास्त्र पढौँ।"}}]},
            )
        if request.url.host == "eastus.tts.speech.microsoft.com":
            assert b"ne-NP-HemkalaNeural" in request.content
            return httpx.Response(200, content=b"\x01\x00" * 2048)
        return httpx.Response(404)

    async def run_turn():
        provider = CloudflareAzureVoiceProvider(transport=httpx.MockTransport(handler))
        session = await provider.connect(system_instruction="Be a concise science tutor.")
        voice = struct.pack("<h", 1200) * 256
        silence = b"\x00\x00" * 256
        for _ in range(10):
            await session.send_audio(voice)
        for _ in range(50):
            await session.send_audio(silence)

        events = []
        async for event in session.receive_events():
            events.append(event)
            if isinstance(event, dict) and event.get("type") == "assistant_audio_end":
                break
        await session.close()
        return events

    events = asyncio.run(run_turn())
    event_types = [event.get("type") for event in events if isinstance(event, dict)]
    assert event_types == [
        "turn_processing",
        "user_transcript",
        "assistant_text",
        "assistant_audio_start",
        "assistant_audio_end",
    ]
    assert any(isinstance(event, bytes) for event in events)
    assert len(requests_seen) == 3


def test_cloudflare_only_turn_speaks_english_without_azure(monkeypatch):
    monkeypatch.setattr(settings, "live_voice_student_terms_confirmed", True)
    monkeypatch.setattr(settings, "live_voice_model", "@cf/qwen/qwen3-30b-a3b-fp8")
    monkeypatch.setattr(settings, "live_voice_cloudflare_account_id", "a" * 32)
    monkeypatch.setattr(settings, "live_voice_cloudflare_api_token", SecretStr("test-cloudflare"))
    monkeypatch.setattr(settings, "live_voice_azure_speech_key", None)
    monkeypatch.setattr(settings, "live_voice_azure_speech_region", None)

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/ai/v1/chat/completions"):
            assert "simple English" in json.loads(request.content)["messages"][0]["content"]
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hello."}}]})
        if request.url.path.endswith("/ai/run/@cf/deepgram/aura-1"):
            payload = json.loads(request.content)
            assert payload["encoding"] == "linear16" and payload["sample_rate"] == 24_000
            return httpx.Response(200, content=b"\x01\x00" * 2048, headers={"content-type": "audio/l16"})
        return httpx.Response(404)

    async def run():
        provider = CloudflareAzureVoiceProvider(transport=httpx.MockTransport(handler))
        session = await provider.connect(system_instruction="Be a tutor.")
        async with session.client as client:
            text = await provider.answer(client, system_instruction="Be a tutor.", transcript="namaste")
            return await provider.synthesize(client, text)

    assert asyncio.run(run()) == b"\x01\x00" * 2048
