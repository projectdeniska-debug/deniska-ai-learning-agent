from __future__ import annotations

import asyncio
import io
import math
import re
import struct
import time
import wave
from collections import deque
from xml.sax.saxutils import escape

import httpx

from backend.app.core.config import settings
from backend.app.voice.contracts import VoiceEvent
from backend.app.providers.openai_compatible import ProviderRequestError


CLOUDFLARE_WHISPER_MODEL = "@cf/openai/whisper-large-v3-turbo"
CLOUDFLARE_CHAT_MODEL = "@cf/qwen/qwen3-30b-a3b-fp8"
# Used when no Azure key is set. English only: Workers AI has no Nepali TTS voice.
CLOUDFLARE_TTS_MODEL = "@cf/deepgram/aura-1"
MAX_TURN_SECONDS = 12
MAX_TURN_BYTES = 16_000 * 2 * MAX_TURN_SECONDS
MAX_TTS_BYTES = 1_200_000
MAX_AUDIO_EVENT_BYTES = 8192
PRE_ROLL_BYTES = 6400
VAD_SILENCE_MS = 700
MIN_VOICE_MS = 140
POST_PLAYBACK_MUTE_SECONDS = 0.35


def azure_tts_configured(config=settings) -> bool:
    region = (config.live_voice_azure_speech_region or "").strip()
    azure_key = config.live_voice_azure_speech_key
    return bool(
        azure_key
        and azure_key.get_secret_value().strip()
        and re.fullmatch(r"[a-z0-9-]+", region, re.IGNORECASE)
    )


def voice_provider_configured(config=settings) -> bool:
    """Cloudflare is required; Azure is optional and only adds the Nepali voice."""
    account_id = (config.live_voice_cloudflare_account_id or "").strip()
    cloudflare_token = config.live_voice_cloudflare_api_token
    return bool(
        config.live_voice_model == CLOUDFLARE_CHAT_MODEL
        and config.live_voice_student_terms_confirmed
        and re.fullmatch(r"[a-fA-F0-9]{32}", account_id)
        and cloudflare_token
        and cloudflare_token.get_secret_value().strip()
    )


def pcm_to_wav(pcm16: bytes, sample_rate: int = 16_000) -> bytes:
    if not pcm16 or len(pcm16) % 2:
        raise ValueError("PCM audio must contain complete 16-bit samples.")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm16)
    return output.getvalue()


def response_locale(text: str) -> tuple[str, str]:
    if any("\u0900" <= character <= "\u097f" for character in text):
        return "ne-NP", "ne-NP-HemkalaNeural"
    return "en-US", "en-US-JennyNeural"


class AudioTurnDetector:
    """Small server-side energy VAD for the S3's 16 kHz mono PCM stream."""

    def __init__(
        self,
        *,
        threshold: int = 260,
        silence_ms: int = VAD_SILENCE_MS,
        max_turn_bytes: int = MAX_TURN_BYTES,
    ) -> None:
        self.threshold = max(1, threshold)
        self.silence_ms = silence_ms
        self.max_turn_bytes = max_turn_bytes
        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_size = 0
        self._buffer = bytearray()
        self._voice_ms = 0.0
        self._silence_ms = 0.0

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_size = 0
        self._buffer.clear()
        self._voice_ms = 0.0
        self._silence_ms = 0.0

    @staticmethod
    def _duration_ms(chunk: bytes) -> float:
        return (len(chunk) // 2) * 1000.0 / 16_000

    @staticmethod
    def _rms(chunk: bytes) -> float:
        sample_count = len(chunk) // 2
        if sample_count == 0:
            return 0.0
        samples = struct.unpack(f"<{sample_count}h", chunk)
        return math.sqrt(sum(sample * sample for sample in samples) / sample_count)

    def feed(self, chunk: bytes) -> bytes | None:
        if not chunk or len(chunk) % 2:
            raise ValueError("Audio chunks must contain complete 16-bit samples.")

        duration = self._duration_ms(chunk)
        voiced = self._rms(chunk) >= self.threshold
        if not self._buffer:
            if not voiced:
                self._pre_roll.append(chunk)
                self._pre_roll_size += len(chunk)
                while self._pre_roll_size > PRE_ROLL_BYTES and self._pre_roll:
                    self._pre_roll_size -= len(self._pre_roll.popleft())
                return None
            self._buffer.extend(b"".join(self._pre_roll))
            self._buffer.extend(chunk)
            self._pre_roll.clear()
            self._pre_roll_size = 0
            self._voice_ms = duration
            self._silence_ms = 0.0
        else:
            self._buffer.extend(chunk)
            if voiced:
                self._voice_ms += duration
                self._silence_ms = 0.0
            else:
                self._silence_ms += duration

        if len(self._buffer) >= self.max_turn_bytes:
            return self._finish()
        if self._silence_ms >= self.silence_ms:
            if self._voice_ms >= MIN_VOICE_MS:
                return self._finish()
            self.reset()
        return None

    def _finish(self) -> bytes:
        result = bytes(self._buffer[: self.max_turn_bytes])
        self.reset()
        return result


class CloudflareAzureVoiceProvider:
    """Turn-based bilingual voice: Cloudflare ASR/LLM and Azure F0 TTS."""

    provider_id = "cloudflare_azure"

    def __init__(
        self,
        *,
        config=settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.transport = transport

    async def connect(self, *, system_instruction: str):
        if not voice_provider_configured(self.config):
            raise RuntimeError("Bilingual voice provider configuration is incomplete.")
        return CloudflareAzureVoiceSession(
            provider=self,
            system_instruction=system_instruction,
            client=httpx.AsyncClient(
                timeout=httpx.Timeout(25.0),
                transport=self.transport,
            ),
        )

    @property
    def cloudflare_api_url(self) -> str:
        account = self.config.live_voice_cloudflare_account_id.strip()
        return f"https://api.cloudflare.com/client/v4/accounts/{account}"

    @property
    def cloudflare_headers(self) -> dict[str, str]:
        token = self.config.live_voice_cloudflare_api_token.get_secret_value()
        return {"Authorization": f"Bearer {token}"}

    async def transcribe(self, client: httpx.AsyncClient, pcm16: bytes) -> str:
        wav_audio = pcm_to_wav(pcm16)
        payload = {
            "audio": list(wav_audio),
            "task": "transcribe",
        }
        try:
            response = await client.post(
                f"{self.cloudflare_api_url}/ai/run/{CLOUDFLARE_WHISPER_MODEL}",
                headers=self.cloudflare_headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderRequestError("Speech recognition timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderRequestError(
                f"Speech recognition returned HTTP {exc.response.status_code}."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderRequestError("Could not contact the speech service.") from exc

        result = data.get("result", {}) if isinstance(data, dict) else {}
        text = result.get("text") or result.get("transcription") or ""
        if not isinstance(text, str):
            raise ProviderRequestError("Speech recognition returned an invalid transcript.")
        return text.strip()

    async def answer(
        self,
        client: httpx.AsyncClient,
        *,
        system_instruction: str,
        transcript: str,
    ) -> str:
        language_rule = (
            " Reply in the student's language. For Nepali, use Devanagari even if "
            "the student spoke or wrote romanized Nepali."
            if azure_tts_configured(self.config)
            # The Cloudflare voice can only pronounce English.
            else " Always reply in simple English, even if the student spoke Nepali."
        )
        system = (
            system_instruction
            + language_rule
            + " Keep the spoken answer short, clear, age-appropriate, and to at "
            "most three sentences."
        )
        payload = {
            "model": self.config.live_voice_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": transcript},
            ],
            "max_tokens": 220,
        }
        try:
            response = await client.post(
                f"{self.cloudflare_api_url}/ai/v1/chat/completions",
                headers=self.cloudflare_headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise ProviderRequestError("The learning assistant timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderRequestError(
                f"The learning assistant returned HTTP {exc.response.status_code}."
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderRequestError("Could not contact the learning assistant.") from exc

        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderRequestError("The learning assistant returned an invalid answer.") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise ProviderRequestError("The learning assistant returned an empty answer.")
        return answer.strip()[:900]

    async def synthesize(
        self,
        client: httpx.AsyncClient,
        text: str,
    ) -> bytes:
        if not azure_tts_configured(self.config):
            return await self.synthesize_cloudflare(client, text)
        locale, voice = response_locale(text)
        region = self.config.live_voice_azure_speech_region.strip()
        key = self.config.live_voice_azure_speech_key.get_secret_value()
        ssml = (
            f"<speak version='1.0' xml:lang='{locale}'>"
            f"<voice name='{voice}'>{escape(text)}</voice></speak>"
        )
        try:
            response = await client.post(
                f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
                headers={
                    "Ocp-Apim-Subscription-Key": key,
                    "Content-Type": "application/ssml+xml",
                    "X-Microsoft-OutputFormat": "raw-24khz-16bit-mono-pcm",
                },
                content=ssml.encode("utf-8"),
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderRequestError("Speech synthesis timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderRequestError(
                f"Speech synthesis returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError("Could not contact the speech service.") from exc

        audio = response.content
        if not audio or len(audio) % 2 or len(audio) > MAX_TTS_BYTES:
            raise ProviderRequestError("Speech synthesis returned invalid or oversized audio.")
        return audio

    async def synthesize_cloudflare(self, client: httpx.AsyncClient, text: str) -> bytes:
        # Same raw 24 kHz 16-bit mono PCM the S3 already plays from Azure.
        payload = {
            "text": text,
            "speaker": "asteria",
            "encoding": "linear16",
            "container": "none",
            "sample_rate": 24_000,
        }
        try:
            response = await client.post(
                f"{self.cloudflare_api_url}/ai/run/{CLOUDFLARE_TTS_MODEL}",
                headers=self.cloudflare_headers,
                json=payload,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderRequestError("Speech synthesis timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderRequestError(
                f"Speech synthesis returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderRequestError("Could not contact the speech service.") from exc

        if response.headers.get("content-type", "").startswith("application/json"):
            raise ProviderRequestError("Speech synthesis returned no audio.")
        audio = response.content
        if not audio or len(audio) % 2 or len(audio) > MAX_TTS_BYTES:
            raise ProviderRequestError("Speech synthesis returned invalid or oversized audio.")
        return audio


class CloudflareAzureVoiceSession:
    def __init__(
        self,
        *,
        provider: CloudflareAzureVoiceProvider,
        system_instruction: str,
        client: httpx.AsyncClient,
    ) -> None:
        self.provider = provider
        self.system_instruction = system_instruction
        self.client = client
        self.events: asyncio.Queue[VoiceEvent | None] = asyncio.Queue(maxsize=192)
        self.detector = AudioTurnDetector(
            threshold=provider.config.live_voice_vad_threshold
        )
        self.max_turns = max(1, provider.config.live_voice_max_turns_per_session)
        self.turn_count = 0
        self.busy = False
        self.closed = False
        self.ignore_audio_until = 0.0
        self.processing_task: asyncio.Task | None = None

    async def send_audio(self, pcm16_16khz: bytes) -> None:
        if self.closed or self.busy or time.monotonic() < self.ignore_audio_until:
            return
        turn_audio = self.detector.feed(pcm16_16khz)
        if turn_audio is None:
            return
        if self.turn_count >= self.max_turns:
            self.closed = True
            await self.events.put({"type": "session_limit_reached"})
            return
        self.busy = True
        self.processing_task = asyncio.create_task(self._process_turn(turn_audio))

    async def _process_turn(self, pcm16_16khz: bytes) -> None:
        audio_started = False
        try:
            await self.events.put({"type": "turn_processing"})
            transcript = await self.provider.transcribe(self.client, pcm16_16khz)
            if not transcript:
                return
            self.turn_count += 1
            await self.events.put({"type": "user_transcript", "text": transcript[:1000]})
            answer = await self.provider.answer(
                self.client,
                system_instruction=self.system_instruction,
                transcript=transcript[:1000],
            )
            await self.events.put({"type": "assistant_text", "text": answer})
            audio = await self.provider.synthesize(self.client, answer)
            await self.events.put({"type": "assistant_audio_start"})
            audio_started = True
            for offset in range(0, len(audio), MAX_AUDIO_EVENT_BYTES):
                chunk = audio[offset : offset + MAX_AUDIO_EVENT_BYTES]
                if len(chunk) % 2:
                    chunk = chunk[:-1]
                if chunk:
                    await self.events.put(chunk)
            await self.events.put({"type": "assistant_audio_end"})
        except asyncio.CancelledError:
            raise
        except ProviderRequestError as exc:
            await self.events.put({"type": "session_error", "message": str(exc)})
            if audio_started:
                await self.events.put({"type": "assistant_audio_end"})
        except Exception:
            await self.events.put({
                "type": "session_error",
                "message": "The voice services are temporarily unavailable.",
            })
            if audio_started:
                await self.events.put({"type": "assistant_audio_end"})
        finally:
            if not audio_started:
                self.busy = False
                self.detector.reset()

    async def receive_events(self):
        while not self.closed or not self.events.empty():
            event = await self.events.get()
            if event is None:
                return
            yield event
            if isinstance(event, dict) and event.get("type") == "assistant_audio_end":
                self.busy = False
                self.detector.reset()
                self.ignore_audio_until = time.monotonic() + POST_PLAYBACK_MUTE_SECONDS
            elif isinstance(event, dict) and event.get("type") == "session_limit_reached":
                return

    async def close(self) -> None:
        if self.closed and self.client.is_closed:
            return
        self.closed = True
        if self.processing_task and not self.processing_task.done():
            self.processing_task.cancel()
            await asyncio.gather(self.processing_task, return_exceptions=True)
        try:
            self.events.put_nowait(None)
        except asyncio.QueueFull:
            pass
        await self.client.aclose()
