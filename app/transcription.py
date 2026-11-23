from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .config import Settings
from .domain import CanonicalTranscript, TranscriptSegment


class ASRUnavailableError(RuntimeError):
    pass


class ASRProvider(ABC):
    name: str

    @abstractmethod
    def transcribe(self, audio_path: Path, session_id: str, source: str) -> CanonicalTranscript:
        raise NotImplementedError


def decode_audio_file(audio_path: Path, sampling_rate: int = 16_000):
    """Decode common browser/audio formats without faster-whisper's PyAV wrapper.

    PyAV 19 removed the ``metadata_errors`` keyword currently used by
    faster-whisper 1.2.1. Decoding here also gives every input format the same
    mono, 16 kHz floating-point representation before transcription.
    """
    import av
    import numpy as np

    chunks = []
    with av.open(str(audio_path), mode="r") as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {audio_path.name}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sampling_rate)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


class UnavailableASRProvider(ASRProvider):
    name = "unavailable"

    def transcribe(self, audio_path: Path, session_id: str, source: str) -> CanonicalTranscript:
        raise ASRUnavailableError(
            "Audio transcription is not configured. Install requirements-asr.txt and set "
            "MEDMEMORY_ASR_PROVIDER=faster-whisper. Direct transcript ingestion remains available."
        )


class FasterWhisperASRProvider(ASRProvider):
    name = "faster-whisper"

    def __init__(self, settings: Settings):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ASRUnavailableError(
                "faster-whisper is not installed. Run: pip install -r requirements-asr.txt"
            ) from exc

        self.model_name = settings.whisper_model
        self.model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )

    def transcribe(self, audio_path: Path, session_id: str, source: str) -> CanonicalTranscript:
        audio = decode_audio_file(audio_path)
        raw_segments, info = self.model.transcribe(
            audio,
            vad_filter=True,
            word_timestamps=False,
        )
        segments: list[TranscriptSegment] = []
        for index, segment in enumerate(raw_segments):
            segments.append(
                TranscriptSegment(
                    segment_id=f"seg_{index:04d}",
                    start=float(segment.start),
                    end=float(segment.end),
                    speaker_id="SPEAKER_UNKNOWN",
                    speaker_role="unknown",
                    text=segment.text.strip(),
                    # faster-whisper exposes an average log probability, not a
                    # calibrated confidence probability. Keep this field empty
                    # until a provider supplies a comparable confidence score.
                    asr_confidence=None,
                )
            )

        duration = max((segment.end for segment in segments), default=0.0)
        return CanonicalTranscript(
            session_id=session_id,
            source=source,
            language=getattr(info, "language", "en") or "en",
            duration_seconds=duration,
            segments=segments,
            metadata={"asr_provider": self.name, "model": self.model_name},
        )


def build_asr_provider(settings: Settings) -> ASRProvider:
    if settings.asr_provider == "faster-whisper":
        return FasterWhisperASRProvider(settings)
    return UnavailableASRProvider()
