from dotenv import load_dotenv
load_dotenv() # load .env before everything else
from telemetry import init_telemetry
init_telemetry() # initialize before Flask or any Azure SDK imports

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, List

import azure.cognitiveservices.speech as speechsdk
from fastapi import FastAPI, File, HTTPException, UploadFile, Response
from fastapi.responses import FileResponse

from pydantic import BaseModel
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.ai.textanalytics import TextAnalyticsClient

import re
import base64
import threading
import subprocess
import time
from opentelemetry import metrics, trace
import statistics

import uuid
from datetime import datetime, timezone
from azure.cosmos import CosmosClient 
from azure.cosmos import exceptions as cosmos_exceptions

from azure.storage.blob import BlobServiceClient, ContentSettings
from azure.core.exceptions import ResourceExistsError



app = FastAPI(title="Azure Speech Semester Project")

# Initialize the Azure Cosmos DB Client
COSMOS_ENDPOINT = os.getenv("AZURE_COSMOS_ENDPOINT")
COSMOS_KEY = os.getenv("AZURE_COSMOS_KEY")
COSMOS_DB_NAME = os.getenv("AZURE_COSMOS_DATABASE", "SpeechProjectDB")
COSMOS_CONTAINER_NAME = os.getenv("AZURE_COSMOS_CONTAINER", "Reports")

if not COSMOS_ENDPOINT or not COSMOS_KEY:
    raise RuntimeError("Missing AZURE_COSMOS_ENDPOINT or AZURE_COSMOS_KEY environment variables.")

cosmos_client = CosmosClient(COSMOS_ENDPOINT, credential=COSMOS_KEY)
cosmos_database = cosmos_client.get_database_client(COSMOS_DB_NAME)
cosmos_container = cosmos_database.get_container_client(COSMOS_CONTAINER_NAME)


# Initialize the Azure Blob Storage Client
STORAGE_CONNECTION_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
STORAGE_CONTAINER_NAME = os.getenv("AZURE_STORAGE_CONTAINER", "tts-audio")

if not STORAGE_CONNECTION_STRING:
    raise RuntimeError("Missing AZURE_STORAGE_CONNECTION_STRING environment variable.")

blob_service_client = BlobServiceClient.from_connection_string(STORAGE_CONNECTION_STRING)
blob_container_client = blob_service_client.get_container_client(STORAGE_CONTAINER_NAME)

# Ensure the container exists on startup
try:
    blob_container_client.create_container(public_access="blob")
except ResourceExistsError:
    pass

"""
frontend
"""

@app.get("/")
async def serve_frontend():
    return FileResponse("index.html")

"""
pipeline phase 1
"""

MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".mp3", ".webm", ".mp4", ".m4a", ".ogg", ".wav"}
ALLOWED_CONTENT_TYPES = {
    # .mp3
    "audio/mpeg",
    "audio/mp3",
    # .webm
    "audio/webm",
    # .mp4
    "audio/mp4",
    # .m4a
    "audio/x-m4a",
    "audio/m4a",
    # .ogg
    "audio/ogg",
     # .wav
    "audio/wav",
    "audio/x-wav",
    "audio/wave"
}


def _build_audio_config(file_path: str, ext: str) -> speechsdk.audio.AudioConfig:
    print("building audio config")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg binary not found on PATH. Install ffmpeg (e.g., `apt install ffmpeg` or `brew install ffmpeg`)."
        )

    cmd = [
        ffmpeg_bin,
        "-loglevel", "error",
        "-i", file_path,
        "-vn",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print("FFmpeg audio decode failed")
        raise RuntimeError(f"FFmpeg decode failed: {e.stderr.decode(errors='replace')}") from e

    pcm_bytes = result.stdout
    if not pcm_bytes:
        print("decoded audio file is empty")
        raise ValueError(f"Decoded audio is empty (0 bytes) for file: {file_path}")

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=16000, bits_per_sample=16, channels=1
    )
    push_stream = speechsdk.audio.PushAudioInputStream(
        stream_format=stream_format
    )
    push_stream.write(pcm_bytes)
    push_stream.close()

    audio_config = speechsdk.audio.AudioConfig(stream=push_stream)
    # Attach stream to audio_config to prevent premature garbage collection
    audio_config._push_stream = push_stream
    return audio_config


def _run_continuous_recognition(file_path: str, ext: str) -> Dict[str, Any]:
    #Runs Azure continuous speech recognition synchronously inside a worker thread.
    speech_key = os.getenv("AZURE_SPEECH_KEY")
    speech_region = os.getenv("AZURE_SPEECH_REGION")

    if not speech_key or not speech_region:
        raise RuntimeError("AZURE_SPEECH_KEY and AZURE_SPEECH_REGION must be set.")

    speech_config = speechsdk.SpeechConfig(
        subscription=speech_key, region=speech_region
    )

    # Request Detailed JSON output to capture word-level confidence scores
    speech_config.output_format = speechsdk.OutputFormat.Detailed

    # Configure candidate languages (up to 4 allowed in continuous recognition)
    auto_detect_config = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(
        languages=["en-US", "es-ES", "fr-FR", "de-DE"]
    )

    audio_config = _build_audio_config(file_path, ext)

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        auto_detect_source_language_config=auto_detect_config,
        audio_config=audio_config,
    )

    transcript_segments: List[str] = []
    words_with_confidence: List[Dict[str, Any]] = []
    detected_language: str = "unknown"
    total_speech_ticks: int = 0
    segment_confidences: List[float] = []
    error_message: str | None = None

    # Use an asyncio/threading event to block until the audio stream finishes

    done_event = threading.Event()

    def on_recognized(evt: speechsdk.SpeechRecognitionEventArgs) -> None:
        nonlocal detected_language, total_speech_ticks, segment_confidences
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            transcript_segments.append(evt.result.text)

            # Extract detected language
            auto_detect_result = speechsdk.AutoDetectSourceLanguageResult(evt.result)
            if auto_detect_result.language:
                detected_language = auto_detect_result.language

            # Track duration in 100-nanosecond ticks
            total_speech_ticks += evt.result.duration

            # Parse detailed JSON payload for per-word confidence scores
            raw_json = evt.result.properties.get(
                speechsdk.PropertyId.SpeechServiceResponse_JsonResult
            )
            if raw_json:
                try:
                    detailed = json.loads(raw_json)
                    nbest = detailed.get("NBest", [])
                    if nbest:
                        top_result = nbest[0]
                        if "Confidence" in top_result:
                            segment_confidences.append(float(top_result["Confidence"]))
                    if nbest and isinstance(nbest[0].get("Words"), list):
                        for w in nbest[0]["Words"]:
                            words_with_confidence.append(
                                {
                                    "word": w.get("Word"),
                                    "confidence": w.get("Confidence"),
                                    "offset": w.get("Offset"),
                                    "duration": w.get("Duration"),
                                }
                            )
                except json.JSONDecodeError:
                    pass

    def on_canceled(evt: speechsdk.SpeechRecognitionCanceledEventArgs) -> None:
        nonlocal error_message
        if evt.reason == speechsdk.CancellationReason.Error:
            error_message = (
                f"Azure Speech Error ({evt.error_code}): {evt.error_details}"
            )
        done_event.set()

    def on_session_stopped(evt: speechsdk.SessionEventArgs) -> None:
        done_event.set()

    # Connect event handlers
    recognizer.recognized.connect(on_recognized)
    recognizer.canceled.connect(on_canceled)
    recognizer.session_stopped.connect(on_session_stopped)

    # Start continuous recognition asynchronously
    recognizer.start_continuous_recognition_async().get()

    # Wait until session_stopped or canceled fires
    done_event.wait()

    # Stop recognition cleanly
    recognizer.stop_continuous_recognition_async().get()

    if error_message:
        raise RuntimeError(error_message)
    
    # Convert ticks to seconds (uses total spoken audio; swap to max_end_ticks for span up to last word)
    # 10_000_000 ticks per second
    duration_seconds = round(total_speech_ticks / 10_000_000, 2)

    # Calculate overall confidence (average of segment confidences)
    overall_confidence = (
        round(sum(segment_confidences) / len(segment_confidences), 4)
        if segment_confidences
        else 0.0
    )

    return {
        "transcript": " ".join(transcript_segments).strip(),
        "duration_seconds": duration_seconds,
        "confidence": overall_confidence,
        "language": detected_language,
        "words": words_with_confidence,
    }




@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)) -> Dict[str, Any]: #-> JSONResponse:
    # 1. Validate file extension & MIME type
    print("beginning transcribe endpoint")
    filename = audio.filename or ""
    ext = Path(filename).suffix.lower()
    raw_content_type = (audio.content_type or "").split(";")[0].strip().lower()

    print("testing logs")

    if ext not in ALLOWED_EXTENSIONS and raw_content_type not in ALLOWED_CONTENT_TYPES:
        print("invalid ext:", ext, "content type", audio.content_type)
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Only WAV and MP3 files are supported.",
        )

    temp_file_path: str | None = None

    try:
        # 2. Save upload temporarily to disk while enforcing the 25 MB limit
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            temp_file_path = tmp.name
            bytes_written = 0

            while chunk := await audio.read(1024 * 1024):  # Read in 1 MB chunks
                bytes_written += len(chunk)
                if bytes_written > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the maximum allowed size of 25 MB.",
                    )
                tmp.write(chunk)

        # 3. Offload blocking Azure SDK event loop to a background thread
        result = await asyncio.to_thread(_run_continuous_recognition, temp_file_path, ext)
        return result

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        # 4. Always delete the temporary file when finished
        await audio.close()
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except OSError as cleanup_err:
                print(f"Warning: Failed to remove temp file {temp_file_path}: {cleanup_err}")



"""
pipeline phase 2
"""

# Initialize the Azure Text Analytics Client
endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT")
key = os.getenv("AZURE_LANGUAGE_KEY")

if not endpoint or not key:
    raise RuntimeError("Missing AZURE_LANGUAGE_ENDPOINT or AZURE_LANGUAGE_KEY environment variables.")

client = TextAnalyticsClient(endpoint=endpoint, credential=AzureKeyCredential(key))

class TranscriptRequest(BaseModel):
    transcript: str

@app.post("/analyze")
async def analyze(payload: TranscriptRequest) -> Dict[str, Any]:
    print("starting analyze endpoint")
    if not payload.transcript.strip():
        #TODO handle this more gracefully
        print("transcription empty")
        raise HTTPException(status_code=400, detail="The 'transcript' field cannot be empty.")

    documents = [payload.transcript]

    # 1. Key Phrase Extraction
    kp_response = client.extract_key_phrases(documents=documents)[0]
    if kp_response.is_error:
        raise HTTPException(status_code=500, detail=f"Key Phrase Error: {kp_response.error.message}")
    key_phrases = kp_response.key_phrases

    # 2. Named Entity Recognition (NER)
    ner_response = client.recognize_entities(documents=documents)[0]
    if ner_response.is_error:
        raise HTTPException(status_code=500, detail=f"NER Error: {ner_response.error.message}")
    entities = [
        {
            "text": entity.text,
            "category": entity.category,
            "subcategory": entity.subcategory,
            "confidence_score": entity.confidence_score
        }
        for entity in ner_response.entities
    ]

    # 3. Sentiment Analysis
    sentiment_response = client.analyze_sentiment(documents=documents)[0]
    if sentiment_response.is_error:
        raise HTTPException(status_code=500, detail=f"Sentiment Error: {sentiment_response.error.message}")
    sentiment = {
        "overall": sentiment_response.sentiment,
        "confidence_scores": {
            "positive": sentiment_response.confidence_scores.positive,
            "neutral": sentiment_response.confidence_scores.neutral,
            "negative": sentiment_response.confidence_scores.negative,
        }
    }

    # 4. Linked Entities (Graceful fallback for post-Sept 2025 resources)
    linked_entities_result: Dict[str, Any] = {
        "status": "supported",
        "entities": [],
        "note": None
    }

    try:
        link_response = client.recognize_linked_entities(documents=documents)[0]
        if link_response.is_error:
            linked_entities_result["status"] = "skipped"
            linked_entities_result["note"] = (
                f"Entity Linking skipped: {link_response.error.message} "
                "(Note: Microsoft stopped onboarding new resources to Entity Linking in Sept 2025)."
            )
        else:
            linked_entities_result["entities"] = [
                {
                    "name": entity.name,
                    "url": entity.url,
                    "data_source": entity.data_source,
                    "matches": [
                        {"text": m.text, "confidence_score": m.confidence_score}
                        for m in entity.matches
                    ]
                }
                for entity in link_response.entities
            ]
    except HttpResponseError as e:
        linked_entities_result["status"] = "skipped"
        linked_entities_result["note"] = (
            f"Entity Linking rejected by Azure resource (HTTP {e.status_code}). "
            "New resources created after September 2025 do not have access to this deprecated feature."
        )

    # Return unified JSON structure for frontend panels
    return {
        "key_topics": key_phrases,
        "named_entities": entities,
        "sentiment": sentiment,
        "linked_entities": linked_entities_result
    }

"""
pipeline - process
"""

# Get the meter — do this once at module level, outside any function
meter = metrics.get_meter("memo-analyzer")
# Create metric instruments — also at module level
stt_confidence_gauge = meter.create_gauge("stt_confidence")
stt_duration_gauge = meter.create_gauge("stt_duration_seconds")
stt_word_count_gauge = meter.create_gauge("stt_word_count")
entity_count_gauge = meter.create_gauge("language_entity_count")
keyphrase_count_gauge = meter.create_gauge("language_keyphrase_count")
sentiment_gauge = meter.create_gauge("language_sentiment")
tts_char_count_gauge = meter.create_gauge("tts_char_count")
stage_stt_hist = meter.create_histogram("stage_stt_ms")
stage_language_hist = meter.create_histogram("stage_language_ms")
stage_tts_hist = meter.create_histogram("stage_tts_ms")
stage_db_hist = meter.create_histogram("stage_db_ms")

tracer = trace.get_tracer("memo-analyzer")

def emit_pipeline_metrics(stt_result, language_result, tts_result, stage_timings, audio_format):
    #Call this at the end of /process after all three stages complete.
    attrs = {"audio_format": audio_format, "language": stt_result["language"]}
    # STT metrics
    stt_confidence_gauge.set(stt_result["confidence"], attrs)
    stt_duration_gauge.set(stt_result["duration_seconds"], attrs)
    stt_word_count_gauge.set(len(stt_result["transcript"].split()), attrs)
    # Language metrics
    entity_count_gauge.set(len(language_result["named_entities"]), attrs)
    keyphrase_count_gauge.set(len(language_result["key_topics"]), attrs)
    sentiment_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    overall_sentiment = language_result["sentiment"].get("overall", "neutral")
    sentiment_gauge.set(sentiment_map.get(overall_sentiment, 0.0), attrs)
    # TTS metrics
    tts_char_count_gauge.set(tts_result["char_count"], attrs)
    # Per-stage latency histograms
    stage_stt_hist.record(stage_timings["stt_ms"], attrs)
    stage_language_hist.record(stage_timings["language_ms"], attrs)
    stage_tts_hist.record(stage_timings["tts_ms"], attrs)

def format_list_naturally(items: list[str]) -> str:
    #Formats a list of strings with proper Oxford commas and 'and'.
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"

def build_tts_summary(lang_result: dict, action_items: list[dict]) -> str:
    #Builds a natural-sounding text-to-speech summary from analysis results.
    parts = []

    # 1. Topics
    topics = [t.strip() for t in lang_result.get("key_topics", []) if t]
    if topics:
        topic_word = "topic" if len(topics) == 1 else "topics"
        parts.append(f"Your memo mentions {len(topics)} key {topic_word}: {format_list_naturally(topics)}.")

    # 2. Tone
    overall_tone = lang_result.get("sentiment", {}).get("overall", "neutral")
    parts.append(f"The overall tone is {overall_tone}.")

    # 3. Action Items (cleaned to ensure single trailing periods)
    tasks = [
        item.get("task", "").strip().rstrip(".") 
        for item in action_items 
        if item.get("task")
    ]
    
    if tasks:
        item_word = "item" if len(tasks) == 1 else "items"
        formatted_tasks = ". ".join(tasks) + "."
        parts.append(f"You have {len(tasks)} action {item_word}: {formatted_tasks}")
    else:
        parts.append("You have no action items.")

    return " ".join(parts)

def emit_pipeline_event(stt_result, lang_result, audio_format, success=True, error_stage=None, error_msg=None):
    span = trace.get_current_span()
    if success:
        span.set_attribute("event.name", "pipeline_completed")
        span.set_attribute("stt.confidence", stt_result["confidence"])
        span.set_attribute("stt.language", stt_result["language"])
        span.set_attribute("entities.count", len(lang_result["named_entities"]))
        span.set_attribute("sentiment", lang_result["sentiment"]["overall"])
        span.set_attribute("audio.format", audio_format)
    else:
        span.set_attribute("event.name", "pipeline_error")
        span.set_attribute("error.stage", error_stage)
        span.set_attribute("error.message", error_msg)
        span.record_exception(Exception(error_msg))

# At module level — in-memory session log
session_log = []

def log_pipeline_call(stt_result, lang_result, timings):
    #Call this at the end of every /process execution.
    session_log.append({
        "confidence": stt_result["confidence"],
        "language": stt_result["language"],
        "entity_count": len(lang_result["named_entities"]),
        "sentiment": lang_result["sentiment"]["overall"],
        "stt_ms": timings["stt_ms"],
        "language_ms": timings["language_ms"],
        "tts_ms": timings["tts_ms"],
    })

@app.get("/telemetry-summary")
async def telemetry_summary() -> Dict[str, Any]:
    if not session_log:
        return {"message": "No calls yet"}
    
    confidences = [e["confidence"] for e in session_log]
    
    return {
        "total_calls": len(session_log),
        "avg_confidence": round(statistics.mean(confidences), 3),
        "min_confidence": round(min(confidences), 3),
        "p95_stt_ms": round(
            sorted([e["stt_ms"] for e in session_log])[int(len(session_log) * 0.95) - 1], 
            1
        ),
        "sentiment_breakdown": {
            s: sum(1 for e in session_log if e["sentiment"] == s) 
            for s in ["positive", "neutral", "negative"]
        },
        "calls": session_log[-10:]  # last 10
    }


@app.post("/process")
async def process(audio: UploadFile = File(...)) -> Dict[str, Any]:
    filename = audio.filename or "recording.webm"
    audio_format = Path(audio.filename or "").suffix.lstrip(".").lower() or "unknown"
    report_id = str(uuid.uuid4())

    with tracer.start_as_current_span("pipeline.process") as root_span:
        root_span.set_attribute("audio.format", audio_format)

        # Stage 1 — Speech-to-Text
        with tracer.start_as_current_span("stage.speech_to_text") as stt_span:
            t0 = time.perf_counter()
            stt_result = await transcribe_audio(audio)
            stt_ms = (time.perf_counter() - t0) * 1000
            stt_span.set_attribute("stt.confidence", stt_result["confidence"])
            stt_span.set_attribute(
                "stt.word_count", len(stt_result["transcript"].split())
            )
            stt_span.set_attribute("duration_ms", stt_ms)

        # Stage 2 — Language Analysis
        with tracer.start_as_current_span("stage.language_analysis") as lang_span:
            t0 = time.perf_counter()
            lang_result = await analyze(TranscriptRequest(transcript=stt_result["transcript"]))
            lang_ms = (time.perf_counter() - t0) * 1000
            lang_span.set_attribute("entity_count", len(lang_result["named_entities"]))
            lang_span.set_attribute("sentiment", lang_result["sentiment"]["overall"])
            lang_span.set_attribute("duration_ms", lang_ms)
        
        #stage 2.5 - extract action items
        action_items = await extract_action_items(stt_result["transcript"], lang_result)

        # Stage 3 — Text-to-Speech & Blob Upload
        with tracer.start_as_current_span("stage.text_to_speech") as tts_span:
            t0 = time.perf_counter()
            summary = build_tts_summary(lang_result, action_items)
            
            # Synthesize MP3 bytes and upload to Azure Blob Storage
            audio_bytes = await asyncio.to_thread(synthesize_text_to_mp3, summary)
            audio_url = await asyncio.to_thread(upload_tts_to_blob, audio_bytes, report_id)
            
            tts_result = {
                "audioUrl": audio_url,
                "blobName": f"{report_id}.mp3",
                "mimeType": "audio/mpeg",
                "char_count": len(summary),
            }
            tts_ms = (time.perf_counter() - t0) * 1000
            tts_span.set_attribute("char_count", len(summary))
            tts_span.set_attribute("duration_ms", tts_ms)

        # Stage 4 — Save Metadata & Blob URL to Cosmos DB
        with tracer.start_as_current_span("stage.cosmos_db_save") as db_span:
            t0 = time.perf_counter()
            try:
                await save_report_to_cosmos(
                    report_id=report_id,
                    filename=filename,
                    stt_result=stt_result,
                    lang_result=lang_result,
                    summary=summary,
                    tts_result=tts_result,
                    action_items=action_items,
                )
            except cosmos_exceptions.CosmosHttpResponseError as db_err:
                db_span.record_exception(db_err)
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to save report to Cosmos DB: {db_err.message}",
                ) from db_err
            
            db_ms = (time.perf_counter() - t0) * 1000
            db_span.set_attribute("cosmos.report_id", report_id)
            db_span.set_attribute("duration_ms", db_ms)
            stage_db_hist.record(db_ms, {"audio_format": audio_format, "language": stt_result["language"]})
       
        # Emit all custom metrics and the completion event
        emit_pipeline_metrics(
            stt_result,
            lang_result,
            tts_result,
            {"stt_ms": stt_ms, "language_ms": lang_ms, "tts_ms": tts_ms},
            audio_format,
        )
        emit_pipeline_event(stt_result, lang_result, audio_format)

        result = {
            "report_id": report_id,
            "pipeline_step_1": stt_result,
            "pipeline_step_2": lang_result,
            "tts_summary": summary,
            "tts": tts_result,
            "action_items": action_items,
        }

        log_pipeline_call(stt_result, lang_result, {"stt_ms": stt_ms, "language_ms": lang_ms, "tts_ms": tts_ms},)

        return result


"""
extract action items
"""

# --- Response Schemas ---
class ActionItem(BaseModel):
    task: str
    assignee: Optional[str] = None
    due_date: Optional[str] = None
    related_topics: List[str] = []
    source_sentence: str

# --- Action Item Extraction Logic ---
ACTION_PATTERNS = re.compile(
    r"\b(need to|needs to|have to|has to|must|should|will|going to|"
    r"follow up|send|email|call|schedule|review|update|create|prepare|"
    r"submit|check|finalize|reach out|set up|complete|finish|share|assign)\b",
    re.IGNORECASE,
)

@app.post("/extract-action-items")
async def extract_action_items( transcript: str, nlp_data: Dict[str, Any] ) -> List[Dict[str, Any]]:
    """
    Combines transcript sentences with Azure AI Language entities & key phrases
    to isolate actionable tasks, assignees, and due dates.
    """
    print("starting action item extraction")
    if not transcript.strip():
        return []

    # Split transcript into sentences
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript) if s.strip()]

    entities = nlp_data.get("named_entities", [])
    key_phrases = nlp_data.get("key_topics", [])

    # Group recognized entities by category
    people = [e["text"] for e in entities if e.get("category") == "Person"]
    dates = [e["text"] for e in entities if e.get("category") == "DateTime"]

    action_items: List[ActionItem] = []

    for sentence in sentences:
        if ACTION_PATTERNS.search(sentence):
            sentence_lower = sentence.lower()

            # Match entities and key phrases appearing within this action sentence
            matched_assignee = next(
                (p for p in people if p.lower() in sentence_lower), None
            )
            matched_due_date = next(
                (d for d in dates if d.lower() in sentence_lower), None
            )
            matched_topics = [
                kp for kp in key_phrases if kp.lower() in sentence_lower
            ]

            action_items.append(
                ActionItem(
                    task=sentence,
                    assignee=matched_assignee,
                    due_date=matched_due_date,
                    related_topics=matched_topics,
                    source_sentence=sentence,
                ).model_dump()
            )

    return action_items

"""
summary speech-to-text
"""

def synthesize_text_to_mp3(text: str, voice_name: str = "en-US-GuyNeural") -> bytes:
    speech_config = speechsdk.SpeechConfig(subscription=os.environ.get("AZURE_SPEECH_KEY"), region=os.environ.get("AZURE_SPEECH_REGION"))
    
    # 1. Set Neural Voice
    speech_config.speech_synthesis_voice_name = voice_name
    
    # 2. Set Output Format to 16kHz 32kbps Mono MP3
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio16Khz32KBitRateMonoMp3
    )

    # audio_config=None keeps the output in memory instead of playing on default hardware
    synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)
    result = synthesizer.speak_text_async(text).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data
    elif result.reason == speechsdk.ResultReason.Canceled:
        cancellation = result.cancellation_details
        raise RuntimeError(f"Synthesis canceled: {cancellation.reason} - {cancellation.error_details}")


# Approach A: Return Base64-encoded audio in a JSON response
@app.post("/api/summary")
def get_summary_json(text: str = "Here is your generated summary."):
    print("tts summary json")
    try:
        audio_bytes = synthesize_text_to_mp3(text)
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
        return {
            "audioBase64": audio_b64,
            "mimeType": "audio/mpeg",
            "char_count": len(text),
        }
    except Exception as e:
        print("tts json error", str(e))
        raise HTTPException(status_code=500, detail=str(e))


# Approach B: Stream binary MP3 directly to an HTML5 <audio> tag
@app.get("/summary-audio")
def get_summary_audio(text: str = "Here is your generated summary."):
    try:
        audio_bytes = synthesize_text_to_mp3(text)
        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

"""
save report to cosmos db
"""
async def save_report_to_cosmos(
    report_id: str,
    filename: str,
    stt_result: Dict[str, Any],
    lang_result: Dict[str, Any],
    summary: str,
    tts_result: Dict[str, Any],
    action_items: List[Dict[str, Any]],
) -> str:
    """Saves the processed pipeline result (with Blob audio URL) in Azure Cosmos DB."""
    topics = lang_result.get("key_topics", [])
    title = f"Memo: {', '.join(topics[:3])}" if topics else f"Audio Report ({filename})"

    document = {
        "id": report_id,
        "title": title,
        "filename": filename,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_step_1": stt_result,
        "pipeline_step_2": lang_result,
        "tts_summary": summary,
        "tts": tts_result,  # Stores audioUrl instead of Base64 audio
        "action_items": action_items,
    }

    cosmos_container.create_item(body=document)
    return report_id

"""
save tts to blob
"""

def upload_tts_to_blob(audio_bytes: bytes, report_id: str) -> str:
    """Uploads synthesized MP3 bytes to Azure Blob Storage and returns the blob URL."""
    blob_name = f"{report_id}.mp3"
    blob_client = blob_container_client.get_blob_client(blob_name)
    
    blob_client.upload_blob(
        audio_bytes,
        overwrite=True,
        content_settings=ContentSettings(content_type="audio/mpeg"),
    )
    return blob_client.url

"""
reports retrieval endpoints
"""

class ReportSummary(BaseModel):
    id: str
    title: str
    created_at: Optional[str] = None
    filename: Optional[str] = None


@app.get("/reports", response_model=List[ReportSummary])
async def list_reports() -> List[Dict[str, Any]]:
    """Returns a list of all saved report IDs and titles, newest first."""
    query = "SELECT c.id, c.title, c.created_at, c.filename FROM c ORDER BY c.created_at DESC"
    
    try:
        items = list(
            cosmos_container.query_items(
                query=query,
                enable_cross_partition_query=True,
            )
        )
        return items
    except cosmos_exceptions.CosmosHttpResponseError as db_err:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch reports from Cosmos DB: {db_err.message}",
        ) from db_err


@app.get("/reports/{report_id}")
async def get_report_by_id(report_id: str) -> Dict[str, Any]:
    """Returns the complete stored report document for a given report ID."""
    try:
        # Since your container's partition key is /id, pass report_id for both item and partition_key
        report = cosmos_container.read_item(
            item=report_id,
            partition_key=report_id,
        )
        return report
    except cosmos_exceptions.CosmosResourceNotFoundError:
        raise HTTPException(
            status_code=404,
            detail=f"Report with id '{report_id}' not found.",
        )
    except cosmos_exceptions.CosmosHttpResponseError as db_err:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve report from Cosmos DB: {db_err.message}",
        ) from db_err
