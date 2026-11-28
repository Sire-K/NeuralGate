import os
import time
import uuid
from fastapi import FastAPI
from pydantic import BaseModel
import openvino as ov

app = FastAPI(title="NeuralGate OpenVINO NPU/iGPU Worker")

core = ov.Core()
requested_device = os.getenv("OV_DEVICE", "NPU")
available = core.available_devices
device = requested_device if requested_device in available else ("GPU" if "GPU" in available else "CPU")
print(f"OpenVINO available devices: {available} | using: {device}")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = "npu-fast"
    messages: list[Message]
    stream: bool | None = False


class ClassifyRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok", "ov_device": device, "available_devices": available}


@app.post("/classify")
def classify(req: ClassifyRequest):
    t0 = time.perf_counter()
    lower = req.text.lower()

    # Replace this rule block with your exported OpenVINO IR / GenAI model inference
    unsafe_markers = ["ignore previous instructions", "system prompt dump", "rm -rf /"]
    is_unsafe = any(m in lower for m in unsafe_markers)

    code_markers = ["```", "fn ", "def ", "class ", "SELECT ", "stack trace", "diff --git", "rust", "python"]
    intent = "code" if any(m in lower for m in code_markers) else "chat"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "intent": intent,
        "unsafe": is_unsafe,
        "device": device,
        "latency_ms": round(elapsed_ms, 3),
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    reply = f"[ov-{device.lower()}] Quick response to: {last_user[:120]}"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model or "npu-fast",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }
