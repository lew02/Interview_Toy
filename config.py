# config.py
import os

# ── ASR ──────────────────────────────────────────────
ASR_MODEL       = "paraformer-zh-streaming"   # 流式中文识别
# ASR_VAD_MODEL   = "fsmn-vad"                  # 语音活动检测
ASR_PUNC_MODEL  = "ct-punc"                   # 标点恢复
ASR_DEVICE      = "cuda"
SAMPLE_RATE     = 16000
CHUNK_MS        = 100          # 每次送入ASR的音频长度(ms)
# CHUNK_STRIDE_MS = 10           # 帧步长
LOOPBACK_DEVICE_INDEX = 9      # 数字输出 (High Definition Audio Device)
SAMPLE_RATE           = 16000         # FunASR的标准输入
WASAPI_SAMPLE_RATE    = 48000

# ── LLM ──────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "qwen2.5:14b-instruct-q4_K_M"
LLM_MAX_TOKENS  = 1200          # 提示词不需要太长

# ── RAG ──────────────────────────────────────────────
EMBED_MODEL     = "BAAI/bge-m3"
CHROMA_PATH     = "./chroma_db"
COLLECTION_NAME = "interview_kb"
KB_DIR          = "./knowledge_base"
TOP_K           = 3            # 召回文档数

# ── 流程控制 ──────────────────────────────────────────
# 触发LLM词数
MIN_TRIGGER_LEN = 5