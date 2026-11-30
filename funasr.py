# asr_module.py
import pyaudio
import numpy as np
import threading
import queue
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
import config

class FunASRStreamer:

    def __init__(self, on_sentence: callable, on_partial: callable = None):
        self.on_sentence = on_sentence
        self.on_partial = on_partial
        self._audio_queue = queue.Queue()
        self._running = False

        # [0,10,5] 表示每次处理 100ms，往前看 50ms
        self.chunk_size   = [0, 10, 5]
        self.chunk_stride = int(
            config.CHUNK_MS / 1000 * config.WASAPI_SAMPLE_RATE
        )  # 每chunk采样点数

        print("正在加载 FunASR 模型，首次加载较慢...")
        self.model = AutoModel(
            model        = config.ASR_MODEL,
            # vad_model    = config.ASR_VAD_MODEL,
            punc_model   = config.ASR_PUNC_MODEL,
            device       = config.ASR_DEVICE,
            disable_update= True,
        )
        print("FunASR 加载完成 ✅")

    # ── 音频采集线程 ──────────────────────────────────

    def _mic_worker(self):
        import pyaudiowpatch as pyaudio

        pa = pyaudio.PyAudio()

        # 通过输出设备索引 → 自动获取对应的 Loopback 虚拟输入设备
        loopback_dev = pa.get_device_info_by_index(config.LOOPBACK_DEVICE_INDEX)
        
        channels   = loopback_dev["maxInputChannels"]
        samplerate = int(loopback_dev["defaultSampleRate"])
        loop_idx   = loopback_dev["index"]

        print(f"🔊 Loopback 设备：{loopback_dev['name']}")
        print(f"   通道数:{channels}  采样率:{samplerate}Hz  设备索引:{loop_idx}")

        # 正常作为输入设备打开，不需要 as_loopback
        stream = pa.open(
            format             = pyaudio.paInt16,
            channels           = channels,
            rate               = samplerate,
            input              = True,
            input_device_index = loop_idx,   # ← 用 loopback 的索引，不是原输出设备索引
            frames_per_buffer  = self.chunk_stride,
        )

        while self._running:
            raw = stream.read(self.chunk_stride, exception_on_overflow=False)
            pcm = np.frombuffer(raw, dtype=np.int16)

            # 立体声 → 单声道
            if channels == 2:
                pcm = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)

            # 48000Hz -> 16000Hz 极简降采样
            if samplerate == 48000:
                pcm = pcm[::3]  # 直接每3个点取1个，消除所有多余抽象带来的开销
            elif samplerate != 16000:
                print(f"⚠️ 暂不支持的采样率: {samplerate}")
                
            pcm_float = pcm.astype(np.float32) / 32768.0

            if self._audio_queue.full():
                try:
                    self._audio_queue.get_nowait() # 队满时丢弃最老的音频块
                except queue.Empty:
                    pass
            self._audio_queue.put(pcm_float)

        stream.stop_stream()
        stream.close()
        pa.terminate()

    # ── 识别线程 ──────────────────────────────────────

    def _asr_worker(self):
        cache          = {}
        buffer         = []          # 积累当前句子的文字
        silence_frames = 0
        SILENCE_THRESH = 10          # 连续N帧无内容 → 认为句子结束

        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            res = self.model.generate(
                input                   = chunk,
                cache                   = cache,
                is_final                = False,
                chunk_size              = self.chunk_size,
                encoder_chunk_look_back = 4,
                decoder_chunk_look_back = 1,
            )

            text = ""
            if res and res[0].get("text"):
                text = rich_transcription_postprocess(res[0]["text"])

            if text.strip():
                buffer.append(text.strip())
                silence_frames = 0
                if self.on_partial:
                    self.on_partial("".join(buffer))
            else:
                silence_frames += 1

            # 静音超过阈值 → 句子结束，推送回调
            if silence_frames >= SILENCE_THRESH and buffer:
                # (可选) 发送空数据强制模型吐出最后憋住的字
                final_res = self.model.generate(
                    input=np.zeros(1600, dtype=np.float32), # 补充一小段静音
                    cache=cache, 
                    is_final=True, 
                    chunk_size=self.chunk_size
                )
                if final_res and final_res[0].get("text"):
                    buffer.append(rich_transcription_postprocess(final_res[0]["text"]))

                sentence = "".join(buffer)
                if len(sentence) >= config.MIN_TRIGGER_LEN:
                    self.on_sentence(sentence)
                
                buffer         = []
                silence_frames = 0
                cache          = {}

    # ── 公开接口 ──────────────────────────────────────

    def start(self):
        self._running = True
        threading.Thread(target=self._mic_worker,  daemon=True).start()
        threading.Thread(target=self._asr_worker,  daemon=True).start()
        print("🎙️  录音已开始")

    def stop(self):
        self._running = False
        print("🔇  录音已停止")