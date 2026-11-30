# asr.py - sherpa-onnx 版本
import sherpa_onnx
import pyaudiowpatch as pyaudio
import numpy as np
import threading
import queue
import config

MODEL_DIR = "./sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en"
VAD_MODEL = "./silero_vad.onnx"

class ASRStreamer:
    def __init__(self, on_sentence: callable, on_partial: callable = None):
        self.on_sentence = on_sentence
        self.on_partial  = on_partial
        self._audio_queue = queue.Queue(maxsize=50)
        self._running = False

        # ── 初始化流式 ASR ────────────────────────────
        print("正在加载 sherpa-onnx 流式 paraformer...")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
            encoder = f"{MODEL_DIR}/encoder.onnx",
            decoder = f"{MODEL_DIR}/decoder.onnx",
            tokens  = f"{MODEL_DIR}/tokens.txt",
            num_threads       = 4,
            sample_rate       = 16000,
            feature_dim       = 80,
            decoding_method   = "greedy_search",
            provider          = "cpu",
        )

        # ── 初始化 silero VAD ─────────────────────────
        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model   = VAD_MODEL
        vad_config.silero_vad.threshold        = 0.35
        vad_config.silero_vad.min_silence_duration = 0.6  # 判断句子结束
        # vad_config.silero_vad.speech_pad_s     = 0.1
        vad_config.silero_vad.window_size          = 512   # 未设置会导致底层无法正确提取切片
        vad_config.silero_vad.min_speech_duration  = 0.2  # 过滤小于 0.25 秒的瞬间杂音触发
        vad_config.sample_rate = 16000
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=30)

        print("sherpa-onnx 加载完成 ✅")

    def _mic_worker(self):
        pa = pyaudio.PyAudio()
        loopback_dev = pa.get_device_info_by_index(config.LOOPBACK_DEVICE_INDEX)
        channels   = loopback_dev["maxInputChannels"]
        samplerate = int(loopback_dev["defaultSampleRate"])
        chunk_stride = int(config.CHUNK_MS / 1000 * samplerate)

        stream = pa.open(
            format=pyaudio.paInt16, channels=channels, rate=samplerate,
            input=True, input_device_index=loopback_dev["index"],
            frames_per_buffer=chunk_stride,
        )

        while self._running:
            raw = stream.read(chunk_stride, exception_on_overflow=False)
            pcm = np.frombuffer(raw, dtype=np.int16)
            if channels == 2:
                pcm = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)
            if samplerate == 48000:
                pcm = pcm[::3]

            pcm_float = np.ascontiguousarray(pcm.astype(np.float32) / 32768.0)
            if not self._audio_queue.full():
                self._audio_queue.put(pcm_float)

        stream.stop_stream(); stream.close(); pa.terminate()

    def _asr_worker(self):
        stream = self.recognizer.create_stream()
        vad_buffer = np.array([], dtype=np.float32)
        
        sentence_max_volume = 0.0  
        VOLUME_GATE = 0.01  # 阈值：低于 0.01 的细微杂音将被视作绝对静音

        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            chunk = np.ascontiguousarray(chunk, dtype=np.float32)
            volume = np.max(np.abs(chunk))

            if volume >= VOLUME_GATE:
                bar = "█" * min(int(volume * 100), 50)
                print(f"🔊 音量: {volume:.4f} {bar}")

            # 记录本句话经历过的最大音量
            sentence_max_volume = max(sentence_max_volume, volume)

            # ── 轨道一：直接把声音实时喂给 ASR ──
            stream.accept_waveform(16000, chunk)
            
            while self.recognizer.is_ready(stream):
                self.recognizer.decode_stream(stream)
                partial = self.recognizer.get_result(stream)
                if partial:
                    print(f" [中间结果] {partial}", end="\r", flush=True)
                    if self.on_partial:
                        self.on_partial(partial)

            # ── 轨道二：仅将 VAD 作为断句触发器 ──
            vad_buffer = np.concatenate((vad_buffer, chunk))
            is_sentence_end = False
            
            while len(vad_buffer) >= 512:
                vad_chunk = vad_buffer[:512]
                vad_buffer = vad_buffer[512:]
                self.vad.accept_waveform(vad_chunk)
                
                while not self.vad.empty():
                    self.vad.pop()
                    is_sentence_end = True 

            # ── 结算机制 ──
            if is_sentence_end:
                # 有效性校验。只有这句话的最大音量达标，才去 ASR 提取文字
                if sentence_max_volume >= VOLUME_GATE:
                    stream.accept_waveform(16000, np.zeros(int(0.6 * 16000), dtype=np.float32))
                    stream.input_finished()
                    
                    while self.recognizer.is_ready(stream):
                        self.recognizer.decode_stream(stream)
                        
                    result = self.recognizer.get_result(stream).strip()

                    if result:
                        print(f"\n [最终结果] {result}\n")
                        if len(result) >= config.MIN_TRIGGER_LEN:
                            self.on_sentence(result)
                
                # 🔧 新增 4：结算完毕，立刻重建流迎接下一句话，并重置音量记录
                stream = self.recognizer.create_stream()
                sentence_max_volume = 0.0

    def start(self):
        self._running = True
        threading.Thread(target=self._mic_worker, daemon=True).start()
        threading.Thread(target=self._asr_worker, daemon=True).start()
        print("🎙️  录音已开始")

    def stop(self):
        self._running = False
        print("🔇  录音已停止")