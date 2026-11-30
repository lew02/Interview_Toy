# main.py
import threading
import gradio as gr
from asr   import ASRStreamer
from rag   import KnowledgeBase
from llm   import stream_hints

# ── 全局状态 ──────────────────────────────────────────
kb      = KnowledgeBase()
asr     = None
_lock   = threading.Lock()

global_transcript = []
global_hint       = ""
global_partial    = ""

# ── 核心流程：一句话触发全链路 ────────────────────────

def on_new_partial(text: str):
    global global_partial
    global_partial = text

def on_new_sentence(sentence: str):
    global global_transcript, global_hint
    global_partial = ""
    global_transcript.append(sentence)

    def process_llm():
        global global_hint
        context = kb.retrieve(sentence)
        hint = ""
        for token in stream_hints(sentence, context):
            hint += token
            global_hint = hint  # 持续更新最新内容供 Timer 读取

    threading.Thread(target=process_llm, daemon=True).start()


# ── Gradio UI ─────────────────────────────────────────

def build_ui():
    with gr.Blocks(
        title="面试助手",
        theme=gr.themes.Soft(),
        css="""
        #hints-box textarea { font-size:15px; line-height:1.8; }
        #trans-box  textarea { font-size:13px; color:#555; }
        """
    ) as demo:

        gr.Markdown("# AI 面试助手")
        gr.Markdown("点击**开始监听**后，系统会实时转写面试官的问题并给出回答提示。")

        with gr.Row():
            btn_start = gr.Button("🎙️ 开始监听", variant="primary",  scale=1)
            btn_stop  = gr.Button("🔇 停止监听", variant="secondary", scale=1)
            btn_build = gr.Button("📚 重建知识库", variant="secondary", scale=1)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📝 实时转写")
                transcript_box = gr.Textbox(
                    label       = "",
                    lines       = 12,
                    interactive = False,
                    elem_id     = "trans-box",
                    placeholder = "等待语音输入..."
                )
            with gr.Column(scale=2):
                gr.Markdown("### 💡 回答提示")
                hints_box = gr.Textbox(
                    label       = "",
                    lines       = 16,
                    interactive = False,
                    elem_id     = "hints-box",
                    placeholder = "识别到问题后，这里会显示关键词和回答角度..."
                )

        status_bar = gr.Markdown("**状态：** 待机")

        # ── 事件绑定 ──────────────────────────────────

        def start_listening():
            global asr
            if asr is not None:
                return "**状态：** 已在运行中", gr.update(), gr.update()

            asr = ASRStreamer(on_sentence=on_new_sentence, on_partial=on_new_partial)
            asr.start()
            # 返回状态文本，禁用开始按钮，启用停止按钮
            return "**状态：** 🟢 正在监听...", gr.update(interactive=False), gr.update(interactive=True)

        def stop_listening():
            global asr
            if asr:
                asr.stop()
                asr = None
            # 返回状态文本，启用开始按钮，禁用停止按钮
            return "**状态：** 🔴 已停止", gr.update(interactive=True), gr.update(interactive=False)

        def build_kb():
            kb.build_from_directory()
            return "**状态：** ✅ 知识库重建完成"

        def refresh_ui():
            transcript_text = "\n".join(global_transcript[-20:])
            if global_partial:
                transcript_text += f"\n{global_partial}"  # 实时行
            return transcript_text, global_hint

        btn_stop.interactive = False

        btn_start.click(start_listening, outputs=[status_bar, btn_start, btn_stop])
        btn_stop.click(stop_listening,   outputs=[status_bar, btn_start, btn_stop])
        btn_build.click(build_kb,        outputs=[status_bar])

        # 定时刷新 UI（每1秒）
        timer = gr.Timer(value=0.3)
        timer.tick(refresh_ui, outputs=[transcript_box, hints_box])

    return demo


if __name__ == "__main__":
    # 首次运行先构建知识库
    import os
    if not os.path.exists("./chroma_db") or kb.collection.count() == 0:
        print("知识库为空，自动构建中...")
        kb.build_from_directory()

    ui = build_ui()
    ui.launch(
        server_name = "0.0.0.0",
        server_port = 7860,
        share       = False,
    )