# llm_module.py
from typing import Generator
import requests
import json
import config

SYSTEM_PROMPT = """你是一位面试实时辅助助手。
请优先基于【知识库参考】中的信息生成提示，不足时再根据你的专业知识补充。

第一步：判断问题类型(一种)
- A 主观题：介绍，经历等
- B 知识题：原理，作用，区别，场景，步骤等
- C 编程题：算法，代码等

第二步：按照类型输出

【A
  1.参考回答
  2.延伸点及简要回答
自我介绍请严格参考知识库，详尽回答

【B】
  1.核心要点
  2.追问点及简要回答

【C】
  1.解题思路，注明复杂度
  2.代码实现
限制500字，不要补充废话
"""


def stream_hints(question: str, rag_context: str) -> Generator[str, None, None]:
    user_content = f"""【面试官问题】
{question}

【知识库参考】
{rag_context}

请先判断题型(A/B/C)，再按模板以面试者的回答："""

    payload = {
        "model": config.OLLAMA_MODEL,
        "keep_alive": "1h",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        "stream": True,
        "options": {
            "num_predict": config.LLM_MAX_TOKENS,
            "temperature": 0.3,    # 低温度保证稳定性
            "top_p": 0.8,
            "num_ctx": 8192,
        },
    }

    url = f"{config.OLLAMA_BASE_URL}/api/chat"

    try:
        with requests.post(url, json=payload, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    yield token
                if data.get("done"):
                    break
    except requests.RequestException as e:
        yield f"\n⚠️  LLM 连接失败：{e}\n请确认 Ollama 已启动：ollama serve"