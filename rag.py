# rag_module.py
import os
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer
import config

class KnowledgeBase:
    """
    bge-m3 向量化 + ChromaDB 本地存储
    """

    def __init__(self):
        print("正在加载 bge-m3 Embedding 模型...")
        self.embed_model = SentenceTransformer(
            config.EMBED_MODEL,
            device="cuda",
        )

        self.client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        self.collection = self.client.get_or_create_collection(
            name     = config.COLLECTION_NAME,
            metadata = {"hnsw:space": "cosine"},
        )
        print(f"知识库已就绪，当前文档数：{self.collection.count()} ✅")

    # ── 建库 ─────────────────────────────────────────

    # rag.py - 新增按锚点切分的方法

    def build_from_directory(self, kb_dir: str = config.KB_DIR,
                            chunk_size: int = 300,
                            overlap: int    = 50):
        docs, ids, metas = [], [], []

        for fname in os.listdir(kb_dir):
            if not fname.endswith((".md", ".txt")):
                continue
            fpath = os.path.join(kb_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()

            # ── 优先按项目锚点切，没有锚点才滑动窗口兜底 ──
            if "---PROJECT---" in text:
                chunks = self._project_chunks(text, fname)
            else:
                chunks = [
                    {"text": c, "meta": {"source": fname, "chunk": i, "project": ""}}
                    for i, c in enumerate(self._sliding_chunks(text, chunk_size, overlap))
                ]

            for item in chunks:
                docs.append(item["text"])
                ids.append(f"{fname}_{item['meta']['chunk']}")
                metas.append(item["meta"])

        if not docs:
            print("⚠️  knowledge_base/ 下没有找到文档")
            return

        embeddings = self.embed_model.encode(
            docs, batch_size=32, show_progress_bar=True, normalize_embeddings=True
        ).tolist()

        self.collection.delete(where={"source": {"$ne": ""}})
        self.collection.add(
            documents=docs, embeddings=embeddings,
            ids=ids, metadatas=metas,
        )
        print(f"✅  知识库构建完成，共写入 {len(docs)} 个 chunk")


    def _project_chunks(self, text: str, fname: str) -> list[dict]:
        """按 ---PROJECT--- 锚点切，每个项目作为一个完整 chunk"""
        import re
        blocks = re.findall(r"---PROJECT---(.*?)---END---", text, re.DOTALL)
        chunks = []
        for i, block in enumerate(blocks):
            block = block.strip()
            if not block:
                continue
            # 提取项目名用于元数据
            name_match = re.search(r"项目名称[：:](.*?)[\n\r]", block)
            project_name = name_match.group(1).strip() if name_match else f"项目{i+1}"
            chunks.append({
                "text": block,
                "meta": {"source": fname, "chunk": i, "project": project_name}
            })
        return chunks

    def _sliding_chunks(self, text: str, size: int, overlap: int):
        chunks = []
        start  = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start += size - overlap
        return chunks

    # ── 检索 ─────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> str:
        q_embed = self.embed_model.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings = q_embed,
            n_results        = top_k,
        )

        if not results["documents"] or not results["documents"][0]:
            return "（未从知识库检索到相关内容）"

        chunks = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            chunks.append(f"[来源: {meta['source']}]\n{doc}")

        return "\n\n---\n\n".join(chunks)