"""Memory-conscious model adapters for the free Render instance."""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

ROOT = Path(__file__).resolve().parent / "models"


class OnnxEmbeddings(Embeddings):
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(ROOT / "embedding/onnx/model_quint8_avx2.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(ROOT / "embedding/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()

    def embed_documents(self, texts):
        result = []
        for start in range(0, len(texts), 8):
            encoded = self.tokenizer.encode_batch(texts[start:start + 8])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            types = np.array([e.type_ids for e in encoded], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            hidden = self.session.run(None, {i.name: inputs[i.name] for i in self.session.get_inputs()})[0]
            weights = mask[..., None].astype(np.float32)
            vectors = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            result.extend(vectors.tolist())
        return result

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def make_chat_model():
    from llama_cpp import Llama
    model = Llama(
        model_path=str(ROOT / "chat/SmolLM2-360M-Instruct-Q4_0.gguf"),
        n_ctx=2048, n_batch=32, n_threads=1, use_mmap=True, verbose=False)

    def generate(prompt):
        messages = prompt.to_messages()
        parts = []
        for m in messages:
            role = {"system": "system", "human": "user", "ai": "assistant"}[m.type]
            content = str(m.content)[:500] if m.type == "ai" else str(m.content)
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        suffix = "<|im_start|>assistant\n"
        tokens = model.tokenize(("".join(parts) + suffix).encode("utf-8"), add_bos=True, special=True)
        if len(tokens) > 1840:
            # Keep the beginning of the instructions and the final question.
            tokens = tokens[:160] + tokens[-1680:]
        output = model.create_completion(prompt=tokens, max_tokens=160, temperature=0,
                                         stop=["<|im_end|>", "<|im_start|>"])
        return AIMessage(content=output["choices"][0]["text"].strip())

    return RunnableLambda(generate)
