# StudyLens PDF Chatbot

**Live demo:** [Open StudyLens PDF Chatbot](https://studylens-pdf-chatbot.onrender.com)

Ask questions about text-based PDFs using LangChain, FAISS, FastAPI and a local Qwen model. The browser displays retrieved passages and provides a conversation sidebar.

## Run locally

Use Python 3.12. Install dependencies in a virtual environment, then run:

```sh
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8010
```

Open http://127.0.0.1:8010. The embedding model and Qwen chat model download on first use. CPU generation can take time. PDF uploads are limited to 30 MB, 1,000 pages and 5,000 passages. Scanned pages require OCR.

## Render

Connect this repository as a Blueprint using render.yaml. The configuration selects the free web service plan and downloads quantized models during the build. The hosted build uses ONNX MiniLM embeddings and SmolLM2-360M-Instruct Q4_0 through llama.cpp to reduce memory use. The desktop build retains Qwen and Hugging Face Transformers. No API key is required for these public models. Check the service logs after testing a question.

Hosted mode uses a secure, HTTP-only browser cookie to isolate conversations. Clearing the cookie loses access to that browser's history. Free Render filesystems are ephemeral, so PDFs and chats can disappear on restart or redeploy. For durable hosted history, use a paid persistent disk and set STUDYLENS_DB_PATH to a path on that disk. Model caches also disappear on restart unless persisted.

The local app uses sentence-transformers/all-MiniLM-L6-v2 for embeddings and Qwen/Qwen2.5-0.5B-Instruct for generation. The hosted model is smaller and may give less accurate answers. Verify the retrieved passages.

## Files

- app.py contains PDF extraction, chunking, retrieval, the LangChain prompt and generation.
- storage.py manages SQLite documents and conversations.
- static/ contains the frontend.
- render.yaml contains the deployment configuration.

The optional study companion PDF is available in the original desktop project. You can upload any text-based PDF to test the app.
