# Hugging Face Space (Docker SDK): the Streamlit app plus a local Ollama serving the same
# model the app answers with (qwen2.5:3b-instruct), on the free CPU tier (2 vCPU, 16 GB).
# Built by Hugging Face from the folder deploy/hf_space/make_space.py stages.
FROM ollama/ollama:latest AS ollama

FROM python:3.11-slim
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama

# Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    OLLAMA_MODELS=/home/user/.ollama/models \
    CACHE_DIR=/tmp/assembler-cache \
    TRACE_DB=/tmp/assembler-cache/traces.sqlite
WORKDIR /home/user/app

# CPU-only torch first, so sentence-transformers does not pull the multi-GB CUDA build
COPY --chown=user pyproject.toml ./
COPY --chown=user assembler assembler
COPY --chown=user eval eval
COPY --chown=user service service
COPY --chown=user ui ui
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user ".[hf,pdf]"

# download every model at build time, so the first visitor does not wait for it
RUN python -c "from assembler.tokenizer import get_tokenizer as g; \
[g(n).count('warm') for n in ('gpt-4o-mini', 'hf:Qwen/Qwen2.5-3B-Instruct')]; \
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
RUN (ollama serve > /tmp/ollama.log 2>&1 &) && sleep 8 && ollama pull qwen2.5:3b-instruct

COPY --chown=user data data
COPY --chown=user tests/fixtures tests/fixtures
COPY --chown=user .streamlit .streamlit
COPY --chown=user start.sh ./
EXPOSE 7860
CMD ["bash", "start.sh"]
