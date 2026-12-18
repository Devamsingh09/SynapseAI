FROM python:3.11

RUN useradd -m -u 1000 user
# Writable mount point for DATA_DIR (auth.db / chatbot.db). A Docker named
# volume mounted here inherits this ownership; HF persistent storage also uses /data.
RUN mkdir -p /data && chown 1000:1000 /data
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# CPU-only PyTorch first: a plain `pip install` on Linux pulls the CUDA build
# (several GB of GPU libraries that are useless on a CPU server).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

COPY --chown=user . /app

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860", "--timeout-keep-alive", "120", "--limit-concurrency", "100"]
