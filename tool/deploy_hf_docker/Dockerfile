FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY tool/deploy_hf_docker/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy core LiemWhisper research inference modules and taxonomy
RUN mkdir -p /app/liemwhisper /app/taxonomy
COPY research/src/liemwhisper/__init__.py /app/liemwhisper/__init__.py
COPY research/src/liemwhisper/baselines.py /app/liemwhisper/baselines.py
COPY research/src/liemwhisper/evaluation.py /app/liemwhisper/evaluation.py
COPY research/src/liemwhisper/candidate_ranking.py /app/liemwhisper/candidate_ranking.py
COPY research/taxonomy/glossary_taxonomy_v1.json /app/taxonomy/glossary_taxonomy_v1.json
COPY tool/deploy_hf_docker/app.py /app/app.py

ENV WHISPER_MODEL_SIZE=base
ENV COMPUTE_TYPE=int8
ENV DEVICE=cpu
ENV PORT=7860

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
