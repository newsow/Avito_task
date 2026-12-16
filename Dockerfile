FROM python:3.14-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY solution/ solution/
COPY configs/final.json configs/
COPY container/ container/
COPY tests/ tests/
RUN python -m container.prepare && python -m unittest discover -s tests -q
RUN --mount=type=secret,id=github_token,required=true python -m container.prepare --weights
RUN python -m solution.inference --check
ENTRYPOINT ["python", "-m", "solution.inference"]
