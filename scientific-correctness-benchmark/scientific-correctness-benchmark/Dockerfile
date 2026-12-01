FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /benchmark
COPY . /benchmark
RUN pip install --no-cache-dir -r requirements-lock.txt -e . && \
    useradd --create-home --uid 10001 benchmark && \
    chown -R benchmark:benchmark /benchmark

USER benchmark
CMD ["python", "-m", "experiments.validate_variants"]
