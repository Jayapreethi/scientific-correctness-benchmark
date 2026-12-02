FROM python:3.12-slim

COPY requirements.txt /tmp/candidate-requirements.txt
RUN pip install --no-cache-dir -r /tmp/candidate-requirements.txt && rm /tmp/candidate-requirements.txt

COPY worker.py /sandbox/worker.py
RUN chmod 0755 /sandbox/worker.py

WORKDIR /sandbox
USER 10001:10001
CMD ["python", "/sandbox/worker.py"]
