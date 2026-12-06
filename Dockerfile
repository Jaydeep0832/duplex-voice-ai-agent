FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY voice_agent.py ./
COPY app/ ./app/
COPY static/ ./static/

RUN mkdir -p logs && chmod -R 777 logs

EXPOSE 7860

CMD ["sh", "-c", "uvicorn voice_agent:app --host 0.0.0.0 --port ${PORT:-7860} --log-level info"]
