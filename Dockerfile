FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements-demo.txt && pip install --no-cache-dir -e .
EXPOSE 7860
CMD ["uvicorn", "demo_app:app", "--host", "0.0.0.0", "--port", "7860"]
