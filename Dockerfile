# Code and Python packages only. The model and the LoRA adapter are mounted at run time:
#   docker run --rm --gpus all --network none \
#     -v /path/to/Qwen3-8B:/models/Qwen3-8B:ro -v /path/to/adapters:/app/adapters:ro \
#     spark-task2-checker --input /io/input.json --model_path /models/Qwen3-8B
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md LICENSE ./
COPY checker_pkg ./checker_pkg
COPY examples ./examples
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["python", "-m", "checker_pkg"]
