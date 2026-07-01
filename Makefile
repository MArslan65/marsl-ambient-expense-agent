.PHONY: install playground run

install:
	uv sync

playground:
	agents-cli playground

run:
	uv run uvicorn expense_agent.fast_api_app:app --host 0.0.0.0 --port 8080 --reload

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	agents-cli eval grade --dataset tests/eval/datasets/basic-dataset.json --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml


