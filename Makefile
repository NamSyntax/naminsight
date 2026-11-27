# A previously synced checkout can also run offline without uv on PATH.
RUN := uv run --locked
ifeq ($(shell command -v uv),)
ifneq ($(wildcard .venv/bin/naminsight),)
RUN := env PATH="$(CURDIR)/.venv/bin:$$PATH"
endif
endif

.PHONY: demo web test check postgres eval build

demo:
	$(RUN) naminsight demo

web:
	CHAINLIT_NO_TELEMETRY=true $(RUN) chainlit run app.py -h --host 127.0.0.1 --port 8000

test:
	$(RUN) python -m pytest

check:
	$(RUN) ruff check app.py src tests evals scripts
	$(RUN) ruff format --check app.py src tests evals scripts
	$(RUN) mypy src/naminsight

postgres:
	uv sync --locked
	scripts/postgres_test.sh .venv/bin/python -m pytest

eval:
	$(RUN) python -m evals.validate --repeats 3 --require-pass --output evals/out/demo.json
	$(RUN) python -m evals.validate --challenge --repeats 3 --require-pass --output evals/out/challenge.json
	$(RUN) python -m evals.validate --holdout --repeats 3 --require-pass --output evals/out/holdout.json

build:
	uv build
	uv export --locked --no-dev --format cyclonedx1.5 --output-file dist/naminsight.cdx.json >/dev/null
	cd dist && sha256sum *.whl *.tar.gz naminsight.cdx.json > SHA256SUMS
