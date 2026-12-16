FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# State lives in one SQLite file; mount a volume here to keep it.
VOLUME ["/data"]
ENTRYPOINT ["agent-orch", "--db", "/data/agent_orchestration.db"]
CMD ["demo"]
