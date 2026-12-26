FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WORKSPACE_DIR=/data/agent_workspace

# A Unicode font for PDF reports
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
# pip carries its own copies of other packages, which age. Nothing needs it once the image is built.
RUN pip install --no-cache-dir -r requirements.txt && pip uninstall --yes --root-user-action=ignore pip
COPY . .

RUN useradd --create-home researcher && mkdir /data && chown researcher /data
USER researcher
VOLUME /data
EXPOSE 8000 8501

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
