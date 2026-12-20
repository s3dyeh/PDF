# Reuse the host's existing local PDF runtime, including the native OCR libraries.
ARG BASE_IMAGE=s3dyeh-pdf:gradio-deps-6.17.3
FROM ${BASE_IMAGE}
USER root
WORKDIR /app/release
ENV GRADIO_ANALYTICS_ENABLED=False GRADIO_TEMP_DIR=/tmp/pdf-gradio \
    HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/release PDF_CONFIG=/app/config.json LITELLM_LOCAL_MODEL_COST_MAP=True
COPY pyproject.toml ./
RUN python -c 'import tomllib,subprocess,sys; p=tomllib.load(open("pyproject.toml","rb"))["project"]; subprocess.check_call([sys.executable,"-m","pip","install","--disable-pip-version-check","--no-cache-dir","--only-binary=:all:",*p["dependencies"],*p["optional-dependencies"]["server"],*p["optional-dependencies"]["gradio"],*p["optional-dependencies"]["vllm"],"gradio==6.17.3","fastapi==0.168.1","starlette==1.10.0"])' && python -m pip check
COPY s3dyeh/ s3dyeh/
COPY deploy/gradio/pdf_gradio.py deploy/gradio/probe.py ./
RUN chmod -R a+rX /app/release
USER 10001:10001
RUN python -c 'from s3dyeh import knowledge_graph; assert knowledge_graph.__file__.startswith("/app/release/")'
ARG REVISION
LABEL org.opencontainers.image.revision=$REVISION
