FROM python:3.12-slim

WORKDIR /app

# copy just the requirements first so Docker can cache this layer --
# rebuilds only reinstall dependencies when requirements.txt actually changes,
# not every time application code changes
COPY api/requirements.txt .
# xgboost's Linux wheel always lists nvidia-nccl-cu12 as a dependency, even for CPU-only use --
# it's only needed for multi-GPU training, never for CPU predict(), so drop it to keep the image small
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y nvidia-nccl-cu12

# now copy the app code and the saved model pipeline, preserving the same
# relative layout (api/ and model_artifacts/ as siblings) that main.py expects
COPY api/ ./api/
COPY model_artifacts/ ./model_artifacts/

EXPOSE 8000

# 0.0.0.0, not 127.0.0.1 -- inside a container, binding to localhost would only
# be reachable from within the container itself; 0.0.0.0 accepts connections
# from outside, which is what the port mapping in `docker run -p` needs.
#
# Needs a shell to expand ${PORT:-8000} -- Render (and most cloud platforms)
# inject PORT at runtime and route traffic to whatever port the container
# listens on; the :-8000 fallback keeps `docker run` working locally, where
# PORT is never set. `exec` replaces the shell process with uvicorn itself
# (rather than running uvicorn as the shell's child), so signals like SIGTERM
# go directly to uvicorn for a clean shutdown instead of being swallowed by sh.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
