FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

FROM registry.access.redhat.com/ubi9/python-311:latest
WORKDIR /opt/openshift/applications/ai-lab/react-fires

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY data/ ./data/
COPY Icons/ ./Icons/
COPY --from=frontend-builder /build/frontend/dist ./frontend/dist

RUN chgrp -R 0 /opt/openshift/applications/ai-lab/react-fires && chmod -R g=u /opt/openshift/applications/ai-lab/react-fires

ENV PORT=8080
EXPOSE 8080

CMD ["gunicorn", "--bind=0.0.0.0:8080", "--workers=2", "--worker-class=uvicorn.workers.UvicornWorker", "--timeout=120", "backend.main:app"]
