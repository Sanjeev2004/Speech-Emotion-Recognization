.PHONY: help backend frontend ml-test backend-test frontend-build install-backend install-frontend run check-model predict

help:
	@echo "Speech Emotion Recognition — common targets"
	@echo "  make install-backend   Create backend/.venv and install deps"
	@echo "  make install-frontend  npm install in frontend/"
	@echo "  make backend           Run FastAPI on :8000 (hot reload)"
	@echo "  make frontend          Run Vite on :5173"
	@echo "  make run               Print how to start both (or use ./run.sh)"
	@echo "  make backend-test      pytest in backend/"
	@echo "  make ml-test           pytest in ml/"
	@echo "  make frontend-build    Production build of the React app"
	@echo "  make check-model       Load the ONNX model on a synthetic tone"
	@echo "  make predict WAV=f.wav Predict one audio file"

install-backend:
	cd backend && python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

install-frontend:
	cd frontend && npm install

backend:
	cd backend && (test -x .venv/bin/uvicorn || $(MAKE) install-backend) && .venv/bin/uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && (test -d node_modules || npm install) && npm run dev

run:
	@echo "Start both locally:"
	@echo "  ./run.sh"
	@echo "Or in two terminals:  make backend   and   make frontend"

backend-test:
	cd backend && python -m pytest -q

ml-test:
	cd ml && python -m pytest -q

frontend-build:
	cd frontend && npm run build

check-model:
	cd backend && (test -x .venv/bin/python && .venv/bin/python || python) -m app.predict --check

predict:
	@test -n "$(WAV)" || (echo "Usage: make predict WAV=clip.wav" && exit 1)
	cd backend && (test -x .venv/bin/python && .venv/bin/python || python) -m app.predict "$(abspath $(WAV))"
