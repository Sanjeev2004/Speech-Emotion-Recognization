.PHONY: help backend frontend ml-test backend-test frontend-build install-backend install-frontend run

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

install-backend:
	cd backend && python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install onnx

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
