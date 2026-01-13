revision:
	uv run alembic revision --autogenerate -m "init"

migrate:
	uv run alembic upgrade head

seed:
	uv run scripts/seed_data.py

up:
	docker compose up -d

down:
	docker compose down
