"""Application configuration using pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database configuration
    postgres_user: str = "vectoruser"
    postgres_password: str = "vectorpass"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "vectordb"

    # Embedding configuration
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dimensions: int = 384

    # Chunking configuration
    chunk_size: int = 800
    chunk_overlap: int = 100

    @property
    def database_url(self) -> str:
        """Construct async database URL for SQLAlchemy."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def database_url_sync(self) -> str:
        """Construct sync database URL for Alembic."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


# Global settings instance
settings = Settings()
