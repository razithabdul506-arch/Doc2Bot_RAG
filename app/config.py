from pathlib import Path
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Path(__file__).resolve().parent.parent
    gemini_api_keys_raw: str = Field(default="", alias="GEMINI_API_KEYS")
    gemini_model: str = Field(default="gemini-3.8-flash", alias="GEMINI_MODEL")
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL"
    )
    tesseract_cmd: str = Field(
        default=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        alias="TESSERACT_CMD",
    )
    ocr_char_threshold: int = Field(default=50, alias="OCR_CHAR_THRESHOLD")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def gemini_api_keys(self) -> List[str]:
        return [k.strip() for k in self.gemini_api_keys_raw.split(",") if k.strip()]

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def normalized_dir(self) -> Path:
        return self.data_dir / "normalized"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"

    @property
    def indices_dir(self) -> Path:
        return self.data_dir / "indices"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def manifest_db_path(self) -> Path:
        return self.data_dir / "manifest.db"

    def ensure_directories(self) -> None:
        for d in (
            self.raw_dir,
            self.extracted_dir,
            self.normalized_dir,
            self.chunks_dir,
            self.indices_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()