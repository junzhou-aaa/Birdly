from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Settings:
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY")
    allowed_data_root: str = os.getenv("ALLOWED_DATA_ROOT", "")
    workspace_dir: str = os.getenv("WORKSPACE_DIR", os.getcwd())
    host: str = os.getenv("HOST", "127.0.0.1")
    port: int = int(os.getenv("PORT", "8000"))
    theme: str = os.getenv("THEME", "light")


def get_settings() -> Settings:
    return Settings()


def update_settings(
    deepseek_api_key: str | None = None,
    allowed_data_root: str | None = None,
    theme: str | None = None,
    workspace_dir: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> Settings:
    if deepseek_api_key is not None:
        os.environ["DEEPSEEK_API_KEY"] = deepseek_api_key
    if allowed_data_root is not None:
        os.environ["ALLOWED_DATA_ROOT"] = allowed_data_root
    if theme is not None:
        os.environ["THEME"] = theme
    if workspace_dir is not None:
        os.environ["WORKSPACE_DIR"] = workspace_dir
    if host is not None:
        os.environ["HOST"] = host
    if port is not None:
        os.environ["PORT"] = str(port)

    return get_settings()
