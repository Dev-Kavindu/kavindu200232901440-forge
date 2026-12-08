import pytest

from forge.config_store import GlobalConfigStore
from forge.credential_store import InMemoryCredentialStore


@pytest.fixture(autouse=True)
def isolate_os_credentials(monkeypatch, tmp_path):
    stores: dict[str, InMemoryCredentialStore] = {}

    def create_store(service_name: str) -> InMemoryCredentialStore:
        return stores.setdefault(service_name, InMemoryCredentialStore())

    monkeypatch.setenv("FORGE_CONFIG_DIR", str(tmp_path / "user-config"))
    monkeypatch.setattr(
        GlobalConfigStore,
        "_default_credential_store",
        staticmethod(create_store),
    )
