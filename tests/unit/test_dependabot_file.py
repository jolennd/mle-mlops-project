"""The monitoring compose file gets update pull requests with the same 14 day cooldown."""

import yaml

from taxi_mlops import config

DEPENDABOT = config.REPO_ROOT / ".github" / "dependabot.yml"


def test_monitoring_compose_has_dependabot_entry_with_cooldown():
    updates = yaml.safe_load(DEPENDABOT.read_text())["updates"]
    entries = [
        u
        for u in updates
        if u["package-ecosystem"] == "docker-compose"
        and u["directory"] == "/monitoring"
    ]

    assert len(entries) == 1
    assert entries[0]["cooldown"]["default-days"] == 14
    assert entries[0]["schedule"]["interval"]
