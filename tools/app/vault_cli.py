"""Start of the packed command-line program ("vault" inside the installed app). See src/vault/bootstrap.py."""

from vault import bootstrap

bootstrap.prepare()          # the user folder, before the program reads its settings

from vault.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
