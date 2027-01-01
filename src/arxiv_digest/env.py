"""Settings from a .env file in the directory arxiv-digest runs in (existing environment variables win)."""

from dotenv import find_dotenv, load_dotenv


def load_env() -> None:
    # Plain load_dotenv() searches upwards from the *calling module's* folder: in the repo that finds the repo's .env,
    # but once pip-installed it starts in site-packages and never sees the user's ./.env
    load_dotenv(find_dotenv(usecwd=True))
