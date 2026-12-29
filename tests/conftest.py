import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def head():
    from mirror.gnm import Head
    return Head()


@pytest.fixture(scope="session")
def bust(head):
    from mirror.bust import Bust
    return Bust(head)
