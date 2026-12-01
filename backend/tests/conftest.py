import pytest

from evals.cases import load_cases
from evals.runners.run import clone, template


@pytest.fixture(scope="session")
def cases():
    return {c.id: c for c in load_cases()}


@pytest.fixture(scope="session")
def tpl(cases):
    with template(list(cases.values())) as name:
        yield name


@pytest.fixture
def db(tpl):
    with clone(tpl) as conn:
        yield conn
