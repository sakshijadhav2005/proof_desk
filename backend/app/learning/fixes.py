"""What the learning loop may change, and nothing else.

A fix adds help text, search synonyms or a prompt note. Gate rules, limits and permissions are
not targets: the types below cannot express them and the database refuses to store them.
"""

import re
from typing import Annotated, Literal

import psycopg
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from app.agent.masking import mask_pii
from app.agent.planner import AgentConfig
from app.rag.verify import amounts_in

Word = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=40)]
_REF = re.compile(r"PD-\d|pay_\w|TRK\d|rfnd_")


class _Fix(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HelpText(_Fix):
    target: Literal["help_text"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=500)]


class PromptNote(_Fix):
    target: Literal["prompt"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=300)]


class Synonyms(_Fix):
    target: Literal["search_synonyms"]
    add: dict[Word, Word] = Field(min_length=1, max_length=10)


Fix = HelpText | PromptNote | Synonyms
_ADAPTER = TypeAdapter(Annotated[Fix, Field(discriminator="target")])


class FixRejected(Exception):
    pass


def parse_fix(data: dict) -> Fix:
    try:
        fix = _ADAPTER.validate_python(data)
    except ValueError as e:
        raise FixRejected("The fix does not fit an allowed type.") from e
    text = "\n".join([*fix.add, *fix.add.values()]) if isinstance(fix, Synonyms) else fix.text
    if mask_pii(text) != text or _REF.search(text):
        raise FixRejected("Remove personal data and order, payment or tracking refs.")
    # A limit must come from the policies. Help text stating another one would mislead customers.
    if amounts_in(text):
        raise FixRejected("Amounts belong in the policies, not in a fix.")
    return fix


def apply_fix(config: AgentConfig, fix: Fix) -> AgentConfig:
    if isinstance(fix, HelpText):
        return AgentConfig((*config.help_text, fix.text), config.prompt_notes, config.synonyms)
    if isinstance(fix, PromptNote):
        return AgentConfig(config.help_text, (*config.prompt_notes, fix.text), config.synonyms)
    return AgentConfig(config.help_text, config.prompt_notes,
                       {**(config.synonyms or {}), **fix.add})


def live_config(conn: psycopg.Connection) -> AgentConfig:
    """Base configuration plus every released fix that has not been rolled back."""
    config = AgentConfig()
    for row in conn.execute(
            """SELECT f.payload FROM releases r JOIN proposed_fixes f ON f.id = r.fix_id
               WHERE r.rolled_back_at IS NULL ORDER BY r.id"""):
        config = apply_fix(config, parse_fix(row["payload"]))
    return config
