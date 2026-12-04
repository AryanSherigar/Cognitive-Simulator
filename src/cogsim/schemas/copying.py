from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def validated_copy(model: M, **update: object) -> M:
    """Copy ``model`` with ``update`` applied, re-running every field and model validator.

    ``BaseModel.model_copy(update=...)`` skips validation, so an override could silently put a
    wire model outside its declared bounds.
    """
    data: dict[str, object] = model.model_dump()
    merged: dict[str, object] = {**data, **update}
    return type(model).model_validate(merged)
