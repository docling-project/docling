# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The published tree model of ``form_field_keying="classifier"``.

Pinned to a revision of its Hugging Face repository, so a download always
gives the same file. It is here and not on the form field stage because the
model downloader, in a lower import layer, cannot import the stage.
"""

from pydantic import BaseModel


class HfModelFile(BaseModel, frozen=True):
    """One model file in a Hugging Face repository, at a pinned revision."""

    repo_id: str
    revision: str
    file: str

    @property
    def folder(self) -> str:
        """The repository's folder under ``artifacts_path``."""
        return self.repo_id.replace("/", "--")


FORM_FIELD_CLASSIFIER = HfModelFile(
    repo_id="docling-project/docling-form-field-classifier",
    revision="4f29a8a99a3fe1a549078e354df2dc5ef3c67466",
    file="model.npz",
)
