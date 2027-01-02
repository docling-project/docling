# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import enum
from typing import Annotated, Literal

from pydantic import AnyUrl, BaseModel, ConfigDict, Field, field_validator

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.service.responses import PublicFailureInfo


class CallbackSpec(BaseModel):
    url: AnyUrl
    headers: Annotated[dict[str, str], Field(repr=False)] = {}
    ca_cert: str = ""


class ProgressKind(str, enum.Enum):
    SET_NUM_DOCS = "set_num_docs"
    UPDATE_PROCESSED = "update_processed"
    DOCUMENT_COMPLETED = "document_completed"
    TASK_COMPLETED = "task_completed"


class BaseProgress(BaseModel):
    kind: ProgressKind


class ProgressSetNumDocs(BaseProgress):
    kind: Literal[ProgressKind.SET_NUM_DOCS] = ProgressKind.SET_NUM_DOCS

    num_docs: int


class ProcessedDocsItem(BaseModel):
    source: str
    status: ConversionStatus
    error: str | None = None


class ProgressUpdateProcessed(BaseProgress):
    kind: Literal[ProgressKind.UPDATE_PROCESSED] = ProgressKind.UPDATE_PROCESSED

    num_processed: int
    num_succeeded: int
    num_partially_succeeded: int
    num_failed: int

    docs: list[ProcessedDocsItem]


class ModelUsageStep(str, enum.Enum):
    """Processing steps that report model usage.

    The service uses this enum to name a step. The callback payload carries the
    value as a plain string (see ``ModelUsageItem.step``).
    """

    EXTRACTION = "extraction"


class ModelUsageItem(BaseModel):
    """Usage of one model in one processing step of a document."""

    # A plain string, not ModelUsageStep: a receiver with an older model must
    # still parse a payload that names a step added later.
    step: str
    model: str | None = None
    # Model predictions that ran for the document, including the failed ones.
    num_predictions: int = Field(ge=0)
    num_failed_predictions: int = Field(default=0, ge=0)
    # Sums over the predictions that report the count. None when none does.
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    @field_validator("step", mode="before")
    @classmethod
    def _step_value(cls, value: object) -> object:
        if isinstance(value, ModelUsageStep):
            return value.value
        return value


class DocumentCompletedItem(BaseModel):
    """Detailed information about a completed document conversion."""

    # ``model_usage`` is in the namespace that older Pydantic 2 releases protect.
    model_config = ConfigDict(protected_namespaces=())

    source: str
    status: ConversionStatus
    document_type: InputFormat | None = None
    num_pages: int | None = None
    num_characters: int | None = None
    num_tables: int | None = None
    num_pictures: int | None = None
    processing_time: float | None = None  # in seconds
    doc_hash: str | None = None
    error: str | None = None
    # One entry for each model step that ran for the document. None when the
    # task type does not report model usage.
    model_usage: list[ModelUsageItem] | None = None


class ProgressDocumentCompleted(BaseProgress):
    """Progress update sent after each document is converted."""

    kind: Literal[ProgressKind.DOCUMENT_COMPLETED] = ProgressKind.DOCUMENT_COMPLETED

    document: DocumentCompletedItem
    # Context about overall task progress
    total_processed: int  # How many docs processed so far
    total_docs: int | None = None  # Total docs in task (if known)


class ProgressTaskCompleted(BaseProgress):
    """Terminal task outcome, independent of document outcomes."""

    kind: Literal[ProgressKind.TASK_COMPLETED] = ProgressKind.TASK_COMPLETED
    task_status: Literal["success", "failure"]
    failure: PublicFailureInfo | None = None


class ProgressCallbackRequest(BaseModel):
    task_id: str
    progress: Annotated[
        ProgressSetNumDocs
        | ProgressUpdateProcessed
        | ProgressDocumentCompleted
        | ProgressTaskCompleted,
        Field(discriminator="kind"),
    ]


class ProgressCallbackResponse(BaseModel):
    status: Literal["ack"] = "ack"
