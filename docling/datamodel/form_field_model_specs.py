# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""The published tree model of ``form_field_keying="classifier"``.

Pinned to a revision of its Hugging Face repository, so a download always
gives the same file. It is here and not on the form field stage because the
model downloader, in a lower import layer, cannot import the stage.
"""

FORM_FIELD_CLASSIFIER_REPO_ID = "docling-project/docling-form-field-classifier"
FORM_FIELD_CLASSIFIER_REVISION = "4f29a8a99a3fe1a549078e354df2dc5ef3c67466"
FORM_FIELD_CLASSIFIER_FILE = "model.npz"
# The model's folder under artifacts_path (docling-tools models download).
FORM_FIELD_CLASSIFIER_FOLDER = FORM_FIELD_CLASSIFIER_REPO_ID.replace("/", "--")

# The form field slot detector of ``form_field_slot_source`` "auto" and "detector":
# FFDNet-L fine-tuned on rendered form pages, exported to ONNX (MIT license).
# Pinned to a revision, so a download always gives the same file.
FORM_FIELD_DETECTOR_REPO_ID = "docling-project/docling-form-field-detector"
FORM_FIELD_DETECTOR_REVISION = "3a70f9c66c95dfde12184eb080b336d2ba9dc23d"
FORM_FIELD_DETECTOR_FILE = "model.onnx"
FORM_FIELD_DETECTOR_FOLDER = FORM_FIELD_DETECTOR_REPO_ID.replace("/", "--")
