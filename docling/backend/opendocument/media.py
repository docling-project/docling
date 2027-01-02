# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Image and embedded/linked audio-video helpers for OpenDocument backends."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

from docling_core.types.doc import (
    ContentLayer,
    DoclingDocument,
    ImageRef,
    NodeItem,
    PictureItem,
    ProvenanceItem,
)
from PIL import Image as PILImage

from docling.backend.opendocument.common import Frame, OdfDocument
from docling.backend.utils.image import normalize_image_for_png
from docling.backend.utils.image_resource_loader import ImageResourceLoader
from docling.backend.utils.media import media_kind, media_ref
from docling.utils.image_utils import open_image

_log = logging.getLogger(__name__)


def _image_ref_from_odf_image(
    odf_obj: OdfDocument | None,
    image: Any,
    *,
    image_loader: ImageResourceLoader | None = None,
) -> ImageRef | None:
    image_url = _odf_image_href(image)
    if not _odf_image_can_be_bitmap(image, image_url):
        return None

    image_data: bytes | None = None
    get_data = getattr(image, "get_data", None)
    if callable(get_data):
        image_data = get_data()

    if image_data is None and odf_obj is not None and image_url:
        try:
            image_data = odf_obj.get_part(image_url)
        except Exception:
            image_data = None

    # External xlink:href values (remote URLs or local paths) are resolved through
    # ImageResourceLoader, governed by enable_remote_fetch / enable_local_fetch.
    if image_data is None and image_url and image_loader is not None:
        image_data = image_loader.load_image_data(image_url, base_path=None)

    if image_data is None:
        return None

    pil_image = open_image(image_data)
    pil_image.load()
    return ImageRef.from_pil(image=normalize_image_for_png(pil_image), dpi=72)


def _odf_image_href(image: Any) -> str | None:
    return getattr(image, "url", None) or getattr(image, "attributes", {}).get(
        "xlink:href"
    )


def _odf_image_can_be_bitmap(image: Any, image_url: str | None) -> bool:
    mime_type = getattr(image, "attributes", {}).get("draw:mime-type")
    if mime_type is not None:
        return mime_type.startswith("image/") and mime_type != "image/svg+xml"

    if image_url is None:
        return True

    suffix = Path(image_url).suffix.lower()
    if suffix in {".pdf", ".svg", ".emf", ".wmf"}:
        return False
    # Empty suffix is intentionally excluded: extension-less paths are typical of
    # system files (e.g. /etc/passwd) and are not valid ODF image references.
    return suffix in {
        ".bmp",
        ".gif",
        ".jpeg",
        ".jpg",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
    }


def _odf_text_is_generated_image_references(text: str, images: list[Any]) -> bool:
    return _strip_odf_image_reference_text(text, images).strip() == ""


def _strip_odf_image_reference_text(text: str, images: list[Any]) -> str:
    remaining = text
    for image in images:
        href = _odf_image_href(image)
        if href is None:
            continue
        href = href.strip()
        refs = {href, href.removeprefix("./")}
        for ref in refs:
            remaining = remaining.replace(f"({ref})", "")

    return remaining


def _add_odf_images(
    doc: DoclingDocument,
    images: list[Any],
    parent: NodeItem,
    content_layer: ContentLayer | None,
    odf_obj: OdfDocument | None,
    *,
    image_loader: ImageResourceLoader | None = None,
    skip_object_replacements: bool = False,
) -> int:
    image_count = 0
    for image in images:
        image_url = _odf_image_href(image)
        if skip_object_replacements and image_url is not None:
            if image_url.removeprefix("./").startswith("ObjectReplacements/"):
                continue
        try:
            image_ref = _image_ref_from_odf_image(
                odf_obj,
                image,
                image_loader=image_loader,
            )
        except Exception as e:
            _log.debug("Could not extract OpenDocument image: %s", e)
            image_ref = None
        if image_ref is None:
            continue
        doc.add_picture(parent=parent, image=image_ref, content_layer=content_layer)
        image_count += 1
    return image_count


def _add_odf_media_track(
    doc: DoclingDocument,
    frame: Frame,
    parent: NodeItem,
    odf_obj: OdfDocument,
    pictures: list[PictureItem],
) -> None:
    """Turn the video or audio that a frame plays into a track.

    The media is a ``draw:plugin`` in the frame, next to a ``draw:image``
    preview that is already a picture. The track takes the place of the first
    such picture, with its image as the cover. A frame without one gets a track
    without a cover, so the media keeps its place.
    """
    plugin = frame.get_element("draw:plugin")
    if plugin is None:
        return
    location = (plugin.get_attribute_string("xlink:href") or "").removeprefix("./")
    if not location:
        return
    # LibreOffice may declare its generic "application/vnd.sun.star.media" type.
    # The manifest entry of an embedded file, or else the extension, then tells
    # video from audio.
    kind = media_kind(plugin.get_attribute_string("draw:mime-type")) or media_kind(
        odf_obj.manifest.get_media_type(location), location
    )
    if kind is None or (ref := media_ref(kind, location)) is None:
        return
    media = {kind: ref}
    if not pictures:
        doc.add_track(parent=parent, **media)
        return
    picture = pictures[0]
    doc.insert_track(
        sibling=picture,
        image=picture.image,
        prov=picture.prov[0] if picture.prov else None,
        content_layer=picture.content_layer,
        **media,
    )
    doc.delete_items(node_items=[picture])
