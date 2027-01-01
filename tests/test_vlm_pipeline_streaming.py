# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Iterable
from pathlib import PurePath
from types import SimpleNamespace
from typing import ClassVar

import pytest
from docling_core.types.doc import DoclingDocument, PictureItem, Size, TextItem
from PIL import Image

from docling.backend.pdf_backend import PdfDocumentBackend, PdfPageBackend
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import (
    ConversionStatus,
    FailureCategory,
    Page,
    PagePredictions,
    VlmPrediction,
)
from docling.datamodel.pipeline_options import PictureDescriptionBaseOptions
from docling.datamodel.pipeline_options_vlm_model import (
    InferenceFramework,
    InlineVlmOptions,
    ResponseFormat,
)
from docling.datamodel.progress import (
    ConversionProgressEvent,
    EnrichmentProgress,
    EnrichmentStep,
    PageCompletedProgress,
    ProgressReporter,
)
from docling.datamodel.settings import DocumentLimits, settings
from docling.models.base_model import BaseItemAndImageEnrichmentModel
from docling.models.picture_description_base_model import PictureDescriptionBaseModel
from docling.models.stages.picture_classifier.document_picture_classifier import (
    DocumentPictureClassifier,
)
from docling.pipeline.vlm_pipeline import VlmPipeline


class _Tracker:
    def __init__(self) -> None:
        self.live = 0
        self.high_water = 0
        self.rendered_scales: list[float] = []


class _PageBackend(PdfPageBackend):
    def __init__(self, page_no: int, tracker: _Tracker, valid: bool = True) -> None:
        self._page_no = page_no
        self._tracker = tracker
        self._valid = valid
        self._unloaded = False
        tracker.live += 1
        tracker.high_water = max(tracker.high_water, tracker.live)

    @property
    def page_no(self) -> int:
        return self._page_no

    def get_text_in_rect(self, bbox):
        return f"backend page {self.page_no}"

    def get_segmented_page(self):
        return None

    def get_text_cells(self):
        return []

    def get_bitmap_rects(self, scale: float = 1):
        return []

    def get_page_image(self, scale: float = 1, cropbox=None):
        self._tracker.rendered_scales.append(scale)
        image = Image.new(
            "RGB", (int(100 * scale), int(100 * scale)), (self.page_no, 0, 0)
        )
        if cropbox is not None:
            bbox = cropbox.to_top_left_origin(page_height=100).scaled(scale)
            return image.crop(bbox.as_tuple())
        return image

    def get_size(self) -> Size:
        return Size(width=100, height=100)

    def is_valid(self) -> bool:
        return self._valid

    def unload(self) -> None:
        if not self._unloaded:
            self._unloaded = True
            self._tracker.live -= 1


class _StreamingBackend(PdfDocumentBackend):
    supports_random_page_access = False

    def __init__(
        self,
        page_nos: list[int],
        tracker: _Tracker,
        failed_page_nos: set[int] | None = None,
    ) -> None:
        self._page_nos = page_nos
        self._tracker = tracker
        self._failed_page_nos = failed_page_nos or set()

    def is_valid(self) -> bool:
        return True

    def load_page(self, page_no: int) -> PdfPageBackend:
        raise AssertionError("streaming VLM must not call load_page()")

    def page_count(self) -> int:
        return max(self._page_nos)

    def iter_pages(self):
        for page_no in self._page_nos:
            yield _PageBackend(
                page_no, self._tracker, valid=page_no not in self._failed_page_nos
            )

    def unload(self) -> None:
        return None


class _RandomAccessBackend(_StreamingBackend):
    supports_random_page_access = True

    def __init__(
        self,
        page_nos: list[int],
        tracker: _Tracker,
        failed_page_nos: set[int] | None = None,
    ) -> None:
        super().__init__(page_nos, tracker, failed_page_nos)
        self.load_calls: list[int] = []

    def load_page(self, page_no: int) -> PdfPageBackend:
        self.load_calls.append(page_no)
        return _PageBackend(
            page_no + 1,
            self._tracker,
            valid=page_no + 1 not in self._failed_page_nos,
        )

    def iter_pages(self):
        raise AssertionError("random-access VLM must use load_page()")


class _PredictDoctags:
    def __init__(self, tag: str = "text") -> None:
        self._tag = tag

    def __call__(self, conv_res, pages):
        for page in pages:
            assert page.image is not None
            page.predictions = PagePredictions(
                vlm_response=VlmPrediction(
                    text=(
                        f"<doctag><{self._tag}><loc_10><loc_10><loc_90><loc_90>"
                        f"model page {page.page_no}</{self._tag}></doctag>"
                    )
                )
            )
            yield page


class _CapturePictureCrop:
    elements_batch_size = 1
    progress_step = EnrichmentStep.OTHER
    expansion_factor = 0.0
    images_scale = 1.5
    prepare_element = BaseItemAndImageEnrichmentModel.prepare_element

    def __init__(self) -> None:
        self.image_sizes: list[tuple[int, int]] = []

    def is_processable(self, doc, element) -> bool:
        return isinstance(element, PictureItem)

    def __call__(self, doc, element_batch):
        for element in element_batch:
            self.image_sizes.append(element.image.size)
            yield element


def _run_pipeline(
    *,
    page_nos: list[int],
    force_backend_text: bool,
    generate_page_images: bool,
    generate_picture_images: bool,
    tag: str = "text",
    random_access: bool = False,
    failed_page_nos: set[int] | None = None,
    document_timeout: float | None = None,
    progress: ProgressReporter | None = None,
    do_chart_extraction: bool = False,
    enrichment_model: _CapturePictureCrop | None = None,
    drop_picture_images: bool = False,
):
    tracker = _Tracker()
    backend = (
        _RandomAccessBackend(page_nos, tracker, failed_page_nos)
        if random_access
        else _StreamingBackend(page_nos, tracker, failed_page_nos)
    )
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        document_timeout=document_timeout,
        force_backend_text=force_backend_text,
        generate_page_images=generate_page_images,
        generate_picture_images=generate_picture_images,
        images_scale=1.0,
        do_picture_classification=False,
        do_picture_description=False,
        do_chart_extraction=do_chart_extraction,
        vlm_options=InlineVlmOptions(
            prompt="",
            repo_id="test",
            response_format=ResponseFormat.DOCTAGS,
            inference_framework=InferenceFramework.TRANSFORMERS,
        ),
    )
    pipeline.force_backend_text = force_backend_text
    pipeline.build_pipe = [_PredictDoctags(tag)]
    pipeline.enrichment_pipe = (
        [enrichment_model] if enrichment_model is not None else []
    )
    if drop_picture_images:
        finalize = pipeline._finalize_page_document

        def finalize_without_embedded_images(conv_res, page):
            document = finalize(conv_res, page)
            for picture in document.pictures:
                picture.image = None
            return document

        pipeline._finalize_page_document = finalize_without_embedded_images
    conv_res = SimpleNamespace(
        input=SimpleNamespace(
            _backend=backend,
            file=PurePath("test.pdf"),
            limits=DocumentLimits(page_range=(5, 9)),
            page_count=9,
        ),
        errors=[],
        document=DoclingDocument(name=""),
        pages=[],
        status=ConversionStatus.STARTED,
        timings={},
        _progress=progress or ProgressReporter(),
    )
    pipeline._build_document(conv_res)
    return conv_res, tracker, backend


def test_vlm_streams_out_of_order_pages_and_releases_each_batch(monkeypatch) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 3)

    conv_res, tracker, _backend = _run_pipeline(
        page_nos=[2, 9, 5, 7, 6, 8],
        force_backend_text=True,
        generate_page_images=False,
        generate_picture_images=False,
    )

    assert [page.page_no for page in conv_res.pages] == [5, 6, 7, 8, 9]
    assert sorted(conv_res.document.pages) == [5, 6, 7, 8, 9]
    assert {
        item.prov[0].page_no: item.text
        for item, _level in conv_res.document.iterate_items()
        if isinstance(item, TextItem) and item.prov
    } == {page_no: f"backend page {page_no}" for page_no in range(5, 10)}
    assert tracker.live == 0
    assert tracker.high_water <= 3
    assert all(
        page._backend is None and not page._image_cache for page in conv_res.pages
    )
    assert all(page.image is None for page in conv_res.document.pages.values())


def test_vlm_enriches_picture_crop_before_releasing_page() -> None:
    model = _CapturePictureCrop()
    conv_res, tracker, _backend = _run_pipeline(
        page_nos=[5, 6],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        tag="picture",
        enrichment_model=model,
        drop_picture_images=True,
    )

    assert tracker.live == 0
    assert conv_res.document.pictures
    assert [picture.prov[0].page_no for picture in conv_res.document.pictures] == [
        5,
        6,
    ]
    assert all(
        page._backend is None and not page._image_cache for page in conv_res.pages
    )
    assert model.image_sizes == [(24, 24), (24, 24)]
    assert 1.5 in tracker.rendered_scales


def test_vlm_page_events_cover_the_per_page_picture_enrichment() -> None:
    events: list[ConversionProgressEvent] = []
    _run_pipeline(
        page_nos=[5, 6],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        tag="picture",
        enrichment_model=_CapturePictureCrop(),
        progress=ProgressReporter([events.append]),
    )

    # Pictures are enriched page by page before the page is reported, so the
    # page count covers that work and no per-page item counts are sent.
    assert not any(isinstance(ev, EnrichmentProgress) for ev in events)
    pages = [ev for ev in events if isinstance(ev, PageCompletedProgress)]
    assert len(pages) == len(events)
    assert {ev.page_no for ev in pages if ev.success} == {5, 6}


def test_vlm_does_not_render_enrichment_scale_without_pictures() -> None:
    model = _CapturePictureCrop()
    conv_res, _tracker, backend = _run_pipeline(
        page_nos=[5],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        enrichment_model=model,
    )

    assert not conv_res.document.pictures
    assert model.image_sizes == []
    assert not conv_res.pages[0]._image_cache
    assert 1.5 not in backend._tracker.rendered_scales


def test_vlm_uses_indexed_loading_for_random_access_backends(monkeypatch) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 2)

    conv_res, tracker, backend = _run_pipeline(
        page_nos=list(range(1, 10)),
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        random_access=True,
    )

    assert isinstance(backend, _RandomAccessBackend)
    assert backend.load_calls == [4, 5, 6, 7, 8]
    assert [page.page_no for page in conv_res.pages] == [5, 6, 7, 8, 9]
    assert tracker.live == 0
    assert tracker.high_water <= 2


def test_vlm_preserves_successes_around_a_failed_page(monkeypatch) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 2)

    conv_res, tracker, _backend = _run_pipeline(
        page_nos=[9, 5, 7, 6, 8],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        failed_page_nos={7},
    )

    assert [page.page_no for page in conv_res.pages] == [5, 6, 8, 9]
    assert sorted(conv_res.document.pages) == [5, 6, 8, 9]
    assert [(error.page_no, error.category) for error in conv_res.errors] == [
        (7, FailureCategory.BACKEND_FAILURE)
    ]
    assert (
        VlmPipeline._determine_status(VlmPipeline.__new__(VlmPipeline), conv_res)
        == ConversionStatus.PARTIAL_SUCCESS
    )
    assert tracker.live == 0


def test_vlm_timeout_stops_iteration_and_releases_live_pages(monkeypatch) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 2)

    conv_res, tracker, _backend = _run_pipeline(
        page_nos=[9, 5, 7, 6, 8],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        document_timeout=0.0,
    )

    assert [page.page_no for page in conv_res.pages] == [5, 9]
    assert len(conv_res.errors) == 1
    assert conv_res.errors[0].category == FailureCategory.TIMEOUT
    assert conv_res.status == ConversionStatus.PARTIAL_SUCCESS
    assert tracker.live == 0


def test_vlm_reports_each_page_once_including_failed_and_timed_out(
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 2)
    events: list[PageCompletedProgress] = []

    _run_pipeline(
        page_nos=[9, 5, 7, 6, 8],
        force_backend_text=False,
        generate_page_images=False,
        generate_picture_images=False,
        failed_page_nos={5},
        document_timeout=0.0,
        progress=ProgressReporter([events.append]),
    )

    assert {ev.page_no: ev.success for ev in events} == {
        5: False,
        9: True,
        7: True,
        6: False,
        8: False,
    }
    assert [ev.completed_pages for ev in events] == [1, 2, 3, 4, 5]
    assert {ev.total_pages for ev in events} == {5}


def test_vlm_text_response_keeps_absolute_page_number_after_concatenation() -> None:
    tracker = _Tracker()
    page = Page(
        page_no=5,
        size=Size(width=100, height=100),
        predictions=PagePredictions(vlm_response=VlmPrediction(text="# Page five")),
    )
    page._backend = _PageBackend(5, tracker)
    page._default_image_scale = 1.0
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        generate_page_images=False,
        generate_picture_images=False,
        images_scale=1.0,
        do_picture_classification=False,
        do_picture_description=False,
        do_chart_extraction=False,
        vlm_options=InlineVlmOptions(
            prompt="",
            repo_id="test",
            response_format=ResponseFormat.MARKDOWN,
            inference_framework=InferenceFramework.TRANSFORMERS,
        ),
    )
    pipeline.force_backend_text = False
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")), errors=[]
    )

    page_document = pipeline._finalize_page_document(conv_res, page)
    document = pipeline._concatenate_page_documents([(5, page_document)])
    pipeline._release_page_resources(page)

    assert sorted(document.pages) == [5]
    assert document.texts[0].text == "Page five"
    assert document.texts[0].prov[0].page_no == 5
    assert tracker.live == 0


def test_vlm_owns_requested_page_and_picture_images_after_release(
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings.perf, "page_batch_size", 1)

    conv_res, tracker, _backend = _run_pipeline(
        page_nos=[5, 6],
        force_backend_text=False,
        generate_page_images=True,
        generate_picture_images=True,
        tag="picture",
    )

    assert tracker.live == 0
    assert all(
        page._backend is None and not page._image_cache for page in conv_res.pages
    )
    assert all(page.image is not None for page in conv_res.document.pages.values())
    assert conv_res.document.pictures
    assert all(picture.image is not None for picture in conv_res.document.pictures)


def test_chandra_page_assembly_preserves_source_provenance_and_reports_bad_responses():
    tracker = _Tracker()
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        generate_page_images=True,
        generate_picture_images=False,
        images_scale=1.0,
        do_picture_classification=False,
        do_picture_description=False,
        do_chart_extraction=False,
        vlm_options=InlineVlmOptions(
            prompt="",
            repo_id="test",
            response_format=ResponseFormat.CHANDRA_HTML,
            inference_framework=InferenceFramework.TRANSFORMERS,
        ),
    )
    pipeline.force_backend_text = False
    conv_res = SimpleNamespace(
        input=SimpleNamespace(file=PurePath("test.pdf")),
        errors=[],
        pages=[],
        status=ConversionStatus.STARTED,
    )
    page_documents = []
    for page_no, content in [
        (
            5,
            '<div data-label="Figure" data-bbox="0 0 800 800"><img alt="Chart"><p>Picture text</p><table><tr><td><b>Cell</b></td></tr></table></div><div data-label="Page-Footer" data-bbox="0 900 1000 1000">Footer</div>',
        ),
        (6, "A prose response instead of a transcription."),
    ]:
        page = Page(
            page_no=page_no,
            size=Size(width=100, height=100),
            predictions=PagePredictions(vlm_response=VlmPrediction(text=content)),
        )
        page._backend = _PageBackend(page_no, tracker)
        page._default_image_scale = 1.0
        conv_res.pages.append(page)
        page_documents.append(
            (page_no, pipeline._finalize_page_document(conv_res, page))
        )
        pipeline._release_page_resources(page)
    document = pipeline._concatenate_page_documents(page_documents)
    assert sorted(document.pages) == [5, 6]
    assert all(item.prov[0].page_no == 5 for item in document.texts if item.prov)
    assert all(
        not item.prov
        for item in document.texts
        if item.text in {"Picture text", "Cell"}
    )
    assert document.pictures[0].prov[0].page_no == 5
    assert document.pictures[0].get_image(document) is not None
    assert [(error.page_no, error.category) for error in conv_res.errors] == [
        (6, FailureCategory.INFERENCE_FAILURE)
    ]
    assert pipeline._determine_status(conv_res) == ConversionStatus.PARTIAL_SUCCESS
    assert tracker.live == 0


_PICTURE = "<picture><loc_10><loc_10><loc_90><loc_90></picture>"
_SMALL_PICTURE = "<picture><loc_10><loc_10><loc_20><loc_20></picture>"
_TEXT = "<text><loc_10><loc_100><loc_90><loc_120>Some text</text>"


class _PredictPages:
    """Predict the given DocTags content for each page number, page by page."""

    def __init__(self, contents: dict[int, str]) -> None:
        self._contents = contents

    def __call__(self, conv_res, pages):
        for page in pages:
            page.predictions = PagePredictions(
                vlm_response=VlmPrediction(
                    text=f"<doctag>{self._contents[page.page_no]}</doctag>"
                )
            )
            yield page


class _DescriptionOptions(PictureDescriptionBaseOptions):
    kind: ClassVar[str] = "streaming-test"


class _DescribePictures(PictureDescriptionBaseModel):
    """Describe a picture with its page number, which the test backend draws."""

    def __init__(self, log: list, *, batch_size: int, fail: bool = False) -> None:
        super().__init__(
            enabled=True,
            enable_remote_services=False,
            artifacts_path=None,
            options=_DescriptionOptions(
                batch_size=batch_size, scale=1.0, picture_area_threshold=0.01
            ),
            accelerator_options=AcceleratorOptions(),
        )
        self._log = log
        self._fail = fail

    @classmethod
    def get_options_type(cls) -> type[PictureDescriptionBaseOptions]:
        return _DescriptionOptions

    def _annotate_images(self, images: Iterable[Image.Image]) -> Iterable[str]:
        page_nos = [image.getpixel((0, 0))[0] for image in images]
        if not page_nos:
            return
        self._log.append(("describe", page_nos))
        if self._fail:
            raise RuntimeError("inference failed")
        for page_no in page_nos:
            yield f"picture on page {page_no}"


class _DescribeWithCustomCall(_DescribePictures):
    def __call__(self, doc, element_batch):
        yield from super().__call__(doc, element_batch)


def _describe_pages(
    monkeypatch,
    contents: dict[int, str],
    enrichment_pipe: list,
    log: list,
    *,
    page_batch_size: int,
):
    """Build pages 5 to 9 and log page events next to the inference calls."""
    monkeypatch.setattr(settings.perf, "page_batch_size", page_batch_size)
    tracker = _Tracker()
    pipeline = VlmPipeline.__new__(VlmPipeline)
    pipeline.pipeline_options = SimpleNamespace(
        document_timeout=None,
        generate_page_images=False,
        generate_picture_images=False,
        images_scale=1.0,
        do_picture_classification=False,
        do_picture_description=True,
        do_chart_extraction=False,
        vlm_options=InlineVlmOptions(
            prompt="",
            repo_id="test",
            response_format=ResponseFormat.DOCTAGS,
            inference_framework=InferenceFramework.TRANSFORMERS,
        ),
    )
    pipeline.force_backend_text = False
    pipeline.build_pipe = [_PredictPages(contents)]
    pipeline.enrichment_pipe = enrichment_pipe
    finalize = pipeline._finalize_page_document

    def finalize_without_embedded_images(conv_res, page):
        # Without an embedded image, the crop must come from the page backend.
        document = finalize(conv_res, page)
        for picture in document.pictures:
            picture.image = None
        return document

    pipeline._finalize_page_document = finalize_without_embedded_images
    conv_res = SimpleNamespace(
        input=SimpleNamespace(
            _backend=_StreamingBackend(list(contents), tracker),
            file=PurePath("test.pdf"),
            limits=DocumentLimits(page_range=(5, 9)),
            page_count=9,
        ),
        errors=[],
        document=DoclingDocument(name=""),
        pages=[],
        status=ConversionStatus.STARTED,
        timings={},
        _progress=ProgressReporter(
            [lambda event: log.append(("completed", event.page_no))]
        ),
    )
    try:
        pipeline._build_document(conv_res)
    finally:
        assert tracker.live == 0
        assert tracker.high_water <= page_batch_size
    return conv_res


def _descriptions(document: DoclingDocument) -> list[tuple[int, str | None]]:
    return [
        (
            picture.prov[0].page_no,
            picture.meta.description.text
            if picture.meta and picture.meta.description
            else None,
        )
        for picture in document.pictures
    ]


@pytest.mark.parametrize(
    "page_batch_size, batch_size, expected_groups",
    [
        (5, 2, [[5, 6], [7, 8], [9]]),
        # A page batch releases its backends, so a group never goes across it.
        (2, 8, [[5, 6], [7, 8], [9]]),
        (4, 3, [[5, 6, 7], [8], [9]]),
    ],
)
def test_vlm_batches_picture_descriptions_across_pages(
    monkeypatch, page_batch_size, batch_size, expected_groups
) -> None:
    log: list = []
    conv_res = _describe_pages(
        monkeypatch,
        dict.fromkeys(range(5, 10), _PICTURE),
        [_DescribePictures(log, batch_size=batch_size)],
        log,
        page_batch_size=page_batch_size,
    )

    expected_log: list = []
    for group in expected_groups:
        expected_log.append(("describe", group))
        expected_log.extend(("completed", page_no) for page_no in group)
    assert log == expected_log
    assert _descriptions(conv_res.document) == [
        (page_no, f"picture on page {page_no}") for page_no in range(5, 10)
    ]


def test_vlm_reports_pages_in_order_around_a_cross_page_batch(monkeypatch) -> None:
    log: list = []
    _describe_pages(
        monkeypatch,
        {5: _TEXT, 6: _PICTURE, 7: _TEXT, 8: _PICTURE, 9: _TEXT},
        [_DescribePictures(log, batch_size=2)],
        log,
        page_batch_size=5,
    )

    # Page 5 does not wait for inference. Page 7 has no pictures, but it stays
    # behind page 6.
    assert log == [
        ("completed", 5),
        ("describe", [6, 8]),
        ("completed", 6),
        ("completed", 7),
        ("completed", 8),
        ("completed", 9),
    ]


def test_vlm_completes_a_page_after_its_last_picture(monkeypatch) -> None:
    log: list = []
    _describe_pages(
        monkeypatch,
        {5: _PICTURE, 6: _PICTURE * 4, 7: _TEXT, 8: _PICTURE, 9: _SMALL_PICTURE},
        [_DescribePictures(log, batch_size=2)],
        log,
        page_batch_size=5,
    )

    assert log == [
        ("describe", [5, 6]),
        ("completed", 5),
        ("describe", [6, 6]),
        ("describe", [6, 8]),
        ("completed", 6),
        ("completed", 7),
        ("completed", 8),
        ("completed", 9),
    ]


def test_vlm_filtered_pictures_do_not_use_batch_slots(monkeypatch) -> None:
    log: list = []
    conv_res = _describe_pages(
        monkeypatch,
        {
            5: _PICTURE,
            6: _SMALL_PICTURE,
            7: _SMALL_PICTURE + _PICTURE,
            8: _SMALL_PICTURE,
            9: _PICTURE,
        },
        [_DescribePictures(log, batch_size=3)],
        log,
        page_batch_size=5,
    )

    assert [entry for entry in log if entry[0] == "describe"] == [
        ("describe", [5, 7, 9])
    ]
    assert _descriptions(conv_res.document) == [
        (5, "picture on page 5"),
        (6, None),
        (7, None),
        (7, "picture on page 7"),
        (8, None),
        (9, "picture on page 9"),
    ]


@pytest.mark.parametrize("case", ["other_stage", "classifier", "custom_call"])
def test_vlm_keeps_page_local_descriptions_when_batching_is_unsafe(
    monkeypatch, case
) -> None:
    log: list = []
    enrichment_pipe: list = [_DescribePictures(log, batch_size=5)]
    if case == "other_stage":
        enrichment_pipe.append(_CapturePictureCrop())
    elif case == "classifier":
        classifier = DocumentPictureClassifier.__new__(DocumentPictureClassifier)
        classifier.enabled = True
        monkeypatch.setattr(
            DocumentPictureClassifier,
            "__call__",
            lambda self, doc, element_batch: iter(element_batch),
        )
        enrichment_pipe.insert(0, classifier)
    else:
        enrichment_pipe = [_DescribeWithCustomCall(log, batch_size=5)]

    _describe_pages(
        monkeypatch,
        dict.fromkeys(range(5, 10), _PICTURE),
        enrichment_pipe,
        log,
        page_batch_size=5,
    )

    assert log == [
        entry
        for page_no in range(5, 10)
        for entry in (("describe", [page_no]), ("completed", page_no))
    ]


def test_vlm_cross_page_batches_do_not_change_the_document(monkeypatch) -> None:
    contents = {
        5: _TEXT + _PICTURE,
        6: _SMALL_PICTURE,
        7: _PICTURE * 3 + _TEXT,
        8: _TEXT,
        9: _PICTURE,
    }
    disabled_classifier = DocumentPictureClassifier.__new__(DocumentPictureClassifier)
    disabled_classifier.enabled = False
    page_local, batched = (
        _describe_pages(
            monkeypatch,
            contents,
            [disabled_classifier, model_type([], batch_size=4)],
            [],
            page_batch_size=5,
        ).document
        for model_type in (_DescribeWithCustomCall, _DescribePictures)
    )

    assert batched.export_to_dict() == page_local.export_to_dict()


def test_vlm_failed_cross_page_batch_reports_no_waiting_page(monkeypatch) -> None:
    log: list = []
    with pytest.raises(RuntimeError, match="inference failed"):
        _describe_pages(
            monkeypatch,
            {5: _TEXT, 6: _PICTURE, 7: _PICTURE, 8: _TEXT, 9: _TEXT},
            [_DescribePictures(log, batch_size=2, fail=True)],
            log,
            page_batch_size=5,
        )

    assert log == [("completed", 5), ("describe", [6, 7])]
