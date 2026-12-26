# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from docling.backend.docling_parse_backend import (
    ThreadedDoclingParseDocumentBackend,
    ThreadedDoclingParsePageBackend,
)
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.backend_options import (
    PdfBackendOptions,
    ThreadedDoclingParseBackendOptions,
)
from docling.datamodel.base_models import ConversionStatus, InputFormat, Page
from docling.datamodel.document import ConversionResult, InputDocument
from docling.datamodel.pipeline_options import (
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import (
    RunContext,
    StandardPdfPipeline,
    ThreadedItem,
    ThreadedPipelineStage,
    ThreadedQueue,
)

_TEST_FILES = [
    "tests/data/pdf/sources/2203.01017v2.pdf",
    "tests/data/pdf/sources/2206.01062.pdf",
    "tests/data/pdf/sources/2305.03393v1.pdf",
]
_SINGLE_FILE = "tests/data/pdf/sources/2206.01062.pdf"

pytestmark = pytest.mark.ml_pdf_model


def _make_threaded_converter(**kwargs) -> DocumentConverter:
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=StandardPdfPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False,
                    do_ocr=False,
                    **kwargs,
                ),
            )
        }
    )


def test_threaded_pipeline_multiple_documents():
    converter = _make_threaded_converter()
    converter.initialize_pipeline(InputFormat.PDF)

    results = list(converter.convert_all(_TEST_FILES, raises_on_error=True))

    assert len(results) == len(_TEST_FILES)
    assert all(r.status == ConversionStatus.SUCCESS for r in results)


def test_threaded_pipeline_with_pypdfium_backend():
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=StandardPdfPipeline,
                backend=PyPdfiumDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False,
                    do_ocr=False,
                ),
            )
        }
    )
    converter.initialize_pipeline(InputFormat.PDF)

    for i in range(3):
        result = converter.convert(_SINGLE_FILE)
        assert result.status == ConversionStatus.SUCCESS, f"iteration {i} failed"


def test_threaded_docling_parse_table_matches_pypdfium(tmp_path: Path):
    """Both PDF backends must preserve the table from issue #3512."""
    pdf_path = tmp_path / "table_repro.pdf"
    rows = [
        ["Area of expertise", "Product Management", "Product Marketing"],
        ["Document Cloud", "Vamsi Vutukuru", "Nora Yau"],
        ["Acrobat", "Alex Chen", "Maria Lopez"],
        ["Sign", "Sam Patel", "Lena Frei"],
    ]

    figure = Figure(figsize=(8.27, 11.69))
    axis = figure.subplots()
    axis.axis("off")
    axis.text(
        0.5,
        0.95,
        "Contacts available for customer meetings",
        ha="center",
        fontsize=14,
    )
    table = axis.table(
        cellText=rows[1:],
        colLabels=rows[0],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)
    figure.savefig(pdf_path)

    documents = []
    backend_configs = [
        (PyPdfiumDocumentBackend, PdfBackendOptions()),
        (
            ThreadedDoclingParseDocumentBackend,
            ThreadedDoclingParseBackendOptions(parser_threads=1),
        ),
    ]
    for backend, backend_options in backend_configs:
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=StandardPdfPipeline,
                    backend=backend,
                    backend_options=backend_options,
                    pipeline_options=ThreadedPdfPipelineOptions(do_ocr=False),
                )
            }
        )
        result = converter.convert(pdf_path)

        assert result.status == ConversionStatus.SUCCESS
        documents.append(result.document)

    expected_cells = [cell for row in rows for cell in row]
    for document in documents:
        assert len(document.tables) == 1
        assert len(document.texts) == 1
        assert [
            cell.text.strip() for cell in document.tables[0].data.table_cells
        ] == expected_cells

    pypdfium_document, threaded_document = documents
    assert pypdfium_document.tables[0].data.num_rows == (
        threaded_document.tables[0].data.num_rows
    )
    assert pypdfium_document.tables[0].data.num_cols == (
        threaded_document.tables[0].data.num_cols
    )


def test_threaded_pipeline_page_range():
    converter = _make_threaded_converter()

    result = converter.convert(
        _SINGLE_FILE,
        raises_on_error=True,
        page_range=(2, 4),
    )

    assert result.status == ConversionStatus.SUCCESS
    assert [p.page_no for p in result.pages] == [2, 3, 4]


def test_threaded_pipeline_keeps_backend_for_embedded_picture_images():
    converter = _make_threaded_converter(use_embedded_picture_images=True)
    converter.initialize_pipeline(InputFormat.PDF)
    pipeline = converter._get_pipeline(InputFormat.PDF)

    assert pipeline is not None
    assert pipeline.keep_backend is True


def test_threaded_pipeline_drops_page_backends_when_kept_for_enrichment():
    """Enrichment options set keep_backend; the returned result must still not
    hold the native page backends after the conversion finishes."""
    converter = _make_threaded_converter()
    converter.initialize_pipeline(InputFormat.PDF)
    pipeline = converter._get_pipeline(InputFormat.PDF)
    assert pipeline is not None
    pipeline.keep_backend = True

    result = converter.convert(_SINGLE_FILE, raises_on_error=True, page_range=(1, 2))

    assert result.status == ConversionStatus.SUCCESS
    assert len(result.pages) == 2
    assert all(page._backend is None for page in result.pages)


def test_threaded_pipeline_cancels_backend_before_joining_producer() -> None:
    producing = threading.Event()
    cancelled = threading.Event()
    producer_exited = threading.Event()

    class BlockingBackend(ThreadedDoclingParseDocumentBackend):
        def iter_pages(self) -> Iterator[ThreadedDoclingParsePageBackend]:
            producing.set()
            assert cancelled.wait(timeout=5)
            producer_exited.set()
            yield from ()

        def cancel(self) -> None:
            assert producing.wait(timeout=5)
            super().cancel()
            cancelled.set()

    class PipelineWithoutModels(StandardPdfPipeline):
        def _init_models(self) -> None:
            pass

        def _create_run_ctx(self) -> RunContext:
            stage = ThreadedPipelineStage(
                name="passthrough",
                model=lambda _result, pages: pages,
                batch_size=1,
                batch_timeout=0.05,
                queue_max_size=1,
            )
            output = ThreadedQueue(1)
            stage.add_output_queue(output)
            return RunContext(stages=[stage], first_stage=stage, output_queue=output)

    in_doc = InputDocument(
        path_or_stream=Path(_SINGLE_FILE),
        format=InputFormat.PDF,
        backend=BlockingBackend,
    )
    backend = in_doc._backend
    assert isinstance(backend, BlockingBackend)
    pipeline = PipelineWithoutModels(
        ThreadedPdfPipelineOptions(
            document_timeout=0.0, stage_shutdown_timeout_seconds=1.0
        )
    )
    try:
        result = pipeline._build_document(ConversionResult(input=in_doc))
        assert result.has_timeout_errors()
        assert producer_exited.is_set()
    finally:
        cancelled.set()
        backend.unload()


def test_threaded_pipeline_bounds_pages_in_flight():
    """No more than `max_pages_in_flight` pages are between preprocessing and
    release at once, and every page still comes out."""
    in_flight = 0
    peak = 0
    lock = threading.Lock()

    class CountingPipeline(StandardPdfPipeline):
        def _init_models(self) -> None:
            super()._init_models()
            preprocess = self.preprocessing_model

            def counted_preprocess(conv_res, pages):
                nonlocal in_flight, peak
                pages = list(pages)
                with lock:
                    in_flight += len(pages)
                    peak = max(peak, in_flight)
                return preprocess(conv_res, pages)

            self.preprocessing_model = counted_preprocess

        def _release_page_resources(self, item: ThreadedItem) -> None:
            nonlocal in_flight
            with lock:
                in_flight -= 1
            super()._release_page_resources(item)

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=CountingPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False,
                    do_ocr=False,
                    max_pages_in_flight=2,
                ),
            )
        }
    )

    result = converter.convert(_SINGLE_FILE, raises_on_error=True)

    assert result.status == ConversionStatus.SUCCESS
    assert [p.page_no for p in result.pages] == list(range(1, 10))
    assert 1 <= peak <= 2


def test_threaded_pipeline_timeout_while_waiting_for_a_page_slot():
    """A producer blocked on a full in-flight limit stops when the document times out."""
    release = threading.Event()

    class HangingLayoutPipeline(StandardPdfPipeline):
        def _init_models(self) -> None:
            super()._init_models()
            layout = self.layout_model

            def hang_then_layout(conv_res, pages):
                release.wait()
                return layout(conv_res, pages)

            self.layout_model = hang_then_layout

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=HangingLayoutPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False,
                    do_ocr=False,
                    max_pages_in_flight=1,
                    document_timeout=3.0,
                    stage_shutdown_timeout_seconds=1.0,
                ),
            )
        }
    )
    try:
        result = converter.convert(
            _SINGLE_FILE, raises_on_error=False, page_range=(1, 3)
        )
        assert result.status != ConversionStatus.SUCCESS
        assert not any(
            t.name.startswith("PageProducer") and t.is_alive()
            for t in threading.enumerate()
        )
    finally:
        release.set()


@pytest.mark.parametrize(("batch_size", "expected"), [(1, 8), (4, 8), (64, 128)])
def test_default_max_pages_in_flight(batch_size: int, expected: int):
    pipeline = StandardPdfPipeline.__new__(StandardPdfPipeline)
    pipeline.pipeline_options = ThreadedPdfPipelineOptions(
        ocr_batch_size=batch_size,
        layout_batch_size=batch_size,
        table_batch_size=batch_size,
    )

    assert pipeline._max_pages_in_flight() == expected


def test_threaded_pipeline_failed_pages_free_their_page_slot():
    """Failed pages release their in-flight slot, so the next pages still run."""

    class FailingLayoutPipeline(StandardPdfPipeline):
        def _init_models(self) -> None:
            super()._init_models()

            def fail_layout(conv_res, pages):
                raise RuntimeError("layout failed")

            self.layout_model = fail_layout

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=FailingLayoutPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False,
                    do_ocr=False,
                    max_pages_in_flight=1,
                    document_timeout=20.0,
                    stage_shutdown_timeout_seconds=1.0,
                ),
            )
        }
    )

    result = converter.convert(_SINGLE_FILE, raises_on_error=False, page_range=(1, 3))

    assert result.status == ConversionStatus.FAILURE
    assert not result.has_timeout_errors()


def test_threaded_pipeline_stage_shutdown_timeout():
    """A stage stuck in a blocking model call is abandoned after
    `shutdown_timeout`, not the hardcoded 15s the pipeline used to have."""
    entered = threading.Event()
    release = threading.Event()

    class SlowModel:
        def __call__(self, conv_res, pages):
            entered.set()
            release.wait()
            return pages

    stage = ThreadedPipelineStage(
        name="slow",
        model=SlowModel(),
        batch_size=1,
        batch_timeout=0.05,
        queue_max_size=10,
        shutdown_timeout=1.0,
    )
    stage.start()
    try:
        stage.input_queue.put(
            ThreadedItem(payload=Page(page_no=1), run_id=1, page_no=1, conv_res=None)
        )
        assert entered.wait(timeout=5.0), "stage never entered the blocking call"

        start = time.monotonic()
        stage.stop()
        elapsed = time.monotonic() - start

        assert 1.0 <= elapsed < 5.0
        assert all(thread.is_alive() for thread in stage._threads)
    finally:
        release.set()
        for thread in stage._threads:
            thread.join(timeout=5.0)


def test_threaded_pipeline_model_raises_timeout():
    """A model's own TimeoutError fails the page instead of being retried forever."""

    class TimingOutModel:
        def __call__(self, conv_res, pages):
            raise TimeoutError("remote model timed out")

    output = ThreadedQueue(10)
    with ThreadPoolExecutor(max_workers=1) as executor:
        stage = ThreadedPipelineStage(
            name="timing_out",
            model=TimingOutModel(),
            batch_size=1,
            batch_timeout=0.05,
            queue_max_size=10,
            model_executor=executor,
        )
        stage.add_output_queue(output)
        stage.start()
        try:
            stage.input_queue.put(
                ThreadedItem(
                    payload=Page(page_no=1), run_id=1, page_no=1, conv_res=None
                )
            )
            processed = output.get_batch(1, timeout=5.0)
        finally:
            stage.stop()

    assert len(processed) == 1
    assert processed[0].is_failed
    assert isinstance(processed[0].error, TimeoutError)


_MODEL_ATTRS = {
    "ocr": "ocr_model",
    "layout": "layout_model",
    "layout_postprocess": "layout_postprocessing_model",
    "table": "table_model",
    "assemble": "assemble_model",
}


class _InterceptedModel:
    """Calls `before_call(stage)` and then the wrapped model; other attributes are forwarded."""

    def __init__(self, stage, model, before_call):
        self._stage = stage
        self._model = model
        self._before_call = before_call

    def __call__(self, conv_res, pages):
        self._before_call(self._stage)
        return self._model(conv_res, pages)

    def __getattr__(self, name):
        return getattr(self._model, name)


def _intercepting_converter(before_call, **options) -> DocumentConverter:
    class InterceptingPipeline(StandardPdfPipeline):
        def _init_models(self) -> None:
            super()._init_models()
            for stage, attr in _MODEL_ATTRS.items():
                model = getattr(self, attr)
                setattr(self, attr, _InterceptedModel(stage, model, before_call))

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=InterceptingPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False, do_ocr=False, **options
                ),
            )
        }
    )


def test_threaded_pipeline_reuses_model_threads_across_documents():
    """Regression test for #2788."""
    threads_by_stage: dict[str, set[threading.Thread]] = {}

    def record(stage):
        threads_by_stage.setdefault(stage, set()).add(threading.current_thread())

    converter = _intercepting_converter(record)
    for _ in range(2):
        result = converter.convert(
            _SINGLE_FILE, raises_on_error=True, page_range=(1, 2)
        )
        assert result.status == ConversionStatus.SUCCESS

    assert set(threads_by_stage) == set(_MODEL_ATTRS)
    for stage, threads in threads_by_stage.items():
        assert len(threads) == 1, stage
        assert next(iter(threads)).name.startswith("Model-"), stage


def test_threaded_pipeline_recovers_after_a_model_error():
    calls = 0

    def fail_first_layout_call(stage):
        nonlocal calls
        if stage == "layout":
            calls += 1
            if calls == 1:
                raise RuntimeError("layout failed")

    converter = _intercepting_converter(fail_first_layout_call)
    failed = converter.convert(_SINGLE_FILE, raises_on_error=False, page_range=(1, 1))
    assert failed.status != ConversionStatus.SUCCESS

    result = converter.convert(_SINGLE_FILE, raises_on_error=True, page_range=(1, 1))
    assert result.status == ConversionStatus.SUCCESS


def test_threaded_pipeline_recovers_after_a_hung_model():
    release = threading.Event()
    calls = 0

    def hang_first_layout_call(stage):
        nonlocal calls
        if stage == "layout":
            calls += 1
            if calls == 1:
                release.wait()

    converter = _intercepting_converter(
        hang_first_layout_call,
        document_timeout=10.0,
        stage_shutdown_timeout_seconds=1.0,
    )
    try:
        timed_out = converter.convert(
            _SINGLE_FILE, raises_on_error=False, page_range=(1, 1)
        )
        assert timed_out.status != ConversionStatus.SUCCESS
        assert calls == 1, "first run timed out before it reached the layout call"

        result = converter.convert(
            _SINGLE_FILE, raises_on_error=True, page_range=(1, 1)
        )
        assert result.status == ConversionStatus.SUCCESS
    finally:
        release.set()


def test_threaded_pipeline_parallel_conversions_use_separate_model_threads():
    both_in_layout = threading.Barrier(2, timeout=60)
    layout_threads: set[threading.Thread] = set()
    parallel = threading.Event()
    parallel.set()

    def meet_in_layout(stage):
        if stage == "layout":
            layout_threads.add(threading.current_thread())
            if parallel.is_set():
                both_in_layout.wait()  # fails if layout calls run one at a time

    converter = _intercepting_converter(meet_in_layout)
    converter.initialize_pipeline(InputFormat.PDF)
    statuses: list[ConversionStatus | None] = [None, None]

    def convert(slot: int) -> None:
        statuses[slot] = converter.convert(_SINGLE_FILE, page_range=(1, 1)).status

    workers = [threading.Thread(target=convert, args=(slot,)) for slot in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=120)
        assert not worker.is_alive(), f"{worker.name} did not finish within 120 s"
    assert statuses == [ConversionStatus.SUCCESS] * 2
    assert len(layout_threads) == 2

    parallel.clear()
    converter.convert(_SINGLE_FILE, raises_on_error=True, page_range=(1, 1))
    assert len(layout_threads) == 2  # the next document reuses an idle set


def _ocr_stage(model, num_workers: int, **kwargs) -> ThreadedPipelineStage:
    return ThreadedPipelineStage(
        name="ocr",
        model=model,
        batch_size=1,
        batch_timeout=0.05,
        queue_max_size=10,
        num_workers=num_workers,
        **kwargs,
    )


def _put_pages(stage: ThreadedPipelineStage, page_nos: list[int]) -> None:
    for page_no in page_nos:
        stage.input_queue.put(
            ThreadedItem(
                payload=Page(page_no=page_no), run_id=1, page_no=page_no, conv_res=None
            )
        )


def test_stage_workers_emit_finished_pages_while_another_page_runs():
    """A slow page must not hold back pages that other workers have finished."""
    release = threading.Event()

    def slow_first_page(conv_res, pages):
        if pages[0].page_no == 1:
            assert release.wait(timeout=30)
        return pages

    stage = _ocr_stage(slow_first_page, num_workers=2)
    output = ThreadedQueue(10)
    stage.add_output_queue(output)
    stage.start()
    try:
        _put_pages(stage, [1, 2, 3])
        stage.input_queue.close()
        done = [output.get_batch(1, timeout=10)[0].page_no for _ in range(2)]
        assert sorted(done) == [2, 3]
        assert not output.closed  # page 1 is still running

        release.set()
        assert [item.page_no for item in output.get_batch(1, timeout=10)] == [1]
        assert output.get_batch(1, timeout=10) == []
        assert output.closed
    finally:
        release.set()
        stage.stop()


def test_stage_worker_failure_only_fails_its_own_page():
    both_running = threading.Barrier(2, timeout=30)

    def fail_page_1(conv_res, pages):
        both_running.wait()
        if pages[0].page_no == 1:
            raise RuntimeError("ocr failed")
        return pages

    stage = _ocr_stage(fail_page_1, num_workers=2)
    output = ThreadedQueue(10)
    stage.add_output_queue(output)
    stage.start()
    try:
        _put_pages(stage, [1, 2])
        items = [output.get_batch(1, timeout=10)[0] for _ in range(2)]
        assert {item.page_no: item.is_failed for item in items} == {1: True, 2: False}
    finally:
        stage.stop()


def test_stage_reports_a_hung_call_of_any_worker():
    """The model threads are not reused while one of several workers is hung."""
    hung = threading.Event()
    release = threading.Event()

    def hang_on_page_1(conv_res, pages):
        if pages[0].page_no == 1:
            hung.set()
            release.wait()
        return pages

    with ThreadPoolExecutor(max_workers=2) as executor:
        stage = _ocr_stage(
            hang_on_page_1, num_workers=2, model_executor=executor, shutdown_timeout=5.0
        )
        output = ThreadedQueue(10)
        stage.add_output_queue(output)
        stage.start()
        try:
            _put_pages(stage, [1])
            assert hung.wait(timeout=10)
            _put_pages(stage, [2])  # finishes after the hung call started
            assert output.get_batch(1, timeout=10)[0].page_no == 2
            stage.stop()
            assert not any(thread.is_alive() for thread in stage._threads)
            assert stage.model_call_running
        finally:
            release.set()


def _parallel_ocr_converter(ocr, num_workers: int, **options) -> DocumentConverter:
    """A converter whose OCR model is the function `ocr`, called per page."""

    class FakeOcrModel:
        def __init__(self) -> None:
            self.num_workers = num_workers

        def __call__(self, conv_res, pages):
            for page in pages:
                ocr(page.page_no)
                yield page

    class FakeOcrPipeline(StandardPdfPipeline):
        def _make_ocr_model(self, art_path):
            return FakeOcrModel()

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=FakeOcrPipeline,
                backend=ThreadedDoclingParseDocumentBackend,
                pipeline_options=ThreadedPdfPipelineOptions(
                    do_table_structure=False, **options
                ),
            )
        }
    )


def test_threaded_pipeline_runs_ocr_workers_in_parallel():
    all_running = threading.Barrier(3, timeout=60)
    ocr_threads: set[threading.Thread] = set()

    def ocr(page_no: int) -> None:
        ocr_threads.add(threading.current_thread())
        all_running.wait()  # fails if fewer than three pages run at once
        time.sleep(0.2 * (3 - page_no % 3))  # finish out of page order

    converter = _parallel_ocr_converter(ocr, num_workers=3)
    for _ in range(2):  # the second document reuses the model threads
        result = converter.convert(
            _SINGLE_FILE, raises_on_error=True, page_range=(1, 6)
        )
        assert result.status == ConversionStatus.SUCCESS
        assert [page.page_no for page in result.pages] == [1, 2, 3, 4, 5, 6]
    assert len(ocr_threads) == 3


def test_threaded_pipeline_timeout_with_a_hung_ocr_worker():
    release = threading.Event()
    hang = threading.Event()
    hang.set()

    def ocr(page_no: int) -> None:
        if page_no == 1 and hang.is_set():
            release.wait()

    converter = _parallel_ocr_converter(
        ocr,
        num_workers=2,
        document_timeout=10.0,
        stage_shutdown_timeout_seconds=1.0,
    )
    try:
        timed_out = converter.convert(
            _SINGLE_FILE, raises_on_error=False, page_range=(1, 3)
        )
        assert timed_out.status == ConversionStatus.PARTIAL_SUCCESS
        assert timed_out.has_timeout_errors()
        assert [page.page_no for page in timed_out.pages] == [2, 3]

        hang.clear()
        result = converter.convert(
            _SINGLE_FILE, raises_on_error=True, page_range=(1, 3)
        )
        assert result.status == ConversionStatus.SUCCESS
    finally:
        release.set()


def test_default_max_pages_in_flight_covers_the_ocr_workers():
    pipeline = StandardPdfPipeline.__new__(StandardPdfPipeline)
    pipeline.pipeline_options = ThreadedPdfPipelineOptions()
    pipeline._ocr_workers = 8

    assert pipeline._max_pages_in_flight() == 16
