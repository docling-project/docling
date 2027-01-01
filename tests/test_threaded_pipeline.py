# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

import gc
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from matplotlib.figure import Figure

import docling.pipeline.standard_pdf_pipeline as pipeline_module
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
        assert stage._thread is not None and stage._thread.is_alive()
    finally:
        release.set()
        if stage._thread is not None:
            stage._thread.join(timeout=5.0)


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


def test_threaded_pipeline_reuses_model_threads_across_pipelines():
    """Regression test for #5096.

    Dropping a pipeline and building a new one must not start a new set of
    model threads: on CUDA, PyTorch per-thread state is never freed when a
    thread exits, so a new set per pipeline leaks host memory on every
    converter rebuild. Sequential conversions from fresh pipelines must
    therefore reuse the same model thread per stage.
    """
    threads_by_stage: dict[str, set[threading.Thread]] = {}

    def record(stage):
        threads_by_stage.setdefault(stage, set()).add(threading.current_thread())

    for _ in range(3):
        converter = _intercepting_converter(record)
        result = converter.convert(
            _SINGLE_FILE, raises_on_error=True, page_range=(1, 1)
        )
        assert result.status == ConversionStatus.SUCCESS
        del converter
        gc.collect()

    assert set(threads_by_stage) == set(_MODEL_ATTRS)
    for stage, threads in threads_by_stage.items():
        assert len(threads) == 1, stage
        assert next(iter(threads)).name.startswith("Model-"), stage


@pytest.mark.skipif(sys.platform == "win32", reason="requires os.fork")
@pytest.mark.parametrize("lock_held_at_fork", [False, True])
def test_threaded_pipeline_forked_child_gets_a_usable_model_thread_pool(
    lock_held_at_fork: bool,
):
    """A forked child must not borrow executors whose threads died in the fork.

    Only the forking thread survives ``os.fork()``. An idle executor inherited
    from the parent would accept work in the child and never run it, and a pool
    lock held by another thread at fork time would never be released.
    """
    idle = {
        name: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"Model-{name}")
        for name in pipeline_module._MODEL_STAGE_NAMES
    }
    for executor in idle.values():
        executor.submit(lambda: None).result()  # start the worker thread
    with pipeline_module._MODEL_THREADS_LOCK:
        pipeline_module._IDLE_MODEL_THREADS.append(idle)

    holder_has_lock = threading.Event()
    release_lock = threading.Event()

    def hold_lock() -> None:
        with pipeline_module._MODEL_THREADS_LOCK:
            holder_has_lock.set()
            release_lock.wait(timeout=30)

    holder = threading.Thread(target=hold_lock)
    try:
        if lock_held_at_fork:
            holder.start()
            assert holder_has_lock.wait(timeout=5)

        pid = os.fork()
        if pid == 0:  # child
            exit_code = 2
            try:
                borrowed = object.__new__(StandardPdfPipeline)._borrow_model_threads()
                ran = borrowed["ocr"].submit(lambda: 42).result(timeout=5)
                exit_code = 0 if ran == 42 else 3
            finally:
                os._exit(exit_code)

        deadline = time.monotonic() + 20
        status = None
        while status is None and time.monotonic() < deadline:
            finished, raw_status = os.waitpid(pid, os.WNOHANG)
            if finished:
                status = os.waitstatus_to_exitcode(raw_status)
            else:
                time.sleep(0.05)
        if status is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        assert status == 0, f"forked child did not get a working pool ({status})"
    finally:
        release_lock.set()
        if holder.is_alive():
            holder.join()
        with pipeline_module._MODEL_THREADS_LOCK:
            if idle in pipeline_module._IDLE_MODEL_THREADS:
                pipeline_module._IDLE_MODEL_THREADS.remove(idle)
        for executor in idle.values():
            executor.shutdown(wait=False, cancel_futures=True)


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
