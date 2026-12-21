"""Lazy, thread-safe OCR service with fast Windows native OCR + RapidOCR fallback."""

import logging
import os
import platform
import subprocess
import tempfile
import threading
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pymupdf

logger = logging.getLogger(__name__)

_WINDOWS_OCR_PS_SCRIPT = r"""
param([string]$ListFile)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $type) {
    $m = $asTaskGeneric.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    $t.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    $lang = New-Object Windows.Globalization.Language("en-US")
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}
if ($null -eq $engine) {
    throw "Windows OCR engine is unavailable on this machine."
}
foreach ($f in (Get-Content -LiteralPath $ListFile -Encoding UTF8)) {
    if (-not $f) { continue }
    Write-Output "<<<PAGE_START:$f>>>"
    $fs = $null
    $stream = $null
    try {
        $fs = [System.IO.File]::OpenRead($f)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        foreach ($line in $res.Lines) {
            Write-Output $line.Text
        }
    } catch {
        Write-Error "OCR failed for ${f}: $_"
    } finally {
        if ($null -ne $stream) { $stream.Dispose() }
        if ($null -ne $fs) { $fs.Dispose() }
    }
    Write-Output "<<<PAGE_END>>>"
}
"""


def _group_boxes_reading_order(ocr_results: list) -> str:
    """Sort RapidOCR bounding boxes top-to-bottom, left-to-right and join into clean lines.

    Each item in `ocr_results` is `[box_points, text, confidence]`.
    """
    if not ocr_results:
        return ""

    entries: List[Tuple[float, float, float, str]] = []
    heights: List[float] = []

    for item in ocr_results:
        if not item or len(item) < 2:
            continue
        box, text = item[0], str(item[1] or "").strip()
        if not text:
            continue
        try:
            ys = [float(pt[1]) for pt in box]
            xs = [float(pt[0]) for pt in box]
            y_min, y_max = min(ys), max(ys)
            x_min = min(xs)
            y_center = (y_min + y_max) / 2.0
            height = max(1.0, y_max - y_min)
        except Exception:
            continue
        heights.append(height)
        entries.append((y_center, x_min, height, text))

    if not entries:
        return ""

    entries.sort(key=lambda e: (e[0], e[1]))
    median_height = float(np.median(heights)) if heights else 14.0
    row_threshold = max(8.0, median_height * 0.6)

    lines: List[List[Tuple[float, float, float, str]]] = []
    for entry in entries:
        if not lines:
            lines.append([entry])
            continue
        prev_y = lines[-1][0][0]
        if abs(entry[0] - prev_y) <= row_threshold:
            lines[-1].append(entry)
        else:
            lines.append([entry])

    output_lines: List[str] = []
    for line in lines:
        line.sort(key=lambda e: e[1])
        output_lines.append(" ".join(item[3] for item in line))

    return "\n".join(output_lines)


def _compute_render_matrix(page: pymupdf.Page, dpi: int, max_side_px: int) -> pymupdf.Matrix:
    """Compute a PyMuPDF scale matrix bounded by `max_side_px`."""
    base_scale = dpi / 72.0
    rect = page.rect
    max_dim = max(float(rect.width or 1.0), float(rect.height or 1.0))
    scale = (max_side_px / max_dim) if (max_dim * base_scale > max_side_px) else base_scale
    return pymupdf.Matrix(scale, scale)


def _parse_windows_ocr_output(stdout: str, file_paths: Sequence[str]) -> List[str]:
    """Parse batched PowerShell OCR output back into one string per input file."""
    results_map = {}
    current_path: Optional[str] = None
    buffer: List[str] = []

    for line in (stdout or "").splitlines():
        if line.startswith("<<<PAGE_START:") and line.endswith(">>>"):
            current_path = line[len("<<<PAGE_START:") : -len(">>>")]
            buffer = []
        elif line == "<<<PAGE_END>>>":
            if current_path is not None:
                results_map[current_path] = "\n".join(buffer).strip()
            current_path = None
            buffer = []
        elif current_path is not None:
            buffer.append(line)

    return [results_map.get(path, "") for path in file_paths]


class OCRService:
    """Runs local offline OCR using fast Windows native OCR with RapidOCR fallback.

    Modes (`engine`):
    - `"auto"` (default): uses batched Windows.Media.Ocr on Windows (~8-10x faster than
      CPU RapidOCR), falling back to RapidOCR on sparse pages or non-Windows OS.
    - `"windows"`: uses Windows.Media.Ocr only.
    - `"rapidocr"`: uses RapidOCR (ONNX Runtime) only for maximum font accuracy.
    """

    def __init__(
        self,
        dpi: int = 150,
        max_side_px: int = 1800,
        engine: str = "auto",
        windows_fallback_min_chars: int = 35,
    ) -> None:
        self.dpi = dpi
        self.max_side_px = max_side_px
        self.engine_mode = (engine or "auto").strip().lower()
        self.windows_fallback_min_chars = windows_fallback_min_chars

        self._rapid_engine = None
        self._lock = threading.Lock()
        self._rapid_available: Optional[bool] = None
        self._windows_available: Optional[bool] = (
            True if platform.system().lower() == "windows" else False
        )
        self._unavailable_reason: Optional[str] = None

    def _use_windows_ocr(self) -> bool:
        return self.engine_mode in ("auto", "windows") and bool(self._windows_available)

    def _use_rapid_ocr(self) -> bool:
        return self.engine_mode in ("auto", "rapidocr")

    def _ensure_rapid_engine(self):
        if self._rapid_engine is not None:
            return self._rapid_engine
        if self._rapid_available is False:
            return None

        with self._lock:
            if self._rapid_engine is not None:
                return self._rapid_engine
            if self._rapid_available is False:
                return None
            try:
                from rapidocr_onnxruntime import RapidOCR

                logger.info("Initializing RapidOCR engine (ONNX Runtime, dpi=%d)...", self.dpi)
                self._rapid_engine = RapidOCR()
                self._rapid_available = True
                logger.info("RapidOCR engine ready.")
                return self._rapid_engine
            except ImportError as exc:
                self._rapid_available = False
                self._unavailable_reason = (
                    "rapidocr-onnxruntime is not installed. Run "
                    "`pip install rapidocr-onnxruntime Pillow` to enable RapidOCR."
                )
                logger.warning("RapidOCR unavailable: %s (%s)", self._unavailable_reason, exc)
                return None
            except Exception as exc:
                self._rapid_available = False
                self._unavailable_reason = f"Failed to initialize RapidOCR engine: {exc}"
                logger.error(self._unavailable_reason)
                return None

    @property
    def is_available(self) -> bool:
        if self._use_windows_ocr():
            return True
        if self._rapid_available is None:
            try:
                import rapidocr_onnxruntime  # noqa: F401
                return True
            except ImportError:
                return False
        return bool(self._rapid_available)

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    def _run_windows_batch(self, pages: Sequence[pymupdf.Page]) -> List[str]:
        """Render a batch of pages to temp PNGs and run Windows.Media.Ocr once."""
        if not pages:
            return []

        png_paths: List[str] = []
        with tempfile.TemporaryDirectory(prefix="rag_winocr_") as td:
            # Render at >= 200 DPI for sharper Windows OCR recognition on smaller fonts.
            win_dpi = max(self.dpi, 200)
            for idx, page in enumerate(pages):
                matrix = _compute_render_matrix(page, dpi=win_dpi, max_side_px=2200)
                pixmap = page.get_pixmap(
                    matrix=matrix, colorspace=pymupdf.csRGB, alpha=False
                )
                out_path = os.path.join(td, f"page_{idx}.png")
                pixmap.save(out_path)
                png_paths.append(out_path)

            ps_path = os.path.join(td, "winocr.ps1")
            list_path = os.path.join(td, "files.txt")
            with open(ps_path, "w", encoding="utf-8") as f:
                f.write(_WINDOWS_OCR_PS_SCRIPT)
            with open(list_path, "w", encoding="utf-8") as f:
                f.write("\n".join(png_paths))

            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    ps_path,
                    list_path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(60, len(pages) * 15),
            )
            if proc.returncode != 0 and not proc.stdout.strip():
                self._windows_available = False
                logger.warning(
                    "Windows native OCR failed (exit %d): %s. Falling back to RapidOCR.",
                    proc.returncode,
                    (proc.stderr or "").strip()[:300],
                )
                return [""] * len(pages)

            return _parse_windows_ocr_output(proc.stdout, png_paths)

    def _run_rapid_single(self, page: pymupdf.Page) -> str:
        """Render a single PyMuPDF page in memory and run RapidOCR."""
        engine = self._ensure_rapid_engine()
        if engine is None:
            return ""

        matrix = _compute_render_matrix(page, dpi=self.dpi, max_side_px=self.max_side_px)
        pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB, alpha=False)
        img_array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, 3
        )
        bgr_array = np.ascontiguousarray(img_array[:, :, ::-1])

        try:
            results, _elapsed = engine(bgr_array, use_det=True, use_cls=False, use_rec=True)
        except TypeError:
            results, _elapsed = engine(bgr_array)

        if not results:
            return ""

        return _group_boxes_reading_order(results)

    def extract_text_from_pages(self, pages: Sequence[pymupdf.Page]) -> List[str]:
        """Extract OCR text for a batch of PyMuPDF pages using the fastest available engine."""
        if not pages:
            return []

        texts: List[str] = [""] * len(pages)
        if self._use_windows_ocr():
            try:
                texts = self._run_windows_batch(pages)
            except Exception as exc:
                self._windows_available = False
                logger.warning(
                    "Windows native OCR error (%s). Falling back to RapidOCR.", exc
                )
                texts = [""] * len(pages)

        # Fallback to RapidOCR for any page where Windows OCR wasn't used or returned very little text.
        if self._use_rapid_ocr():
            for idx, page in enumerate(pages):
                if not self._use_windows_ocr() or len(texts[idx].strip()) < self.windows_fallback_min_chars:
                    try:
                        rapid_text = self._run_rapid_single(page)
                        if len(rapid_text.strip()) > len(texts[idx].strip()):
                            texts[idx] = rapid_text
                    except Exception as exc:
                        logger.warning("RapidOCR fallback failed on batch item %d: %s", idx, exc)

        return texts

    def extract_text_from_page(self, page: pymupdf.Page) -> str:
        """Extract OCR text for a single PyMuPDF page."""
        return self.extract_text_from_pages([page])[0]


_ocr_service: Optional[OCRService] = None


def get_ocr_service(dpi: int = 150, engine: str = "auto") -> OCRService:
    """Return the singleton OCRService instance."""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = OCRService(dpi=dpi, engine=engine)
    return _ocr_service
