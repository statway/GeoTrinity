from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tqdm import tqdm

if TYPE_CHECKING:
    from torch import Tensor


class NullLogger:
    def info(self, msg: str) -> None:
        pass

    def debug(self, msg: str) -> None:
        pass


class PrintLogger:
    def info(self, msg: str) -> None:
        tqdm.write(msg, file=sys.stdout)
        sys.stdout.flush()

    def debug(self, msg: str) -> None:
        tqdm.write(f"[DEBUG] {msg}", file=sys.stdout)
        sys.stdout.flush()


class TrainingProgress(tqdm):
    """Show elapsed time and estimated total time from completed epochs."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('bar_format',
            '{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
            '[{elapsed}/{estimated_total}{postfix}]')
        super().__init__(*args, **kwargs)

    @property
    def format_dict(self):
        values = super().format_dict
        values['estimated_total'] = (
            self.format_interval(values['elapsed'] if values['n'] >= values['total']
                                 else values['elapsed'] * values['total'] / values['n'])
            if values['n'] and values['total'] else '?'
        )
        return values


def save_plot_checkpoint_reference(
    image_path: str | Path,
    checkpoint_path: str | Path,
    *,
    metadata: dict[str, Any],
) -> str:
    """Bind an existing plot to exact checkpoint bytes without duplicating the checkpoint."""
    image_path, checkpoint_path = Path(image_path), Path(checkpoint_path)

    def identity(path):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return dict(path=os.path.relpath(path.resolve(), image_path.parent.resolve()),
                    sha256=digest.hexdigest(), bytes=path.stat().st_size)

    report = dict(version=1, image=identity(image_path), checkpoint=identity(checkpoint_path),
                  metadata=metadata)
    destination = image_path.with_suffix('.json')
    temporary = destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(destination)
    return str(destination)


def save_embedding_csv(
    embedding: Tensor,
    labels: Tensor | None,
    save_dir: str,
    filename: str,
) -> str:
    points = embedding.detach().cpu()
    if points.ndim != 2:
        raise ValueError(
            f"Expected embedding to be a 2D tensor, got shape={tuple(points.shape)}."
        )

    if labels is None:
        label_values: list[Any] = [""] * points.shape[0]
    else:
        labels_cpu = labels.detach().cpu()
        if labels_cpu.ndim != 1 or labels_cpu.shape[0] != points.shape[0]:
            raise ValueError(
                "Expected 1D labels aligned with embedding, "
                f"got labels={tuple(labels_cpu.shape)}, "
                f"embedding_rows={points.shape[0]}."
            )
        label_values = labels_cpu.tolist()

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    coordinate_columns = [f"y{i}" for i in range(points.shape[1])]

    with open(save_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["index", "label", *coordinate_columns])
        for index, (point, label) in enumerate(
            zip(points.tolist(), label_values, strict=True)
        ):
            writer.writerow([index, label, *point])

    return save_path


def save_history_csv(
    history: list[dict[str, float]],
    save_dir: str,
    filename: str,
) -> str:
    if not history:
        raise ValueError("Expected non-empty training history.")

    fieldnames = list(history[0].keys())
    expected_fields = set(fieldnames)
    for row in history:
        if set(row.keys()) != expected_fields:
            raise ValueError("Expected all training history rows to have the same fields.")

    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    with open(save_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    return save_path


def save_eval_report(results: dict, save_dir: str, filename: str = "eval_report.txt") -> str:
    os.makedirs(save_dir, exist_ok=True)
    report_path = os.path.join(save_dir, filename)
    with open(report_path, "w") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")
    return report_path


def update_marked_markdown_section(
    path: str | Path,
    *,
    namespace: str,
    key: str,
    content: str,
    default_header: str = "",
    nest_headings: bool = False,
    order_pattern: str | None = None,
    order_key=None,
    reject_symlink: bool = True,
) -> Path:
    """Idempotently replace or insert one `<!-- namespace:key:start/end -->` Markdown block."""
    target = Path(path)
    if reject_symlink and target.is_symlink():
        raise ValueError(f"Refusing symlink report: {target}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError(f"Invalid report section key: {key}")

    raw_body = content.strip()
    if nest_headings:
        nested, fenced = [], False
        for line in raw_body.splitlines():
            if line.startswith("```"):
                fenced = not fenced
            nested.append("#" + line if not fenced and re.match(r"^#{1,5} ", line) else line)
        body = "\n".join(nested)
    else:
        body = raw_body

    start = f"<!-- {namespace}:{key}:start -->"
    end = f"<!-- {namespace}:{key}:end -->"
    block = f"{start}\n{body}\n{end}"
    existing = target.read_text(encoding="utf-8") if target.exists() else default_header
    if existing.count(start) != existing.count(end) or existing.count(start) > 1:
        raise ValueError(f"Corrupt or duplicate report section: {key}")

    if start in existing:
        left, rest = existing.split(start, 1)
        _, right = rest.split(end, 1)
        result = left + block + right
    elif order_pattern is not None and order_key is not None:
        current_key = order_key(key)
        later = next(
            (match for match in re.finditer(order_pattern, existing) if order_key(match.group(1)) > current_key),
            None,
        )
        if later is not None:
            result = existing[:later.start()] + block + "\n\n" + existing[later.start():]
        else:
            result = existing.rstrip() + "\n\n" + block + "\n"
    else:
        result = existing.rstrip() + "\n\n" + block + "\n"

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(result, encoding="utf-8")
    return target

