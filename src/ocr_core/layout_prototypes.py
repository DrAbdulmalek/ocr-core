"""نماذج أولية لمعالجة التخطيط قبل OCR (أفكار Gemini، 2026-12-25).

موضوعة في جذر الحزمة لا في ``preprocess`` لأن ``preprocess/__init__``
يستورد cv2، وهذه الوحدة مكتبة قياسية فقط يجب أن تعمل بدونه.

أربع أدوات للطبقات الضعيفة في خط الأساس الذهبي (نماذج 0.978، مشكّل
0.963، تسميات 0.943، عمودان 0.900، جدول 0.467):

- ``detect_orientation_axis``: محور اتجاه الأسطر من مسقط الحبر.
- ``split_columns_rtl``: قص الأعمدة عند وديان المسقط العمودي، بترتيب
  قراءة عربي (الأيمن أولاً).
- ``table_grid_cells``: خلايا جدول من خطوط الشبكة الطويلة.
- ``mask_figure_labels``: إخفاء جسم الرسم وخطوط الإشارة وإبقاء التسميات.

العقد: المدخل مصفوفة حبر ثنائية (صفوف من قيم truthy = حبر) — مكتبة
قياسية فقط، بلا numpy ولا OpenCV. ``ink_from_image`` محوّل اختياري
يستورد cv2/numpy عند الاستدعاء فقط ويرفع ImportError واضحاً إن غابا.
هذه نماذج أولية مقاسة على بيانات اصطناعية فقط؛ لم تُقَس على الصفحات
الذهبية العشر بعد، ولا تدّعي دقة على صفحات حقيقية. حدود صريحة:
مسقط الحبر يميّز محور الأسطر (أفقي/عمودي) ولا يميّز 0° من 180° ولا
90° من 270° — ذلك يحتاج OSD، ويُعلَن في النتيجة ``ambiguous_opposite``.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence

__all__ = [
    "detect_orientation_axis",
    "ink_from_image",
    "mask_figure_labels",
    "split_columns_rtl",
    "table_grid_cells",
]

Ink = list[list[bool]]


def _as_ink(matrix: Sequence[Sequence[object]]) -> Ink:
    rows = [[bool(v) for v in row] for row in matrix]
    if not rows or not rows[0]:
        raise ValueError("ink matrix must be non-empty")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("ink matrix rows must all have the same width")
    return rows


def ink_from_image(image: object, *, invert: bool = True) -> Ink:
    """حوّل صورة (numpy/OpenCV) إلى مصفوفة حبر. cv2/numpy اختياريان.

    يرفع ImportError برسالة صريحة إن غاب cv2 — لا فشل صامت ولا تخمين.
    ``invert=True`` يعني الحبر داكن على خلفية فاتحة (الحالة المعتادة).
    """
    try:
        import cv2  # noqa: F401  (فحص توفر فقط؛ التحويل بأسلوب numpy)
    except ImportError as exc:
        raise ImportError(
            "ink_from_image يحتاج opencv-python-headless (extra: preprocess)؛ "
            "أو مرّر مصفوفة حبر ثنائية مباشرة إلى الدوال الأخرى"
        ) from exc
    tolist = getattr(image, "tolist", None)
    if tolist is None:
        raise TypeError("image must be a numpy array (has tolist) or pass an ink matrix")
    raw = tolist()
    # صورة ملونة: متوسط القنوات لكل بكسل.
    if raw and raw[0] and isinstance(raw[0][0], (list, tuple)):
        raw = [[sum(px) / len(px) for px in row] for row in raw]
    flat = [v for row in raw for v in row]
    threshold = (min(flat) + max(flat)) / 2 if flat else 0
    if invert:
        return [[v < threshold for v in row] for row in raw]
    return [[v > threshold for v in row] for row in raw]


def _projection_variance(profile: list[int]) -> float:
    if not profile:
        return 0.0
    mean = sum(profile) / len(profile)
    return sum((v - mean) ** 2 for v in profile) / len(profile)


def detect_orientation_axis(matrix: Sequence[Sequence[object]]) -> dict:
    """محور الأسطر: ``horizontal`` (وضع طبيعي) أو ``vertical`` (مُدارة 90°).

    أسطر أفقية ⇒ مسقط الصفوف متذبذب (حبر/فراغ بين الأسطر) ومسقط
    الأعمدة أملس؛ والعكس للأسطر العمودية. ``confidence`` نسبة تباين
    المحورين مطبّعة إلى [0,1] — ليست احتمالاً معايراً. الصفحة الفارغة:
    ``axis=None`` وثقة 0.0. لا تمييز 0/180 ولا 90/270 هنا.
    """
    ink = _as_ink(matrix)
    height, width = len(ink), len(ink[0])
    if not any(any(row) for row in ink):
        return {"axis": None, "confidence": 0.0, "ambiguous_opposite": True,
                "row_variance": 0.0, "col_variance": 0.0}
    row_profile = [sum(row) for row in ink]
    col_profile = [sum(ink[y][x] for y in range(height)) for x in range(width)]
    row_var = _projection_variance(row_profile)
    col_var = _projection_variance(col_profile)
    total = row_var + col_var
    if total == 0:
        return {"axis": None, "confidence": 0.0, "ambiguous_opposite": True,
                "row_variance": row_var, "col_variance": col_var}
    axis = "horizontal" if row_var >= col_var else "vertical"
    return {
        "axis": axis,
        "confidence": abs(row_var - col_var) / total,
        "ambiguous_opposite": True,
        "row_variance": row_var,
        "col_variance": col_var,
    }


def split_columns_rtl(
    matrix: Sequence[Sequence[object]], *,
    min_gutter: int = 3, max_ink_ratio: float = 0.02, overlap: int = 0,
) -> list[dict]:
    """قص أعمدة عند وديان عمودية فارغة (أو شبه فارغة) واسعة بما يكفي.

    يعيد صناديق ``{x0,x1,y0,y1}`` (x1/y1 حصريان) بترتيب قراءة RTL:
    العمود الأيمن أولاً. ``overlap`` يوسّع كل صندوق أفقياً بهامش
    (مقصوصاً عند حدود الصورة والوادي). عمود واحد إن لم يوجد وادٍ.
    """
    ink = _as_ink(matrix)
    height, width = len(ink), len(ink[0])
    col_ink = [sum(ink[y][x] for y in range(height)) for x in range(width)]
    limit = max_ink_ratio * height
    gutters: list[tuple[int, int]] = []
    x = 0
    while x < width:
        if col_ink[x] <= limit:
            start = x
            while x < width and col_ink[x] <= limit:
                x += 1
            # وادٍ داخلي فقط: لا يلامس الحافتين، وعرضه كافٍ.
            if start > 0 and x < width and (x - start) >= min_gutter:
                gutters.append((start, x))
        else:
            x += 1
    bounds = [0]
    for g0, g1 in gutters:
        bounds += [g0, g1]
    bounds.append(width)
    boxes = []
    for i in range(0, len(bounds) - 1, 2):
        x0, x1 = bounds[i], bounds[i + 1]
        if x1 <= x0:
            continue
        boxes.append({
            "x0": max(0, x0 - overlap), "x1": min(width, x1 + overlap),
            "y0": 0, "y1": height,
        })
    boxes.sort(key=lambda b: b["x0"], reverse=True)  # RTL: الأيمن أولاً
    return boxes


def table_grid_cells(
    matrix: Sequence[Sequence[object]], *, coverage: float = 0.8, padding: int = 0,
) -> dict:
    """خلايا جدول من خطوط شبكة تمتد عبر معظم الصف/العمود.

    صف فاصل = صف حبره ≥ ``coverage`` من عرض الصورة؛ وعمود فاصل بالمثل
    من الارتفاع. الخلايا هي المستطيلات بين الفواصل، بترتيب (row, col)
    من الأعلى-الأيسر إحداثياً (ترتيب القراءة قرار المستدعي). جدول بلا
    خطوط كاملة يعيد خلية واحدة هي الصورة كلها — لا اختراع شبكة.
    """
    ink = _as_ink(matrix)
    height, width = len(ink), len(ink[0])
    row_ink = [sum(row) for row in ink]
    col_ink = [sum(ink[y][x] for y in range(height)) for x in range(width)]

    def separators(profile: list[int], span: int) -> list[tuple[int, int]]:
        runs, i = [], 0
        while i < len(profile):
            if profile[i] >= coverage * span:
                start = i
                while i < len(profile) and profile[i] >= coverage * span:
                    i += 1
                runs.append((start, i))
            else:
                i += 1
        return runs

    row_seps = separators(row_ink, width)
    col_seps = separators(col_ink, height)

    def bands(seps: list[tuple[int, int]], span: int) -> list[tuple[int, int]]:
        edges = [0]
        for s0, s1 in seps:
            edges += [s0, s1]
        edges.append(span)
        return [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)
                if edges[i + 1] > edges[i]]

    row_bands = bands(row_seps, height) or [(0, height)]
    col_bands = bands(col_seps, width) or [(0, width)]
    cells = []
    for r, (y0, y1) in enumerate(row_bands):
        for c, (x0, x1) in enumerate(col_bands):
            cells.append({
                "row": r, "col": c,
                "x0": max(0, x0 - padding), "x1": min(width, x1 + padding),
                "y0": max(0, y0 - padding), "y1": min(height, y1 + padding),
            })
    return {"row_separators": row_seps, "col_separators": col_seps, "cells": cells}


def _components(ink: Ink) -> list[list[tuple[int, int]]]:
    height, width = len(ink), len(ink[0])
    seen = [[False] * width for _ in range(height)]
    comps = []
    for y in range(height):
        for x in range(width):
            if not ink[y][x] or seen[y][x]:
                continue
            comp, queue = [], deque([(y, x)])
            seen[y][x] = True
            while queue:
                cy, cx = queue.popleft()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < height and 0 <= nx < width \
                                and ink[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            queue.append((ny, nx))
            comps.append(comp)
    return comps


def mask_figure_labels(
    matrix: Sequence[Sequence[object]], *,
    body_min_share: float = 0.5, leader_max_height: int = 2,
    leader_min_width: int = 8,
) -> dict:
    """اخفِ جسم الرسم وخطوط الإشارة، وأبقِ مكوّنات التسميات.

    أكبر مكوّن متصل إن حمل ≥ ``body_min_share`` من كل الحبر يُعدّ جسم
    الرسم ويُخفى؛ والمكوّنات الرفيعة الطويلة أفقياً (ارتفاع ≤
    ``leader_max_height`` وعرض ≥ ``leader_min_width``) خطوط إشارة
    وتُخفى. الباقي تسميات: تُعاد صناديقها والمصفوفة بعد الإخفاء.
    إن لم يهيمن مكوّن واحد لا يُخفى جسم — لا تخمين.
    """
    ink = _as_ink(matrix)
    comps = _components(ink)
    total = sum(len(c) for c in comps)
    masked: Ink = [row[:] for row in ink]
    body_box = None
    label_boxes: list[dict] = []
    hidden = 0
    largest = max(comps, key=len) if comps else None
    for comp in comps:
        ys = [p[0] for p in comp]
        xs = [p[1] for p in comp]
        box = {"x0": min(xs), "x1": max(xs) + 1, "y0": min(ys), "y1": max(ys) + 1}
        is_body = comp is largest and total and len(comp) / total >= body_min_share
        is_leader = (box["y1"] - box["y0"] <= leader_max_height
                     and box["x1"] - box["x0"] >= leader_min_width)
        if is_body or is_leader:
            if is_body:
                body_box = box
            for y, x in comp:
                masked[y][x] = False
            hidden += len(comp)
        else:
            label_boxes.append(box)
    label_boxes.sort(key=lambda b: (b["y0"], b["x0"]))
    return {
        "masked": masked,
        "body_box": body_box,
        "label_boxes": label_boxes,
        "hidden_ink": hidden,
        "total_ink": total,
    }
