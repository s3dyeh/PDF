"""Render the local chart benchmark without any external assets or network calls."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from html import escape
from pathlib import Path
from typing import Any

from realsoft_pdf import ParseResult

STYLE = """
*{box-sizing:border-box}body{background:#f5f5f2;color:#162d39;font:16px/1.7 "Segoe UI",Tahoma,sans-serif;margin:0}
main{width:min(1120px,95vw);margin:auto;padding:3vw 0 8vw}
header{border-top:6px solid #056c63;padding:22px 0 6px}h1{font-size:clamp(25px,3.9vw,42px);line-height:1.3;margin:14px 0}
small,a{color:#11695e;font-weight:600}h2{font-size:22px;margin:32px 0 12px}
p{max-width:90ch}a{margin-inline-end:14px}details{background:#fff;border-bottom:1px solid #d3dcda;padding:14px 18px}
summary{display:flex;gap:16px;align-items:center;cursor:pointer}summary:before{content:'+';font-weight:bold;color:#126859}
details[open]>summary:before{content:'−'}summary strong{flex:1}summary span,.warn{color:#944313;font-weight:600}
img{display:block;max-width:100%;max-height:430px;margin:18px auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white}
th{background:#173543;color:white;font-weight:550;white-space:nowrap;position:sticky;top:0}
td,th{text-align:right;border-bottom:1px solid #dee7e5;padding:9px 14px;font-variant-numeric:tabular-nums}
tbody tr:hover{background:#edf6f4}.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:1px;background:#d0dbd9}
.facts div{background:#fff;padding:16px}.facts b{display:block;font-size:26px;color:#086a61}
pre{white-space:pre-wrap;word-break:break-word;font:13px/1.6 Consolas,monospace;direction:ltr;background:#f0f4f4;padding:15px}
select,input{font:inherit;padding:5px 10px;margin:0 5px 12px;border:1px solid #b9cfc9;background:#fff;color:inherit}
#pages{max-height:55vh}#pages tr[hidden]{display:none}footer{margin-top:24px}
@media(max-width:650px){td,th{padding:7px;font-size:14px}summary{flex-wrap:wrap;gap:8px}summary span{width:100%}}
@media print{#pages{max-height:none}.scroll{overflow:visible}summary, tr{break-inside:avoid}select,input{display:none}th{color:black;background:white}}
"""

TITLES = {
    (149, 1): "الكهرباء والتوصيلات",
    (175, 1): "الصادرات والواردات السلعية",
    (193, 1): "الواردات حسب التصنيف التجاري · 2024",
    (193, 3): "الواردات حسب المنطقة · 2023",
    (194, 1): "الواردات عبر المنافذ الجمركية",
    (205, 1): "الرحلات في مطارَي مسقط وصلالة",
    (205, 2): "حركة الركاب في مطارَي مسقط وصلالة",
    (276, 1): "جملة الائتمان المصرفي",
}
REASONS = {
    "legend_mismatch": "عدم تطابق مفتاح الرسم",
    "truncated": "التوليد غير مكتمل",
    "invalid_table": "تعذّر تكوين جدول منتظم",
    "category_mismatch": "الفئات أو السنوات غير متطابقة",
    "source_mismatch": "قيمة تخالف المصدر",
    "series_count_mismatch": "عدد السلاسل مختلف",
    "geometry_mismatch": "القيمة تخالف مقياس الرسم",
}
Record = dict[str, Any]

OTHER_CHARTS = {
    (59, 1): "العمانيون والوافدون حسب المحافظة",
    (60, 1): "الهرم السكاني الأول حسب العمر والجنس",
    (60, 2): "الهرم السكاني الثاني حسب العمر والجنس",
    (315, 1): "تطعيمات الأطفال لعامي 2023 و2024",
    (362, 1): "زوار المتاحف والقلاع والحصون",
}


def load(path: Path) -> Any:
    return json.loads(path.read_text("utf8"))


def cells(*values: Any) -> str:
    return "<tr>" + "".join(f"<td><bdi>{escape(str(x))}</bdi></td>" for x in values) + "</tr>"


def table(headers: str, rows: str) -> str:
    head = "".join(f"<th>{s}</th>" for s in headers.split("|"))
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def chart(root: Path, doc: ParseResult, case: Record) -> str:
    key = case["locator"]
    n, index = map(int, key.split(":")[1::2])
    picture = b64encode(doc.read(key).data).decode()
    reason = case.get("reason")
    status = REASONS.get(reason, reason or "مقترح للمراجعة")
    raw = load(root / "predictions" / (case["image_sha256"] + ".json"))["raw"]
    methods = {"estimate": "تقدير هندسي", "source_table": "جدول المصدر", "printed_labels": "نسبة مطبوعة"}
    rows = "".join(
        cells(
            p["legend"],
            p["category"],
            p["reference"],
            p["basic"]["value"] or "—",
            methods.get(p["basic_method"], "—"),
            p["deplot"]["value"] or "—",
        )
        for p in case["points"]
    )
    sources = "، ".join(map(str, case["sources"]))
    units = escape(" / ".join(dict.fromkeys(case["units"])))
    return f"""<details><summary>ص {n} · {index}<strong>{TITLES[n, index]}</strong><span>{escape(status)}</span></summary>
    <img loading="lazy" src="data:image/png;base64,{picture}" alt="{TITLES[n, index]}">
    <p>المصدر في الصفحات {sources} · الوحدة <bdi>{units}</bdi> · زمن القراءة {case["seconds"]:.1f} ثانية</p>
    {table("السلسلة|السنة أو الفئة|المرجع|أساسي|مصدر الأساسي|DePlot", rows)}
    <details><summary>النص الخام للنموذج · للاختبار فقط</summary><pre>{escape(raw)}</pre></details></details>"""


def render(root: Path) -> None:
    r = load(root / "comparison.json")
    baseline, variant = r["basic"], r["basic_plus_deplot"]
    pages = load(root / "basic/pages.json")
    q = load(root / "basic/quality_report.json")
    report = load(root / "basic/benchmark.json")
    doc = ParseResult.from_zip((root / "basic/parsed.zip").read_bytes())

    def fraction(pair: list[int]) -> str:
        return f"{pair[0]:,} من {pair[1]:,}"

    metrics = ""
    for key, name in [
        ("questions", "الأسئلة مع المصدر"),
        ("answerable", "إجابة محددة مع المصدر"),
        ("caution", "امتناع أو التباس متوقع"),
        ("cells", "الخلايا المرجعية"),
        ("anchors", "قيم التحقق"),
        ("review_regions", "مناطق المراجعة السابقة"),
        ("chart_count", "إجمالي الرسوم"),
        ("charts", "فحوص الرسوم المعتمدة"),
        ("held", "الرسوم قيد المراجعة"),
        ("facts", "حقائق الجدول"),
        ("retrieval_rows", "المقاطع المسموح باسترجاعها"),
        ("failures", "إخفاقات الاختبار"),
    ]:
        metrics += cells(name, *(fraction(a[key]) if isinstance(a[key], list) else a[key] for a in (baseline, variant)))
    scores = ""
    for kind, name in [
        ("printed", "نسبة مطبوعة"),
        ("table", "قيمة جدول"),
        ("related_total", "مجموع مرتبط بالمطارات"),
        ("geometry", "من قيم الجداول · تقديرات الرسم فقط"),
        ("paired_geometry", "من التقديرات · المتاح للقارئَين"),
    ]:
        s = r["point_scores"][kind]
        for level, caption in (("basic", "أساسي"), ("deplot", "DePlot")):
            m = s[level]
            scores += cells(
                name,
                caption,
                s["reference_points"],
                m["available"],
                m["exact"],
                m["within_one_percent"],
                m["within_five_percent"],
            )
    cases = "".join(chart(root, doc, c) for c in r["cases"])
    extras = ""
    extracted = {image.locator: image for image in doc.images if image.role == "chart"}
    reviewed = {case["locator"] for case in r["cases"]}
    for (n, index), title in OTHER_CHARTS.items():
        key = f"page:{n}:figure:{index}"
        if key in extracted and key not in reviewed:
            picture = b64encode(extracted[key].data).decode()
            extras += f"""<details><summary>ص {n} · {index}<strong>{title}</strong></summary>
            <img loading="lazy" src="data:image/png;base64,{picture}" alt="{title}"></details>"""
    if extras:
        extras = "<h2>رسوم إضافية خارج عينة DePlot</h2>" + extras
    notes = ""
    run = load(root / "basic/run.json")
    if run.get("replaced_pages") == [308]:
        notes += f"""<p>أُعيد استخراج الصفحتين 307 و308 في {run["recheck_seconds"]:.1f} ثانية لفحص الخريطة مع جدول المصدر.
        استبدلنا مخرجات 308 وحدها في النسخة المعاد تقييمها. عالجنا نص الخريطة المشوّش ومعدلات البطالة في مرحلة تجهيز الأدلة.
        <a href="../report.html">نتائج ما قبل الإصلاحات</a></p>"""
    if ["chart count", 35] in report["failures"] and ["unexpected chart quarantine set"] in report["failures"]:
        notes += """<p class="warn">يتوقع الاختبار المرجعي 30 رسمًا منها 8 للمراجعة. وجدنا 35 رسمًا منها 13 للمراجعة.
        هذان اختلافان في عدد الرسوم وقائمة المراجعة. تظهر صور الرسوم الخمسة الإضافية أدناه.</p>"""
    if variant["vision_reviews"].get("rejected") == 3 and variant["vision_reviews"].get("incomplete") == 5:
        notes += """<p>لم يُعتمد أي من الرسوم الثمانية عبر النموذج. تعذّر الحصول على جدول مكتمل في خمس حالات.
        رُفضت ثلاث قراءات بسبب مفتاح الرسم أو عدد السلاسل أو اختلاف القيم عن المصدر.</p>"""
    audit = ""
    for p in pages:
        issue = p["unresolved"] or p["tables_under_review"] or p["figures_under_review"]
        cls = "unresolved" if p["unresolved"] else "review" if issue else "normal"
        row = cells(
            p["page"],
            p["route"] or p["status"],
            p["tables"],
            p["charts"],
            p["tables_under_review"],
            p["figures_under_review"],
            p["eligible"],
            p["facts"],
            fraction([p["present_numbers"], p["reference_numbers"]]) if p["reference_numbers"] else "—",
        )
        review = int(bool(p["tables_under_review"] or p["figures_under_review"]))
        audit += row.replace("<tr>", f'<tr data-page="{p["page"]}" data-state="{cls}" data-review="{review}">')
    qa = ""
    for item in report["questions"]["cases"]:
        refs = " + ".join(" / ".join(" · ".join(map(str, h[1:])) for h in group) for group in item["evidence"])
        answer = {None: "امتناع", "abstain": "امتناع", "ambiguous": "ملتبس"}.get(item["answer"], item["answer"])
        qa += cells(item["question"], answer, refs, "مطابق" if item["passed"] else "إخفاق")
    same = "تطابقت" if r["identical_retrieval"] and r["identical_facts"] else "اختلفت"
    pending = "، ".join(map(str, r["unresolved"])) or "لا توجد"
    body = f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>تدقيق الكتاب الإحصائي 2025</title>
    <style>{STYLE}</style><main><header><small>مكتبة PDF · تقييم قبل الفهرسة</small>
    <h1>الكتاب الإحصائي 2025 · أساسي وGoogle DePlot</h1>
    <p>عالجنا الكتاب كاملًا مرة واحدة. أعدنا تقييم مخرجات الأساسي مع مراجعة بصرية محلية للرسوم الثمانية. {same} بصمات المقاطع المسموح باسترجاعها وحقائق الجداول بين التشغيلين.</p></header>
    <section class="facts"><div>الصفحات المعالجة<b>{r["pages"]} من 386</b></div>
    <div>الجداول<b>{r["tables"]}</b></div><div>رسوم قيد المراجعة<b>{variant["held"]}</b></div>
    <div>اختبارات الأسئلة<b>{fraction(variant["questions"])}</b></div></section>
    <h2>نتائج الكتاب الكامل</h2>
    {notes}
    {table("الفحص|أساسي|أساسي مع مراجعة DePlot", metrics)}
    <p>طابقت خريطة المستشفيات {variant["hospital_values"]} من 22 قيمة. فحصنا {q["selected_pages"]} صفحة منها {len(q["blank_pages"])} فارغة.
    عدد الخلايا المحجوبة {q["cells_withheld"]}. تشمل فحوص الأسئلة الامتناع المتوقع والالتباس. فحوص الخلايا والرسوم عينات مرجعية.</p>
    <p>استغرق التحليل الأساسي {r["basic_seconds"]:.1f} ثانية. استغرقت القراءات الثماني {r["generation_seconds"]:.1f} ثانية، وتحميل النموذج {r["model"]["load_seconds"]:.1f} ثانية. تداخل التنفيذ جزئيًا، لذلك لا تمثل هذه الأرقام اختبار سرعة معزولًا.</p>
    <p>الجداول المحجوبة بالكامل {q["tables_withheld"]}، والمحجوبة جزئيًا {q["tables_partially_released"]}. الصفحات غير المحسومة حسب تقرير الجودة هي {pending}.</p>
    <h2>القراءة المباشرة للرسوم</h2>
    <p>المقارنة تشخيصية وتشمل 72 نقطة. يشمل الأساسي قيمًا من الجداول وأرقامًا مطبوعة وتقديرات هندسية. يقرأ DePlot الصور وحدها. تفصل آخر مجموعتين التقديرات عن القيم المنقولة من الجداول، وهما جزء من النقاط السابقة. لا نستخدم هذه التقديرات كحقائق.</p>
    {table("المرجع|القارئ|النقاط|قيم مرتبطة|مطابقة تمامًا|ضمن 1%|ضمن 5%", scores)}
    <p>يُحتسب الرقم حين يمكن ربطه بفئة وسلسلة دون التباس من جدول مكتمل. يشمل كل هامش المطابقات الدقيقة. الأرقام المفقودة تبقى ضمن إجمالي النقاط. مجاميع المطارات تجمع الوصول والمغادرة، وقد يختلف تعريف الحركة في الرسم.</p>
    {cases}
    {extras}
    <h2>سجل الصفحات</h2>
    <p>وجدنا {fraction(r["numeric_inventory"])} من الأعداد المميزة في نص الصفحة أو خلاياها. نقارن الأعداد المنفصلة بقيمة مطلقة 10 فأكثر بعد استبعاد 5% من أعلى الصفحة وأسفلها. هذا الفحص لا يتحقق من مكان كل قيمة.</p>
    <label>الصفحة <input id="number" type="number" min="1" max="386" placeholder="الكل"></label>
    <select id="select" aria-label="تصفية الصفحات"><option value="">كل الصفحات</option><option value="review">جدول أو رسم للمراجعة</option><option value="unresolved">غير محسومة</option></select>
    <div id="pages">{table("صفحة|مسار|جداول|رسوم|جداول للمراجعة|مرئيات للمراجعة|مقاطع|حقائق|أرقام موجودة", audit)}</div>
    <h2>الأسئلة</h2><details><summary>عرض الأسئلة والأدلة بما فيها حالات الامتناع</summary>{table("السؤال|الجواب|مرجع الإجابة|الاختبار", qa)}</details>
    <footer><a href="comparison.json">بيانات المقارنة</a><a href="basic/benchmark.json">اختبار الأساسي</a>
    <a href="deplot/benchmark.json">اختبار DePlot</a><a href="deplot/vision_reviews.json">قراءات الرسوم</a></footer>
    <script>
    const n=document.querySelector('#number'),s=document.querySelector('#select');
    function filterRows(){{for(const row of document.querySelectorAll('#pages tr[data-page]')){{
    const matches=s.value==="review"?row.dataset.review==="1":!s.value||row.dataset.state===s.value;
    row.hidden=Boolean(n.value && row.dataset.page!==n.value || !matches)
    }}}}
    n.oninput=s.onchange=filterRows;
    </script></main></html>"""
    (root / "report.html").write_text(body, "utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    render(cli.parse_args().out)
