"""Render a self-contained Arabic visual audit from the validated yearbook export."""

import argparse
import base64
import hashlib
import json
from html import escape
from pathlib import Path

import pymupdf

NOTES = {
    25: "خريطة عُمان صورة نقطية. تظهر أسماء مدن وحدود وطرق، ولا توجد طبقة نص موثوقة لربطها بإحداثيات. تبقى للمراجعة.",
    109: "مساحة المزارع الإرشادية لعام 2024 بالفدان. مجموع الصفوف يختلف عن الإجمالي المطبوع بمقدار 0.4.",
    185: "حُجبت قيمة 2024 في خمس مناطق لأنها تدخل في حساب الإجمالي المختلف في صفحة 186. بقيت قيم السنوات الأخرى متاحة للبحث.",
    186: "يمتد جدول الصادرات غير النفطية وإعادة التصدير على الصفحتين 185 و186. جمعنا المناطق السبع مرة واحدة دون إضافة الدول التابعة لها. في 2024 يتجاوز المجموع الإجمالي المطبوع بوحدة واحدة من وحدات الجدول.",
    194: "الإطار الذي قُرئ كجدول يكرّر النسب الثلاث في الرسم الدائري. احتفظنا بمصدر واحد للنسب المطبوعة في 2024.",
    201: "الرحلات الداخلية. تطابق توزيع الأعمدة مع مواضع الأرقام. مجموع الحمولة المفرغة 649 طنًا والإجمالي المطبوع 648. تذكر الحاشية أن بيانات الشحن لمطار صحار غير متوفرة.",
    207: "البضائع الواردة إلى الموانئ بآلاف الأطنان. قد يكون تقريب القيم سبب خمسة فروقات. حُفظت القيم كما طُبعت.",
    209: "النفط المشحون بآلاف البراميل. يختلف مجموع الأشهر بمقدار واحد في كل سنة، باتجاهين مختلفين.",
    283: "في الجدول العلوي فرق في إجمالي تكلفة المشاريع لعام 2023. في الجدول السفلي تحرّكت تسميات الصفوف أثناء الاستخراج. يظهر صف الصناعات في الأصل فوق الإجمالي، بينما ربط الاستخراج اسم الصناعات بصف الإجمالي.",
    293: "أعيد ربط المؤشرين بالسنوات والأوزان المشتركة. شمل فحص المواضع 84 خانة في لوحة المستهلكين و54 في لوحة المنتجين، مع حفظ الإشارات السالبة.",
    308: "تطابقت ألوان المفتاح وقيم 11 محافظة مع عمودَي وحدات المستشفيات بصفحة 307. يمثل الأزرق القطاع الحكومي والفيروزي القطاع الخاص. حُفظت تسميات الجزر والمفتاح مع أجزاء الخريطة.",
}
REASONS = {
    "estimated_or_unresolved": "قيم تقديرية أو غير محسومة",
    "value_conflict": "تعارض مع القيم",
    "incomplete_labels": "تسميات ناقصة",
    "axis_conflict": "تعارض تدريج المحور",
    "percentage_total": "مجموع النسب غير مكتمل",
    "unverified_source_table": "مصدر غير معتمد",
    "unverified_series_value": "قيمة غير مؤكدة",
}
STYLE = """body{background:#f3f5f7;color:#132c40;font:16px/1.7 Tahoma,Arial,sans-serif;margin:0}main{max-width:1060px;margin:auto;padding:1.4rem}h1,h2,p{margin:.5em 0}header{background:#103048;color:white;padding:1.6rem;border-radius:14px}nav{display:flex;gap:1rem;flex-wrap:wrap}a{color:#09736f}header a{color:#98ece1}article,details{background:white;border:1px solid #dde3e9;border-radius:10px;padding:1rem;margin:1rem 0}article{border-right:5px solid #12847b}article.hold{border-color:#c37a1e}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(440px,100%),1fr));gap:.8rem}img{max-width:100%;height:auto;display:block;margin:auto}summary{cursor:pointer;font-weight:bold}small{color:#456276}table{border-collapse:collapse;width:100%}td,th{text-align:right;padding:9px;border-bottom:1px solid #d9e1e6}th{background:#e8f2f5}bdi{font-variant-numeric:tabular-nums}.scroll{overflow:auto}details:target{outline:2px solid teal}h3{margin:0}section{margin-top:2rem}"""


def row_review(table: dict) -> str:
    """Show the actual source values only in this human review view."""
    rows = [r for r in table["row_quality"] if r["excluded_columns"]]
    scope = "حجب كامل" if table["review_scope"] == "table" else "حجب جزئي"
    columns = [c for c in range(len(table["column_paths"])) if c not in table["spacer_columns"]]
    headings = "".join(
        f"<th><bdi>{escape(' / '.join(table['column_paths'][c]) or str(c + 1))}</bdi></th>" for c in columns
    )
    parts = [
        f"<details><summary>{scope} · عدد الصفوف المتأثرة {len(rows)} · درجة الجدول {table['confidence']:.2f}</summary>",
        '<div class="scroll"><table><thead><tr><th>الصف</th><th>درجة الصف</th>',
        headings,
        "</tr></thead><tbody>",
    ]
    for review in rows:
        r = review["row"]
        parts.append(f"<tr><th>{r + 1}</th><td>{review['confidence']:.2f}</td>")
        for c in columns:
            value = escape(table["cells"][r][c])
            score = review["cell_confidence"][c]
            if c in review["excluded_columns"]:
                parts.append(f'<td style="background:#fff0dc;color:#803700"><bdi>{value}</bdi><br>محجوبة</td>')
            elif score is None:
                parts.append("<td></td>")
            else:
                parts.append(f"<td><bdi>{value}</bdi><br><small>{score:.2f}</small></td>")
        parts.append("</tr>")
    return "".join(parts) + "</tbody></table></div></details>"


def render(source: Path, folder: Path, output: Path) -> None:
    data = json.loads((folder / "pre_ingestion.json").read_text("utf8"))
    b = json.loads((folder / "benchmark.json").read_text("utf8"))
    if (
        b["failures"]
        or b["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
        or b["source_sha256"] != data["document"]["id"]
    ):
        raise ValueError("Run the benchmark on the matching source and export first")
    q = data["quality_report"]

    def picture(p: pymupdf.Page, clip: list | None = None) -> str:
        pix = p.get_pixmap(matrix=pymupdf.Matrix(1.9, 1.9), clip=pymupdf.Rect(clip) if clip else None)
        image = base64.b64encode(pix.tobytes("png")).decode("ascii")
        return f'<img loading="lazy" alt="صفحة {p.number + 1}" src="data:image/png;base64,{image}">'

    html = [
        f"""<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>مراجعة الكتاب الإحصائي 2025</title><style>{STYLE}</style><main>
    <header><small style="color:#bce8e6">سلطنة عُمان · الكتاب الإحصائي 2025 · أرقام صفحات ملف PDF</small>
    <h1>مراجعة الأدلة قبل الفهرسة</h1>
    <p>طابقت العينة {b["matched"]:,} خانة و{b["anchors_matched"]} فحصًا للسياق. بقي {q["tables_requiring_review"]} جداول و{b["visuals"]["charts_held"]} رسمًا للمراجعة. النتائج تخص العينة المختبرة.</p>
    <nav><a href="#cases">مراجعة الصفحات</a><a href="#qa">أسئلة الكتاب</a><a href="#charts">الرسوم البيانية</a></nav></header>
    <section id="cases"><h2>ما الذي بقي متاحًا للبحث؟</h2>
    <p>أُتيح جزء من {q["tables_partially_released"]} جداول. حُجبت {q["cells_withheld"]} خلية، منها خلايا {q["rows_withheld"]} صفوف حُجبت بالكامل. بقيت القيم السليمة متاحة في {q["rows_partially_released"]} صفًا إضافيًا.</p>
    <p>افتح تفاصيل الحجب لمقارنة القيم. تظهر الخلايا المحجوبة بالبرتقالي، ويبدأ ترقيم الصفوف من 1 بما فيها العناوين.</p>
    <p>تصف الدرجة قوة الدليل من 0 إلى 1. التطابق الحسابي يأخذ 1 والتقريب المقبول 0.95 والقيمة غير المفحوصة حسابيًا 0.85. سقف الصفحات المقروءة ضوئيًا 0.75. تدخل الخلايا المحجوبة بصفر في المتوسط. هذه الدرجات تقديرية ولا تقيس احتمال صحة الرقم.</p>"""
    ]
    with pymupdf.open(source) as pdf:
        for n, note in NOTES.items():
            held = [t for t in data["tables"] if t["page"] == n and t["requires_review"]]
            state = "للمراجعة" if held or n == 25 else "تم التحقق"
            css = "hold" if held or n == 25 else ""
            html.append(f'<article class="{css}" id="p{n}"><h3>صفحة {n} · {state}</h3><p>{note}</p>')
            for t in held:
                html.append(row_review(t))
                for c in t["checks"]:
                    if c["status"] != "mismatch":
                        continue
                    r, col = c["target"]
                    label = " / ".join(t["column_paths"][col])
                    if c["rule"] == "monthly_total" and r >= 13 and t["cells"][r - 13][0] != "Month":
                        label += " · " + t["cells"][r - 13][0]
                    html.append(
                        f"<p><bdi>{escape(label)}</bdi> · المطبوع <bdi>{c['observed']}</bdi> · المحسوب <bdi>{c['expected']}</bdi></p>"
                    )
            for page in sorted({ref["page"] for t in held for c in t["checks"] for ref in c.get("prior_operands", [])}):
                html.append(f'<a href="#p{page}">عرض بداية الجدول في صفحة {page}</a>')
            html.append(f"<details><summary>عرض الصفحة الأصلية</summary>{picture(pdf[n - 1])}</details></article>")
        html.append(
            """</section><section id="qa"><h2>أسئلة الكتاب</h2><p>يبحث كل اختبار بمفاتيح محددة في الأدلة المقبولة، ويقارن الناتج بإجابة مرجعية. تشمل الاختبارات الطرح والامتناع عند غموض السؤال أو عزل المصدر. لا تستخدم هذه المرحلة محرك استرجاع أو نموذج إجابة.</p><div class="scroll"><table><tr><th>السؤال</th><th>النتيجة</th><th>صفحة الدليل</th></tr>"""
        )
        for case in b["questions"]["cases"]:
            answer = {"ambiguous": "يحتاج تحديدًا", "abstain": "الدليل محجوب"}.get(case["answer"], case["answer"])
            pages = sorted({int(hit[1].split(":")[1]) for options in case["evidence"] for hit in options})
            links = "، ".join(f'<a href="#p{n}">{n}</a>' if n in NOTES else str(n) for n in pages)
            html.append(
                f'<tr><td dir="auto">{escape(case["question"])}</td><td><bdi>{escape(answer)}</bdi></td><td>{links}</td></tr>'
            )
        html.append(
            '</table></div></section><section id="charts"><h2>الرسوم البيانية</h2><p>الإطار البرتقالي يعني أن الرسم معزول. قد يكون اسم السلسلة معروفًا حتى لو بقيت قيمها تقديرية.</p><div class="grid">'
        )
        for f in data["figures"]:
            if f["role"] != "chart":
                continue
            v = f["verification"]
            state = "، ".join(REASONS.get(x, x) for x in v["reasons"]) or "نجح فحص الأدلة"
            css = "hold" if f["requires_review"] else ""
            labels = " · ".join(escape(s["label"]) for s in f["chart_data"].get("series", []))
            html.append(
                f'<article class="{css}"><h3>صفحة {f["page"]} · {escape(state)}</h3><small>{labels}</small>{picture(pdf[f["page"] - 1], f["bbox"])}</article>'
            )
    html.append("</div></section></main></html>")
    output.write_text("\n".join(html), "utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pdf", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    render(args.pdf, args.folder, args.output)
