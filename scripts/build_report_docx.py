"""Generate a polished, ready-to-submit 2-page Word report (DOCX) from verified results."""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_heading_bar(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:bottom w:val="single" w:sz="10" w:space="2" w:color="0F766E"/>'
        "</w:pBdr>"
    )
    p_pr.append(p_bdr)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    hdr = tbl.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(8.3)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_bg(hdr[i], "0F766E")

    for idx, row_data in enumerate(rows):
        cells = tbl.add_row().cells
        bg = "F1F5F9" if idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row_data):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            r.font.size = Pt(8.3)
            set_cell_bg(cells[i], bg)


def build_report(output_path: Path) -> None:
    doc = Document()

    for s in doc.sections:
        s.top_margin = Inches(0.5)
        s.bottom_margin = Inches(0.5)
        s.left_margin = Inches(0.55)
        s.right_margin = Inches(0.55)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(9.3)
    style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Banner
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = banner.rows[0].cells[0]
    set_cell_bg(c, "0F172A")
    tp = c.paragraphs[0]
    tp.paragraph_format.space_before = Pt(10)
    tp.paragraph_format.space_after = Pt(2)
    r1 = tp.add_run("Generalized AI Question Demand Estimation System")
    r1.bold = True
    r1.font.size = Pt(16)
    r1.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    tp2 = c.add_paragraph()
    tp2.paragraph_format.space_before = Pt(0)
    tp2.paragraph_format.space_after = Pt(9)
    r2 = tp2.add_run(
        "Wakefit Assessment (Zolilo Hiring Test)  |  India Market  |  Approach, Architecture & Verified Results"
    )
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = RGBColor(0x99, 0xF6, 0xE4)

    # 1. Executive Summary
    add_heading_bar(doc, "1. Executive Summary")
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.add_run(
        "AI platforms (ChatGPT, Gemini, Perplexity) do not publicly disclose per-prompt monthly volumes. "
        "Instead of fabricating exact prompt counts, this system delivers a generalized, zero-upload "
        "prototype that estimates a "
    )
    p.add_run("Relative Monthly Demand Index (0–100)").bold = True
    p.add_run(", ")
    p.add_run("cohort share (%)").bold = True
    p.add_run(", ")
    p.add_run("demand tier").bold = True
    p.add_run(", and a ")
    p.add_run("calibrated confidence score (strictly capped at 85%)").bold = True
    p.add_run(
        " by combining five independent public proxies. Zero product names, brands, keywords, or questions "
        "are hardcoded anywhere in the application logic — new questions from any domain work immediately."
    )

    # 2. Architecture & Data Sources
    add_heading_bar(doc, "2. Architecture & Data Sources")
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(4)
    p2.add_run("Pipeline: ").bold = True
    p2.add_run(
        "Input Questions -> NLP Preprocessing (spaCy en_core_web_sm + currency/intent extraction) -> "
        "Live & Local Signal Collection -> Semantic Matching (all-MiniLM-L6-v2, 384-dim, 0.55 keyword threshold) -> "
        "Per-Question Re-Normalized Weighted Index + 3-Pillar Confidence -> Interactive Streamlit Dashboard."
    )
    add_styled_table(
        doc,
        ["Signal", "Weight", "Collection Method", "Key Safeguard"],
        [
            [
                "Google Suggest (India)",
                "28%",
                "Live HTTP GET (client=chrome, gl=in)",
                "Uses mean suggestrelevance + exact precision; capped at 95 (24h local cache)",
            ],
            [
                "Google Trends (India)",
                "28%",
                "Dynamic CSV parser (92 days, Sep–Dec 2026)",
                "Strips metadata & country suffixes; handles <1; auto-skipped if unmatched",
            ],
            [
                "Wikimedia Pageviews",
                "14%",
                "Live MediaWiki Search + REST API (3 mo)",
                "log10-scaled (0–95); 0.80× specificity discount on budget-constrained queries",
            ],
            [
                "WildChat-1M (India)",
                "15%",
                "HF streaming (10k scanned -> 856 prompts)",
                "Never downloads 3.36 GB; user turns only; configurable up to 50k",
            ],
            [
                "Ahrefs Ordinal Band",
                "15%",
                "Optional local CSV (never scraped)",
                "Explicit log10 ordinal tier (0–6); never sums related keywords blindly",
            ],
        ],
    )

    # 3. Scoring & Calibrated Confidence
    add_heading_bar(doc, "3. Scoring Formula & Why Confidence Is Capped at 85%")
    p3 = doc.add_paragraph()
    p3.paragraph_format.space_after = Pt(3)
    p3.add_run("Demand Index(q) = Σ (w̃_s × Score_s(q))   |   ").bold = True
    p3.add_run(
        "Weights automatically re-normalize per question across active/matched signals so unseen domains are never penalized.\n"
    )
    p3.add_run(
        "Confidence(q) = min(85%,  0.40 × Coverage  +  0.35 × Match Quality  +  0.25 × Inter-Signal Agreement)"
    ).bold = True
    p3.add_run(
        "\nIndirect proxies can never guarantee 100% certainty about private AI platform logs. "
        "Zero WildChat matches lowers coverage; broad Wikipedia topics score lower than exact Trends matches; "
        "and contradicting signals (e.g., Trends ≈ 0 vs. high Autocomplete) actively reduce confidence."
    )

    # 4. Wakefit Results
    add_heading_bar(doc, "4. Verified Results — Wakefit Test Questions (Zero Uploads, Live)")
    add_styled_table(
        doc,
        ["Rank", "Question", "Index", "Share", "Confidence", "Suggest IN", "Wiki/mo", "Trends", "WildChat"],
        [
            ["1", "Which is the best mattress in India?", "37.67", "28.80%", "61.2% (Med)", "63.72", "3,737", "22.35", "0.0"],
            ["2", "Which mattress is good for back pain?", "37.52", "28.68%", "59.3% (Med)", "68.70", "3,396", "17.24", "0.0"],
            ["3", "Is Wakefit better than Sleepwell?", "29.68", "22.69%", "56.2% (Med)", "68.00", "783", "0.31", "0.0"],
            ["4", "Which mattress should I buy under ₹20,000?", "25.94", "19.83%", "57.1% (Med)", "56.12", "3,737*", "0.00", "0.0"],
        ],
    )
    pn = doc.add_paragraph()
    pn.paragraph_format.space_before = Pt(2)
    pn.paragraph_format.space_after = Pt(4)
    rn = pn.add_run(
        "*Includes 0.80× specificity discount on the broad Mattress Wikipedia article. "
        "Google Trends summary (2026-09-29 to 2026-12-29): best mattress in India (22.35, 33.7% active days), "
        "mattress for back pain (17.24, 25.0%), Wakefit vs Sleepwell (0.31, 1.1%), mattress under 20000 (0.00, 0.0%). "
        "WildChat-1M (10k streamed -> 295 India conversations, #7 country globally, 856 user prompts, 286 English) "
        "had 0 mattress hits > 0.45 similarity (closest: 0.192–0.321), reflecting early WildChat’s technical chat skew. "
        "Wakefit vs Sleepwell showed the lowest agreement (44%), honestly flagging Trends vs. Autocomplete divergence."
    )
    rn.italic = True
    rn.font.size = Pt(7.9)
    rn.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # 5. Cross-Domain Generalization
    add_heading_bar(doc, "5. Generalization Proof — Unseen Cross-Domain Questions (Zero CSV Matches)")
    add_styled_table(
        doc,
        ["Rank", "Unseen Question", "Intent", "Index", "Confidence", "Suggest IN", "Wiki/mo", "Trends Match"],
        [
            ["1", "Is iPhone 16 better than Samsung S25?", "comparison", "54.72", "54.4%", "73.62", "59,224", "None"],
            ["2", "Which running shoes are good under ₹5,000?", "price_budget", "40.86", "52.9%", "57.85", "10,023", "None"],
            ["3", "Which is the best laptop for coding in India?", "recommendation", "33.59", "47.9%", "35.22", "15,488", "None"],
            ["4", "How do I start a SIP mutual fund in India?", "informational", "20.05", "50.6%", "20.45", "373", "None"],
        ],
    )

    # 6. Engineering Quality, Bugs Fixed & Fallbacks
    add_heading_bar(doc, "6. Key Bugs Caught & Fixed During Development")
    add_styled_table(
        doc,
        ["Issue Discovered", "Root Cause", "Resolution"],
        [
            [
                "Fallback false match (laptop -> mattress at 0.866)",
                "IDF crushed shared topic noun in tiny 4-row corpus; OOV nouns dropped from L2 norm",
                "Disabled aggressive IDF (<20 docs), down-weighted generic modifiers, kept OOV tokens in norm (0.866 -> 0.045)",
            ],
            [
                "Cross-domain MiniLM false hit (0.487)",
                "Default 0.40 keyword similarity threshold was too permissive",
                "Raised keyword threshold to 0.55 -> 0 false matches across all 4 cross-domain tests",
            ],
            [
                "Suggest 100.0 saturation inverted ranking",
                "top_relevance + count/10 saturated both back pain and Wakefit vs Sleepwell to 100.0",
                "Switched to mean relevance + count/15 + exact precision (cap 95); restored expected ranking",
            ],
            [
                "Artificial overconfidence (100% illusion)",
                "Hardcoded 0.85 match quality on any non-empty live API hit",
                "Replaced with 3-pillar Coverage + Quality + Agreement model capped at 85%",
            ],
            [
                "Slow offline MiniLM startup",
                "HF Hub HEAD retries when cached offline",
                "Added local_files_only=True load priority + O(N) in-memory embedding cache",
            ],
        ],
    )

    # 7. Fallbacks, Limitations & Deployment
    add_heading_bar(doc, "7. Reliability, Limitations & Deployment")
    bullets = [
        (
            "5 Fallback Layers: ",
            "24h live API cache + graceful available=False degradation; per-question weight re-normalization; "
            "spaCy -> blank+regex -> pure regex NLP fallback; cached MiniLM -> scikit-learn TF-IDF -> NumPy cosine; "
            "fault-tolerant WildChat streaming with partial-save safety.",
        ),
        (
            "Verification: ",
            "8/8 automated unit & integration tests passed (tests/test_pipeline.py). "
            "Streamlit AppTest verified all 3 tabs render with 0 exceptions and 0 deprecation warnings.",
        ),
        (
            "Honest Limitations: ",
            "Outputs are relative demand proxies (0–100), not exact AI prompt counts — absolute counts require calibration "
            "against proprietary prompt logs. Ahrefs is not auto-scraped due to Cloudflare/anti-bot protection. "
            "Scaling WildChat streaming to 50k+ (or adding Reddit/Quora India corpora) improves niche product coverage.",
        ),
        (
            "Deployment & Stack: ",
            "Python 3.10 · Streamlit · Pandas · NumPy · Plotly · spaCy · Sentence Transformers · Scikit-learn · "
            "Hugging Face Datasets · Requests · tqdm. Local: streamlit run app.py. "
            "Recommended free cloud deploy: Hugging Face Spaces (Streamlit SDK, 16 GB RAM free tier) or Streamlit Community Cloud.",
        ),
    ]
    for lead, body in bullets:
        bp = doc.add_paragraph(style="List Bullet")
        bp.paragraph_format.space_before = Pt(1)
        bp.paragraph_format.space_after = Pt(2.5)
        rl = bp.add_run(lead)
        rl.bold = True
        rl.font.size = Pt(8.6)
        rb = bp.add_run(body)
        rb.font.size = Pt(8.6)

    doc.save(output_path)
    print("Saved DOCX report:", output_path)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "Wakefit_AI_Demand_Estimator_Report.docx"
    build_report(out)
