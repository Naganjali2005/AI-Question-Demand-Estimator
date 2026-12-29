"""Generate a crisp, human-readable 2-page Word report (DOCX) with no company branding."""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_padding(cell, top: int = 45, bottom: int = 45, left: int = 75, right: int = 75) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tc_pr.append(tc_mar)


def add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6.5)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.keep_with_next = True
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        '<w:bottom w:val="single" w:sz="8" w:space="1" w:color="0F766E"/>'
        "</w:pBdr>"
    )
    p_pr.append(p_bdr)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(10.0)
    r.font.color.rgb = RGBColor(0x0F, 0x76, 0x6E)


def add_body(doc: Document, text: str, space_after: float = 2.2, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.05
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.bold = True
        rp.font.size = Pt(8.3)
        rp.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    r = p.add_run(text)
    r.font.size = Pt(8.3)
    r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None) -> None:
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.style = "Table Grid"

    tbl_pr = tbl._tbl.tblPr
    tbl_pr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    if col_widths:
        total_dxa = int(round(sum(col_widths) * 1440))
        tbl_pr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
        tbl_grid = tbl._tbl.tblGrid
        if tbl_grid is not None:
            for gc in list(tbl_grid):
                tbl_grid.remove(gc)
            for w_in in col_widths:
                tbl_grid.append(parse_xml(f'<w:gridCol {nsdecls("w")} w:w="{int(round(w_in * 1440))}"/>'))

    # Subtle borders
    tbl_borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="0F766E"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(tbl_borders)

    hdr_cells = tbl.rows[0].cells
    for i, h in enumerate(headers):
        cell = hdr_cells[i]
        cell.text = ""
        if col_widths:
            w_dxa = int(round(col_widths[i] * 1440))
            cell.width = Inches(col_widths[i])
            tc_pr = cell._tc.get_or_add_tcPr()
            for old_w in tc_pr.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tcW'):
                tc_pr.remove(old_w)
            tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))
        set_cell_bg(cell, "0F766E")
        set_cell_padding(cell, top=36, bottom=36, left=55, right=55)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(7.6)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        cells = tbl.add_row().cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for i, val in enumerate(row_vals):
            cell = cells[i]
            cell.text = ""
            if col_widths:
                w_dxa = int(round(col_widths[i] * 1440))
                cell.width = Inches(col_widths[i])
                tc_pr = cell._tc.get_or_add_tcPr()
                for old_w in tc_pr.findall('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tcW'):
                    tc_pr.remove(old_w)
                tc_pr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{w_dxa}" w:type="dxa"/>'))
            set_cell_bg(cell, bg)
            set_cell_padding(cell, top=28, bottom=28, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.03
            r = p.add_run(str(val))
            r.font.size = Pt(7.5)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def build_report(output_path: Path) -> None:
    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.42)
        section.bottom_margin = Inches(0.38)
        section.left_margin = Inches(0.50)
        section.right_margin = Inches(0.50)
        # Subtle footer with page numbers
        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("AI Question Demand Estimation System  ·  Approach & Results Summary")
        fr.font.size = Pt(7.5)
        fr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(8.6)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Clean Title Block
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(1)
    tr = title_p.add_run("Estimating Relative Monthly Demand for AI Questions in India")
    tr.bold = True
    tr.font.size = Pt(15.5)
    tr.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_before = Pt(0)
    sub_p.paragraph_format.space_after = Pt(5)
    p_pr = sub_p._p.get_or_add_pPr()
    p_pr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="16" w:space="4" w:color="0F766E"/>'
            "</w:pBdr>"
        )
    )
    sr = sub_p.add_run(
        "Approach, System Design, Verified Results & Key Learnings  |  "
        "Python · Streamlit · spaCy · Sentence Transformers · Hugging Face Datasets"
    )
    sr.font.size = Pt(8.4)
    sr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # ========================== PAGE 1 ==========================
    add_section_heading(doc, "1. The Problem and How I Approached It")
    add_body(
        doc,
        "AI platforms like ChatGPT, Gemini, and Perplexity do not publish how often users ask individual questions "
        "each month. Rather than guessing exact prompt counts from thin air, I built a system that estimates what "
        "public data can actually support: a relative monthly demand index (0–100), each question's share within "
        "the evaluated group (%), a plain demand tier, and a realistic confidence score.",
    )
    add_body(
        doc,
        "I also designed it to behave like a general tool rather than a one-off script. Nothing is hardcoded — "
        "there are no fixed brands, product names, keywords, or sample answers inside the core logic. Anyone can "
        "paste a new set of questions from any domain into the Streamlit app and get ranked, explainable results "
        "without uploading a single file.",
    )

    add_section_heading(doc, "2. End-to-End Workflow")
    add_body(
        doc,
        "1) Question Cleanup & Intent Detection (src/nlp_processor.py): Uses spaCy (en_core_web_sm) with a regex "
        "fallback to normalize phrasing and currency values (e.g., \"₹20,000\" -> \"20000\", \"Rs. 15k\" -> \"15000\"), "
        "detect general intent (comparison, price/budget, problem/solution, recommendation, informational), and "
        "pull out clean search phrases and core topic concepts.",
        space_after=2.0,
    )
    add_body(
        doc,
        "2) Multi-Signal Data Collection: Queries live public endpoints (cached locally for 24 hours so repeated "
        "runs stay fast and polite) alongside a streamed sample of real Indian AI conversations and any matching "
        "local search data.",
        space_after=2.0,
    )
    add_body(
        doc,
        "3) Semantic Matching (src/semantic_matcher.py): Encodes text with cached 384-dim all-MiniLM-L6-v2 embeddings "
        "and cosine similarity (0.55 threshold for keywords, 0.45 for AI prompts). On lightweight environments without "
        "PyTorch, it falls back seamlessly to scikit-learn TF-IDF and then to a built-in NumPy cosine scorer.",
        space_after=2.0,
    )
    add_body(
        doc,
        "4) Weighted Scoring & Explanation (src/demand_estimator.py): Re-normalizes weights per question across only "
        "the signals that actually apply, computes the 0–100 index and 3-pillar confidence score, and prints a "
        "plain-English breakdown for each question inside the dashboard.",
    )

    add_section_heading(doc, "3. Why These Five Indirect Signals?")
    add_table(
        doc,
        ["Signal", "Wt.", "How It Is Collected", "What It Measures & Practical Safeguard"],
        [
            [
                "Google Suggest (IN)",
                "28%",
                "Live HTTP GET (suggestqueries.google.com, gl=in)",
                "Real-time Indian autocomplete completions (up to 15), mean suggestrelevance, and exact-phrase precision. Capped at 95 to avoid saturation.",
            ],
            [
                "Google Trends (IN)",
                "28%",
                "Dynamic CSV parser (92 daily rows, Sep–Dec 2026)",
                "Mean interest (50%), recent 25% momentum (30%), and non-zero active day share (20%). Strips metadata rows, country suffixes, and <1 entries.",
            ],
            [
                "Wikimedia Views",
                "14%",
                "Live MediaWiki Search + Analytics REST API (3 mo)",
                "Real monthly human Wikipedia pageviews (log10-scaled to 0–95). Uses a 0.80x discount when a question adds a narrow budget limit.",
            ],
            [
                "WildChat-1M (IN)",
                "15%",
                "HF streaming (10k scanned -> 856 user prompts)",
                "Real AI prompts filtered to India (user turns only) without downloading the 3.36 GB archive. Expandable to 50k inside the app.",
            ],
            [
                "Ahrefs Ordinal",
                "15%",
                "Optional local CSV enrichment (not scraped)",
                "Preserves reported threshold bands verbatim on a log10 ordinal tier (0–6). Related keywords are never blindly summed together.",
            ],
        ],
        col_widths=[1.25, 0.42, 2.25, 3.54],
    )
    add_body(
        doc,
        "Ahrefs' free tool is gated behind anti-bot verification and its API is paid, so I deliberately avoided "
        "scraping it. Adding live Google Suggest (India) and Wikimedia Pageviews gave the app fresh, zero-upload "
        "coverage for any new domain while keeping optional Ahrefs CSV support available.",
        space_after=3.0,
        bold_prefix="Why not scrape Ahrefs? ",
    )

    add_section_heading(doc, "4. Scoring Formula & Honest Confidence (Capped at 85%)")
    add_body(
        doc,
        "Demand Index(q) = sum of (re-normalized weight x signal score) across the active, matched signals for q. "
        "If a local dataset does not cover an unseen topic, its weight is redistributed across the signals that do — "
        "so new domains are never unfairly penalized toward zero.",
        space_after=2.5,
    )
    add_body(
        doc,
        "Confidence(q) = min(85%,  0.40 x Coverage  +  0.35 x Match Quality  +  0.25 x Signal Agreement). "
        "Earlier in testing, confidence looked artificially close to 100% because every non-empty API response "
        "received a hardcoded 0.85 quality score. Since indirect proxies can never verify private AI chat logs, "
        "confidence is now capped strictly at 85%. Coverage reflects how many signals returned real evidence "
        "(0 WildChat hits lowers coverage); Match Quality reflects how directly a proxy fits the exact question "
        "(exact Trends > broad Wikipedia article); and Signal Agreement penalizes contradictions (e.g., high "
        "autocomplete interest alongside near-zero daily Google Trends).",
    )

    # Compact WildChat snapshot box on bottom of page 1
    add_section_heading(doc, "5. Snapshot of the Streamed AI Conversation Sample (WildChat-1M)")
    add_table(
        doc,
        ["Conversations Scanned", "India Matches (Rank)", "Valid User Prompts", "Top Languages in India Sample", "Scan Time"],
        [
            ["10,000 (streamed)", "296 (#7 globally; 295 non-empty)", "856 (user role only)", "English (286), Latin (3), Sotho (2), Maori (2), others (2)", "~29 seconds"],
        ],
        col_widths=[1.25, 1.85, 1.25, 2.35, 0.76],
    )
    add_body(
        doc,
        "Top countries seen in the same 10k slice were China (2,478), US (1,176), Russia (963), Canada (356), "
        "Hong Kong (341), France (320), and India (296). Streaming keeps disk usage tiny (1.2 MB CSV vs. 3.36 GB full dataset).",
        space_after=1.0,
    )

    # ========================== PAGE 2 ==========================
    doc.add_page_break()

    add_section_heading(doc, "6. Results on the Four Sample Questions (Zero Manual Uploads)")
    add_body(
        doc,
        "Active backends during evaluation: spaCy (en_core_web_sm), Sentence Transformers (all-MiniLM-L6-v2, 384-dim), "
        "live Google Suggest (India), live Wikimedia Pageviews (last 3 completed months), Google Trends India CSV "
        "(2026-09-29 to 2026-12-29), and WildChat-1M India (856 user prompts).",
        space_after=3.0,
    )
    add_table(
        doc,
        ["#", "Question", "Intent", "Index", "Share", "Confidence", "Suggest", "Wiki/mo", "Trends", "WC"],
        [
            ["1", "Which is the best mattress in India?", "recommendation", "37.67", "28.8%", "61.2% (Med)", "63.7", "3,737", "22.35", "0"],
            ["2", "Which mattress is good for back pain?", "problem_solution", "37.52", "28.7%", "59.3% (Med)", "68.7", "3,396", "17.24", "0"],
            ["3", "Is Wakefit better than Sleepwell?", "comparison", "29.68", "22.7%", "56.2% (Med)", "68.0", "783", "0.31", "0"],
            ["4", "Which mattress should I buy under ₹20,000?", "price_budget", "25.94", "19.8%", "57.1% (Med)", "56.1", "3,737*", "0.00", "0"],
        ],
        col_widths=[0.28, 2.38, 1.0, 0.50, 0.50, 0.80, 0.54, 0.62, 0.52, 0.32],
    )
    add_body(
        doc,
        "*A 0.80x specificity discount reduced the Wikipedia contribution from 56.6 to 45.3 because the general "
        "Mattress article does not directly measure the \"under ₹20,000\" price constraint. "
        "Google Trends summary: best mattress in India averaged 17.27 (33.7% active days), mattress for back pain "
        "averaged 10.89 (25.0%), Wakefit vs Sleepwell averaged 0.05 (1.1%), and mattress under 20000 stayed at 0.00.",
        space_after=2.5,
    )
    add_body(
        doc,
        "Broad buying intent (#1) and problem-driven intent (#2) finish nearly tied (~28.8% vs. 28.7% share), "
        "supported by both Google Trends and Indian autocomplete data. The brand comparison (#3) comes in third "
        "with the lowest inter-signal agreement (44%, vs. 64% for #1) because autocomplete interest is strong (68.0) "
        "while daily Trends activity is nearly flat (0.31). The budget query (#4) ranks fourth with lower autocomplete "
        "precision and zero daily Trends spikes. WildChat returned zero matches above 0.45 similarity (closest: "
        "0.192–0.321), which makes sense because early WildChat conversations skew heavily toward general and coding chat.",
        bold_prefix="How to read these results: ",
    )

    add_section_heading(doc, "7. Testing Generalization on Completely Unseen Topics")
    add_body(
        doc,
        "To verify that the system truly generalizes, I entered four unrelated questions with zero code or config changes. "
        "None of them matched the local Trends CSV (zero false positives), so weights automatically shifted to live signals + WildChat:",
        space_after=3.0,
    )
    add_table(
        doc,
        ["#", "Unseen Question", "Intent", "Index", "Confidence", "Suggest IN", "Wiki / mo", "Trends Match"],
        [
            ["1", "Is iPhone 16 better than Samsung S25?", "comparison", "54.72", "54.4%", "73.6", "59,224", "None"],
            ["2", "Which running shoes are good under ₹5,000?", "price_budget", "40.86", "52.9%", "57.9", "10,023", "None"],
            ["3", "Which is the best laptop for coding in India?", "recommendation", "33.59", "47.9%", "35.2", "15,488", "None"],
            ["4", "How do I start a SIP mutual fund in India?", "informational", "20.05", "50.6%", "20.5", "373", "None"],
        ],
        col_widths=[0.28, 2.65, 1.0, 0.52, 0.72, 0.72, 0.76, 0.81],
    )
    add_body(
        doc,
        "The ranking lines up naturally with everyday consumer interest in India. Confidence is slightly lower than "
        "for the matched set (47.9–54.4% vs. 56.2–61.2%), which is the exact behavior you want when fewer independent signals apply.",
        space_after=2.0,
    )

    add_section_heading(doc, "8. Real Bugs Caught and Fixed During Testing")
    add_table(
        doc,
        ["What Went Wrong", "Why It Happened", "How I Fixed It"],
        [
            [
                "Fallback TF-IDF matched laptop -> mattress (0.866)",
                "In a 4-row corpus, IDF crushed the shared topic noun while generic modifiers (\"best\", \"india\") dominated; unseen nouns dropped out of the L2 norm",
                "Damped IDF for small corpora (<20 docs), down-weighted generic modifiers, kept unseen tokens in the L2 norm -> similarity dropped 0.866 -> 0.045",
            ],
            [
                "MiniLM matched laptop -> mattress (0.487)",
                "Initial 0.40 embedding keyword threshold was too loose for short shopping queries",
                "Raised default keyword cosine threshold to 0.55 -> zero false matches across all four unseen questions",
            ],
            [
                "Google Suggest saturated at 100.0",
                "Using top suggestrelevance + count/10 pushed two different queries to 100.0 and flipped the expected order",
                "Switched to mean relevance across all completions, scaled breadth vs. 15, added exact-phrase precision, capped at 95",
            ],
            [
                "Confidence looked unrealistically high",
                "Hardcoded 0.85 match quality for any non-empty live API hit masked uncertainty and disagreement",
                "Replaced with the 3-pillar Coverage + Match Quality + Agreement score capped strictly at 85%",
            ],
            [
                "Slow startup when offline",
                "SentenceTransformer retried Hugging Face Hub checks before using local cache",
                "Tried local_files_only=True first and added in-memory embedding caching for instant re-runs",
            ],
        ],
        col_widths=[1.88, 2.68, 2.90],
    )

    add_section_heading(doc, "9. Reliability, Limitations & What Comes Next")
    add_body(
        doc,
        "Five built-in fallback layers keep the app stable: (1) 24-hour API cache + 8s timeout + graceful skipping on failure; "
        "(2) per-question weight re-normalization; (3) spaCy -> blank+regex -> pure regex NLP fallback; "
        "(4) cached MiniLM -> scikit-learn TF-IDF -> NumPy cosine similarity fallback; and (5) fault-tolerant WildChat streaming "
        "with malformed-row skipping and partial saves. Verification: 8/8 unit & integration tests passed, and a headless "
        "Streamlit AppTest check confirmed all three tabs render with zero exceptions and zero deprecation warnings.",
        bold_prefix="Reliability & Testing: ",
        space_after=2.5,
    )
    add_body(
        doc,
        "Outputs represent a relative demand index (0–100), not exact monthly AI prompt counts — converting to true counts "
        "requires calibration against real prompt or referral telemetry. Early WildChat-1M slices under-represent retail "
        "shopping queries; scaling to 50,000+ conversations or adding Indian Q&A communities would strengthen coverage. "
        "Google Trends daily exports zero out very low-volume terms and rescale within each batch. Finally, expired cache "
        "entries (>24h) are currently skipped when offline rather than served as stale fallback.",
        bold_prefix="Honest Limitations: ",
        space_after=2.5,
    )
    add_body(
        doc,
        "Next practical upgrades would be stale-cache fallback and parallel HTTP requests for large question batches (50+ rows), "
        "broader conversational QA corpora beyond WildChat-1M, and monotonic calibration once any ground-truth prompt volumes "
        "are available. Source code is live at github.com/Naganjali2005/AI-Question-Demand-Estimator — ready to run locally "
        "(streamlit run app.py) or deploy directly on Streamlit Community Cloud / Hugging Face Spaces.",
        bold_prefix="Next Steps & Deployment: ",
        space_after=0.0,
    )

    doc.save(output_path)
    print("Saved 2-page DOCX:", output_path)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "AI_Question_Demand_Estimation_Report.docx"
    build_report(out)
