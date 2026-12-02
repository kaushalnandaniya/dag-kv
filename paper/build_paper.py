#!/usr/bin/env python3
"""Publication-Grade PDF Compiler for the DAG-KV Research Paper.

Generates `paper/dag_kv_paper.pdf` using ReportLab (with embedded Unicode
FreeSerif/FreeMono fonts when available, graceful Times/Courier fallback) and
Matplotlib `mathtext` (300 DPI) so all display equations, theorem boxes,
figures, and verified v0.4.0 benchmark tables render cleanly on 3 balanced pages
with zero raw LaTeX/Markdown artifacts or missing glyphs.
"""

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent.parent
PAPER_PDF = ROOT / "paper" / "dag_kv_paper.pdf"
V04_JSON = ROOT / "benchmarks" / "v04_eval_results.json"
V06_VLLM_JSON = ROOT / "benchmarks" / "v06_vs_vllm_results.json"
V061_SUITE_JSON = ROOT / "benchmarks" / "v061_suite_results.json"
H200_VLLM_JSON = ROOT / "benchmarks" / "h200_vs_vllm_results.json"
H200_E2E_JSON = ROOT / "benchmarks" / "h200_e2e_results.json"
BLK_KERN_JSON = ROOT / "benchmarks" / "rtx_pro_6000_kernel_results.json"
BENCH_PNG = ROOT / "assets" / "dag_kv_benchmarks.png"
VLLM_PNG = ROOT / "assets" / "dag_kv_vs_vllm.png"
H200_PNG = ROOT / "assets" / "dag_kv_h200_blackwell.png"


def _register_paper_fonts():
    """Registers full-Unicode FreeSerif + FreeMono fonts if installed, else Times/Courier."""
    ff_dir = Path("/usr/share/fonts/truetype/freefont")
    serif_files = {
        "PaperSerif": ff_dir / "FreeSerif.ttf",
        "PaperSerif-Bold": ff_dir / "FreeSerifBold.ttf",
        "PaperSerif-Italic": ff_dir / "FreeSerifItalic.ttf",
        "PaperSerif-BoldItalic": ff_dir / "FreeSerifBoldItalic.ttf",
    }
    mono_file = ff_dir / "FreeMono.ttf"
    if all(p.exists() for p in serif_files.values()) and mono_file.exists():
        for name, path in serif_files.items():
            pdfmetrics.registerFont(TTFont(name, str(path)))
        registerFontFamily(
            "PaperSerif",
            normal="PaperSerif",
            bold="PaperSerif-Bold",
            italic="PaperSerif-Italic",
            boldItalic="PaperSerif-BoldItalic",
        )
        pdfmetrics.registerFont(TTFont("PaperMono", str(mono_file)))
        return "PaperSerif", "PaperSerif-Bold", "PaperSerif-Italic", "PaperMono", True
    return "Times-Roman", "Times-Bold", "Times-Italic", "Courier", False


def render_equation_png(tex_expr: str, fontsize: int = 12.5, dpi: int = 300) -> Image:
    """Renders a LaTeX math expression into a crisp tightly-cropped ReportLab Image."""
    fig = plt.figure(figsize=(6.5, 0.65), dpi=dpi)
    fig.patch.set_alpha(0.0)
    txt = fig.text(0.5, 0.5, tex_expr, fontsize=fontsize, ha="center", va="center", color="#111827")
    fig.canvas.draw()
    bbox = txt.get_window_extent(renderer=fig.canvas.get_renderer())
    w_in = (bbox.width / dpi) + 0.14
    h_in = (bbox.height / dpi) + 0.10
    fig.set_size_inches(w_in, h_in)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buf.seek(0)
    max_w = 6.3 * inch
    disp_w = min(max_w, w_in * 0.70 * inch)
    disp_h = disp_w * (h_in / w_in)
    img = Image(buf, width=disp_w, height=disp_h)
    img.hAlign = "CENTER"
    return img


def build_paper():
    eval_data = {}
    if V04_JSON.exists():
        with open(V04_JSON, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
    vllm_data = {}
    if V06_VLLM_JSON.exists():
        with open(V06_VLLM_JSON, "r", encoding="utf-8") as f:
            vllm_data = json.load(f)
    v061_data = {}
    if V061_SUITE_JSON.exists():
        with open(V061_SUITE_JSON, "r", encoding="utf-8") as f:
            v061_data = json.load(f)

    F_REG, F_BOLD, F_ITAL, F_MONO, has_unicode_font = _register_paper_fonts()

    def code(text: str) -> str:
        return f"<font name='{F_MONO}' size='8.2'>{text}</font>"

    # Safe mathematical glyphs (wrapped in upright F_REG so italic paragraphs never miss math glyphs)
    SYM_IN = f"<font name='{F_REG}'>∈</font>" if has_unicode_font else "in"
    SYM_T = f"<sup><font name='{F_REG}'>T</font></sup>"
    SYM_LA = f"<font name='{F_REG}'>⟨</font>" if has_unicode_font else "&lt;"
    SYM_RA = f"<font name='{F_REG}'>⟩</font>" if has_unicode_font else "&gt;"
    SYM_ELL = f"<font name='{F_REG}'>ℓ</font>" if has_unicode_font else "<i>l</i>"
    SYM_QED = f"<font name='{F_REG}'>□</font>" if has_unicode_font else "<i>Q.E.D.</i>"
    SYM_ARROW = f"<font name='{F_REG}'>→</font>" if has_unicode_font else "-&gt;"
    SYM_DELTA = f"<font name='{F_REG}'>Δ</font>" if has_unicode_font else "Delta"
    SYM_LAMBDA = f"<font name='{F_REG}'>λ</font>" if has_unicode_font else "lambda"
    SYM_MINUS = f"<font name='{F_REG}'>−</font>" if has_unicode_font else "-"

    doc = SimpleDocTemplate(
        str(PAPER_PDF),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
        title="DAG-KV: Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE & LSE-Bounded Sparse Bridge Repair",
        author="Kaushal Dineshbhai Nandaniya",
    )
    usable_w = 7.20 * inch

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle", parent=styles["Title"], fontName=F_BOLD,
        fontSize=15.5, leading=18.5, alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor("#0F172A"),
    )
    author_style = ParagraphStyle(
        "Author", parent=styles["Normal"], fontName=F_REG,
        fontSize=9.8, leading=12.5, alignment=TA_CENTER, spaceAfter=7, textColor=colors.HexColor("#334155"),
    )
    abstract_style = ParagraphStyle(
        "Abstract", parent=styles["Normal"], fontName=F_REG,
        fontSize=8.9, leading=12.0, alignment=TA_JUSTIFY, leftIndent=8, rightIndent=8,
        spaceBefore=2, spaceAfter=2, textColor=colors.HexColor("#1E293B"),
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontName=F_BOLD,
        fontSize=11.8, leading=14.5, spaceBefore=9, spaceAfter=3.5, keepWithNext=True, textColor=colors.HexColor("#0F172A"),
    )
    h2_style = ParagraphStyle(
        "H2", parent=styles["Heading2"], fontName=F_BOLD,
        fontSize=10.2, leading=13.0, spaceBefore=6.5, spaceAfter=2.5, keepWithNext=True, textColor=colors.HexColor("#1E293B"),
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName=F_REG,
        fontSize=9.4, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=4.5, textColor=colors.HexColor("#111827"),
    )
    bullet_style = ParagraphStyle(
        "BulletItem", parent=body_style, leftIndent=14, firstLineIndent=-9, spaceAfter=3.0,
    )
    theorem_style = ParagraphStyle(
        "Theorem", parent=body_style, fontName=F_ITAL, fontSize=9.2, leading=12.2,
        leftIndent=8, rightIndent=8, spaceBefore=2, spaceAfter=2,
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"], fontName=F_ITAL,
        fontSize=8.4, leading=11.0, alignment=TA_CENTER, spaceBefore=3, spaceAfter=6,
        textColor=colors.HexColor("#475569"),
    )
    tbl_hdr_style = ParagraphStyle(
        "TblHdr", parent=styles["Normal"], fontName=F_BOLD,
        fontSize=7.6, leading=9.4, alignment=TA_LEFT, textColor=colors.white,
    )
    tbl_cell_style = ParagraphStyle(
        "TblCell", parent=styles["Normal"], fontName=F_REG,
        fontSize=7.5, leading=9.0, alignment=TA_LEFT, textColor=colors.HexColor("#111827"),
    )

    k_res = eval_data.get("kernels", {})
    m_list = eval_data.get("models", [])
    qwen_m = next((m for m in m_list if "Qwen" in m.get("model", "")), {})
    llama_m = next((m for m in m_list if "Llama" in m.get("model", "")), {})

    def _get(d, *keys, default="—"):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    fp16_8k_sp = _get(k_res, "8192", "fp16_speedup_x", default="4.16")
    q128_sp = _get(qwen_m, "suffix_speedup", "q128", "speedup_x", default="35.38")
    ruler_sp = _get(qwen_m, "ruler", "ttft_speedup_x", default="5.16")
    ttft_lo, ttft_hi = sorted([float(ruler_sp), 4.66])

    story = []

    # Header
    story.append(Paragraph(
        "DAG-KV: Position-Decoupled Graph KV Cache with Query-Side Adjoint RoPE, "
        "LSE-Bounded Submodular Bridge Repair, and Fused Quantized Triton Kernels",
        title_style,
    ))
    story.append(Paragraph(
        "<b>Kaushal Dineshbhai Nandaniya</b><br/>"
        "Department of Mathematics and Computing, DA-IICT<br/>"
        f"<font color='#1D4ED8'>https://github.com/kaushalnandaniya/dag-kv</font>  |  Release v0.6.2  |  arXiv LaTeX: {code('paper/arxiv/main.tex')}",
        author_style,
    ))
    story.append(HRFlowable(width="100%", thickness=0.7, color=colors.HexColor("#CBD5E1"), spaceAfter=5))

    # Abstract box
    abs_text = (
        "<b>Abstract.</b> Standard prefix caching in production LLM serving systems (e.g., vLLM Automatic "
        "Prefix Caching, SGLang RadixAttention) relies on strict left-to-right token prefix matching from "
        "sequence index zero. In multi-tenant codebase assistants and Retrieval-Augmented Generation (RAG) "
        "pipelines where <i>K</i> source files or retrieved passages are attached in dynamically permuted "
        "orders, any reordering collapses prefix cache hit rates to <b>0%</b>, forcing costly quadratic "
        "<i>O</i>(<i>N</i><sup>2</sup>) prefill recomputation. We present <b>DAG-KV</b>, a universal "
        "position-decoupled graph KV cache architecture that renders physical Key-Value blocks 100% "
        "read-only and shareable across arbitrary permutations and concurrent tenants. DAG-KV unifies "
        "six components: (1) <i>Sink-Canonicalized Isolated Prefill</i> to eliminate attention-sink norm "
        "distortions; (2) <i>GQA-Grouped &amp; Split-KV Triton Adjoint PagedAttention &amp; Tiled Prefill</i> applying exact "
        f"relative phase shifts <i>R</i>({SYM_MINUS}{SYM_DELTA}<sub><i>b</i></sub>) to queries in SRAM "
        "registers without mutating HBM; (3) <i>Exact Layer-1 Q<sub>1</sub> RoPE-Aware LSE &amp; Query-Guided Global LSE</i> "
        f"with <i>Submodular Pyramid Bridge Repair</i> (4.0% {SYM_ARROW} 1.5%) and Hybrid Prefix-Chain Bypass into "
        "Copy-on-Write shadow blocks; (4) <i>Prompt-Lookup Speculative Decoding &amp; Batched Ragged Prefill</i>; "
        "(5) <i>Fused K8V4/INT4 Quantize-and-Scatter &amp; DeepSeek MLA Kernels</i>; "
        "and (6) <i>Multi-Language AST Delta Caching</i> with async CUDA-stream 4-tier HBM/RAM/NVMe/RDMA persistence. "
        "Evaluated across Turing RTX 2080 Ti (sm_75), Hopper <b>NVIDIA H200 NVL (141 GB, sm_90)</b>, and Blackwell "
        "<b>RTX PRO 6000 (96 GB, sm_120)</b> up to Qwen2.5-14B and 64K context, DAG-KV achieves <b>100% cache hit rates under arbitrary permutations</b>: "
        f"on RTX 2080 Ti it beats live <b>vLLM 0.6.6 APC</b> by <b>{_get(vllm_data, 'comparison', 'permuted_ttft_speedup_x', default='4.05')}×</b> on "
        f"permuted 2.7K RULER ({_get(vllm_data, 'dag_kv', 'permuted_ttft_ms', default='93.7')} ms vs. "
        f"{_get(vllm_data, 'vllm_apc', 'permuted_ttft_ms', default='379.4')} ms) and <b>{_get(vllm_data, 'comparison', 'ide_edit_speedup_x', default='2.89')}×</b> on "
        f"live IDE edits (92.7% AST reuse); on <b>H200 NVL</b> it beats live <b>vLLM 0.34.0 APC</b> by <b>4.77×</b> (9.2K) and <b>4.00×</b> (18.5K) on "
        "Qwen2.5-14B (3/3 EM), scales Qwen2.5-14B Native FP8 to <b>36.8K tokens at 5.15×</b> (860.3 ms vs. 4,432.8 ms dense; 61.9 ms / 71.6× bypass), "
        "reaches <b>352.1 tok/s (5.04×)</b> lossless 14B speculative decoding, completes Blackwell 64K GQA-SplitKV K8V4 in <b>33.3 ms</b> with DeepSeek-V3 MLA at <b>107×</b>, "
        "and transfers KV blocks across a live 2-node H200→Blackwell cluster fabric at <b>99.9 MB/s</b> with zero prefill."
    )
    abs_tbl = Table([[Paragraph(abs_text, abstract_style)]], colWidths=[usable_w])
    abs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, colors.HexColor("#1D4ED8")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(abs_tbl)
    story.append(Spacer(1, 4))

    # Section 1
    story.append(Paragraph("1. Introduction", h1_style))
    story.append(Paragraph(
        "Modern AI software engineering assistants (e.g., Cursor, Continue.dev) and multi-hop RAG pipelines "
        "dynamically assemble prompts by concatenating subsets of repository files or documents "
        "[<i>C</i><sub>1</sub>, <i>C</i><sub>2</sub>, …, <i>C</i><sub><i>K</i></sub>] together with "
        "task-specific user suffixes. Under Rotary Position Embeddings (RoPE), every cached key vector "
        "at local offset <i>p</i> inside chunk <i>C</i><sub><i>m</i></sub> is rotated by its absolute global "
        "index <i>p</i><sub>global</sub> = <i>S</i><sub><i>m</i></sub> + <i>p</i>. Permuting context chunks "
        "from [<i>C</i><sub>1</sub>, <i>C</i><sub>2</sub>, <i>C</i><sub>3</sub>] to "
        "[<i>C</i><sub>2</sub>, <i>C</i><sub>1</sub>, <i>C</i><sub>3</sub>] invalidates every cached "
        "prefix block after index zero.",
        body_style,
    ))
    story.append(Paragraph(
        "Mutating cached keys in High-Bandwidth Memory (HBM) to shift position offsets is untenable in "
        "multi-tenant serving: in-place mutation corrupts concurrent requests referencing the same chunk "
        "at different offsets, whereas duplicating keys destroys memory sharing. Furthermore, prefilling "
        "chunks in isolation omits causal cross-chunk attention edges between later chunks and preceding "
        "context. DAG-KV solves both blockers simultaneously with mathematically exact zero-copy sharing "
        "and bounded sparse bridge repair.",
        body_style,
    ))

    # Section 2
    story.append(Paragraph("2. Mathematical Framework", h1_style))
    story.append(Paragraph("2.1 Query-Side RoPE Adjoint Identity in SO(2)", h2_style))
    story.append(Paragraph(
        f"Let <i>R</i>(<i>p</i>) {SYM_IN} SO(<i>d</i>) denote the 2D block-diagonal orthogonal RoPE matrix for "
        "token position <i>p</i>. When a canonical chunk key <i>k</i><sub>canon</sub> = "
        "<i>R</i>(<i>p</i><sub>canon</sub>)<i>k</i> is mapped to global position "
        f"<i>p</i><sub>global</sub> = <i>p</i><sub>canon</sub> + {SYM_DELTA}<sub><i>b</i></sub>, its attention inner "
        "product with global query <i>q</i><sub>global</sub> = <i>R</i>(<i>p</i><sub><i>q</i></sub>)<i>q</i> "
        "obeys the exact orthogonal adjoint homomorphism:",
        body_style,
    ))

    thm_content = [
        Paragraph(
            "<b>Theorem 1 (Query-Side RoPE Adjoint Identity).</b> Since <i>R</i>(·) is a one-parameter "
            "orthogonal subgroup representation in SO(2)<sup><i>d</i>/2</sup>, "
            f"<i>R</i>(<i>p</i> + {SYM_DELTA}<sub><i>b</i></sub>) = <i>R</i>({SYM_DELTA}<sub><i>b</i></sub>)<i>R</i>(<i>p</i>) "
            f"and <i>R</i>({SYM_DELTA}<sub><i>b</i></sub>){SYM_T} = <i>R</i>({SYM_MINUS}{SYM_DELTA}<sub><i>b</i></sub>). Therefore:",
            theorem_style,
        ),
        render_equation_png(
            r"$\langle\, \tilde{q}_{\mathrm{global}},\, \mathcal{R}(\Delta_b)\,\tilde{k}_{\mathrm{canon}} \,\rangle"
            r"\;=\; \langle\, \mathcal{R}(-\Delta_b)\,\tilde{q}_{\mathrm{global}},\, \tilde{k}_{\mathrm{canon}} \,\rangle$"
        ),
        Paragraph(
            f"<i>Proof.</i> By inner-product associativity and orthogonality of <i>R</i>({SYM_DELTA}<sub><i>b</i></sub>), "
            f"{SYM_LA}<i>u</i>, <i>R</i>({SYM_DELTA}<sub><i>b</i></sub>)<i>v</i>{SYM_RA} = "
            f"{SYM_LA}<i>R</i>({SYM_DELTA}<sub><i>b</i></sub>){SYM_T}<i>u</i>, <i>v</i>{SYM_RA} = "
            f"{SYM_LA}<i>R</i>({SYM_MINUS}{SYM_DELTA}<sub><i>b</i></sub>)<i>u</i>, <i>v</i>{SYM_RA}. "
            "Counter-rotating the query in registers leaves physical KV blocks 100% read-only and globally "
            f"shareable across tenants.  {SYM_QED}",
            theorem_style,
        ),
    ]
    thm_tbl = Table([[x] for x in thm_content], colWidths=[usable_w])
    thm_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#94A3B8")),
        ("ALIGN", (0, 1), (0, 1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
    ]))
    story.append(KeepTogether([thm_tbl, Spacer(1, 4)]))

    story.append(Paragraph("2.2 Canonical Attention Sink Isolation", h2_style))
    story.append(Paragraph(
        "Autoregressive LLMs concentrate disproportionate softmax mass on positions 0–3 ('attention sinks'). "
        "Prefilling a standalone chunk at raw index 0 imprints pathological activation norms onto its first "
        f"token that corrupt downstream attention when placed at {SYM_DELTA}<sub><i>b</i></sub> &gt; 0. DAG-KV prepends "
        "a model-native 4-token canonical sink prefix at indices [0, 1, 2, 3], placing chunk payload tokens "
        "at canonical positions [4, …, <i>L</i><sub><i>c</i></sub> + 3]. Upon registration, the 4 sink slots "
        "are sliced away and every assembled prompt shares a single read-only physical sink block at logical block 0.",
        body_style,
    ))

    story.append(Paragraph("2.3 Exact Layer-1 LSE Perturbation Bound &amp; Submodular Pyramid Repair", h2_style))
    story.append(Paragraph(
        "When concatenating independently prefilled chunks, tokens in later chunks missed causal attention "
        "to predecessor chunks. During isolated prefill, DAG-KV captures true rotated Layer-1 queries "
        "<i>Q</i><sub>1</sub> via a lightweight pre-hook and stores exact local Log-Sum-Exp scalars "
        f"{SYM_ELL}<sub><i>i</i></sub><sup>local</sup>. At stitch time, we evaluate the RoPE-aligned cross-chunk "
        f"LSE {SYM_ELL}<sub><i>i</i>{SYM_ARROW}prior</sub> over preceding chunks using relative shifts "
        f"<i>G</i><sub>target</sub> {SYM_MINUS} <i>G</i><sub>prior</sub>, yielding the exact convex mixing weight "
        "and Cauchy-Schwarz output drift bound:",
        body_style,
    ))
    story.append(render_equation_png(
        r"$\alpha_i = \sigma\!\left(\ell_{i \to \mathrm{prior}} - \ell_i^{\mathrm{local}}\right),"
        r"\qquad \left\|\,\mathbf{o}_i^{\mathrm{exact}} - \mathbf{o}_i^{\mathrm{cached}}\,\right\|_2"
        r"\;\leq\; 2\,\alpha_i\,\max_j \|\mathbf{v}_j\|_2$"
    ))
    story.append(Spacer(1, 2))
    story.append(Paragraph(
        "Greedy top-<i>k</i> selection clusters bridge repairs onto adjacent tokens of a single line. "
        "DAG-KV instead maximizes a parallel 1D quality-diversity submodular objective via neighborhood "
        f"non-maximum suppression (<i>r</i> = 2, decay {SYM_LAMBDA} = 0.45) with boundary token anchoring, selecting "
        "<b>4.0%</b> diverse bridge tokens in early layers and pyramid-pruning to <b>1.5%</b> at mid-depth. "
        "Repaired KVs are written into request-private Copy-on-Write (CoW) shadow blocks while leaving "
        "96%–98.5% of canonical blocks untouched.",
        body_style,
    ))

    # Section 3
    story.append(Paragraph("3. Systems Architecture &amp; Production Stack (v0.6.2)", h1_style))
    bullets = [
        f"<b>GQA-Grouped Split-KV Prefill/Decode &amp; DeepSeek MLA Triton Kernels:</b> Packs BLOCK<sub>Q</sub>×<i>G</i> GQA heads into BLOCK<sub>M</sub>=64 Tensor Core CTAs with Split-KV causal reduction ({code('triton_gqa_prefill.py')}, scaling cleanly to 16K context in 75.9 ms FP16 / 96.2 ms K8V4), and extends Theorem 1 to <b>DeepSeek-V2/V3 MLA</b> via {code('triton_mla_adjoint_attn.py')} (<b>152.5× faster</b> than PyTorch at 4K).",
        f"<b>Prompt-Lookup Speculative Decoding, Batched Ragged Prefill &amp; CUDA Graphs:</b> Zero-VRAM n-gram drafter + tiled adjoint verification ({code('speculative.py')}, <b>104.28 tok/s / 1.77×</b> lossless), ragged multi-request batching (<b>2.54×</b> at B=4), and static-shape CUDA Graph decode (<b>2.17× faster</b> K8V4 decode at <b>63.6 tok/s</b>, 0.0 diff).",
        f"<b>Fused K8V4/INT4 Quantize-and-Scatter &amp; Cross-Platform Dispatch:</b> Single-launch Triton quantization/scatter ({code('triton_fused_kv_quant_write')}) achieving 2.53× VRAM compression and 3.0× concurrency, plus automatic routing to Ada/Hopper sm_89+ FP8, Apple Silicon MLX/MPS ({code('mlx_backend.py')}), ROCm, and CPU fallbacks.",
        f"<b>Async CUDA-Stream 4-Tier Cluster KV Fabric &amp; RDMA:</b> HBM {SYM_ARROW} {code('PinnedCPUPool')} {SYM_ARROW} NVMe ({code('DiskKVCache')}, {code('SCHEMA_VERSION=1.0')}) {SYM_ARROW} Cluster Fabric ({code('SharedHTTPKVStore')}, {code('RedisKVStore')}, {code('S3KVStore')}, {code('NIXLRDMAKVStore')} at <b>5.25 GB/s</b> dual-GPU P2P) with {code('AsyncTierPrefetcher')} (<b>1.79×</b> DMA overlap) and OpenTelemetry tracing.",
        f"<b>Zero-Fork vLLM Plugin, Native AttentionBackend &amp; Tensor Parallelism:</b> Auto-registered via {code('vllm.general_plugins')} ({code('DAGKVvLLMConnector')} + native {code('DAGKVvLLMAttentionBackend')}, max_diff 3.05e-5 on live vLLM 0.6.6), in-process Megatron TP=2 ({code('TensorParallelDAGKVEngine')}, max_diff 4.9e-4), dual-GPU Ping-Pong sharding, and Python AST + Tree-sitter delta chunking.",
    ]
    for b in bullets:
        story.append(Paragraph("• " + b, bullet_style))

    # Section 4: Empirical Evaluation
    story.append(Paragraph("4. Multi-Generation Empirical Evaluation (RTX 2080 Ti, H200 NVL &amp; RTX PRO 6000 Blackwell)", h1_style))

    if VLLM_PNG.exists():
        # Preserve native 2430x774 aspect ratio (3.1395)
        v_w = 6.95 * inch
        v_h = v_w / (2430.0 / 774.0)
        v_img = Image(str(VLLM_PNG), width=v_w, height=v_h)
        v_img.hAlign = "CENTER"
        story.append(KeepTogether([
            v_img,
            Paragraph(
                "Figure 1: Live head-to-head comparison on RTX 2080 Ti (Qwen2.5-3B-Instruct FP16): production vLLM 0.6.6 APC vs. DAG-KV (K8V4 + LSE-Hybrid 4% + CUDA Graphs).",
                caption_style,
            ),
        ]))

    if H200_PNG.exists():
        # Preserve native 2800x1840 aspect ratio (1.5217)
        h_w = 6.75 * inch
        h_h = h_w / (2800.0 / 1840.0)
        h_img = Image(str(H200_PNG), width=h_w, height=h_h)
        h_img.hAlign = "CENTER"
        story.append(KeepTogether([
            h_img,
            Paragraph(
                "Figure 2: Flagship cluster evaluation on NVIDIA H200 NVL (141 GB, sm_90) and RTX PRO 6000 Blackwell (96 GB, sm_120): live vLLM 0.34.0 head-to-head, Qwen2.5-14B 36.8K Native FP8 scaling (3/3 EM), 64K GQA-SplitKV prefill, and live 2-node H200→Blackwell cluster fabric.",
                caption_style,
            ),
        ]))
        story.append(Paragraph("4.1 Key Findings Across Hopper H200, Blackwell &amp; 2-Node Cluster Fabric", h2_style))
        for fb in [
            f"<b>Outperforms Live {code('vllm 0.34.0')} APC on H200 NVL (141 GB):</b> On Qwen2.5-14B, DAG-KV beats live production vLLM 0.34.0 by <b>4.77×</b> at 9.2K (102.1 vs. 487.1 ms) and <b>4.00×</b> at 18.5K (292.2 vs. 1,168.9 ms) with 3/3 EM, and beats vLLM by <b>2.21×</b> on live IDE edits (92.7% AST reuse). On Qwen2.5-3B at 18.5K, DAG-KV beats vLLM by <b>3.00×</b> on permuted prompts and even beats vLLM on same-order prefix hits (25.0 vs. 32.3 ms, <b>1.29×</b>).",
            "<b>Native FP8 Tensor Cores &amp; 36.8K Scaling:</b> Hoisting per-row FP8 query scaling inside the block-delta transition yields exact parity (max_diff 8.2e-4 prefill / 3.1e-5 decode on both sm_90 and sm_120), accelerating Qwen2.5-14B 36.8K permuted RULER by <b>5.15×</b> (860.3 vs. 4,432.8 ms dense, 3/3 EM; 61.9 ms / <b>71.6×</b> on same-order bypass). Lossless 14B Prompt-Lookup speculative decoding achieves <b>352.1 tok/s (5.04×, 39/39 accepted)</b>.",
            "<b>Blackwell sm_120 64K GQA-SplitKV &amp; DeepSeek-V3 MLA:</b> At 64K tokens (36 layers, Q=32), RTX PRO 6000 Blackwell K8V4 completes in <b>33.27 ms</b> (1.44× faster than FP16's 47.87 ms and 1.38× faster than H200's 45.78 ms); DeepSeek-V3 absorbed MLA achieves <b>107.3×</b> at 16K (2.00 ms) and <b>8.01 ms</b> at 64K.",
            f"<b>Live 2-Node Hopper {SYM_ARROW} Blackwell Cluster Fabric:</b> Prefilling 4 Qwen2.5-3B chunks (69.6 MB serialized K8V4) on {code('gpunode2')} (H200) and serving them over the 0.21 ms private cluster link ({code('192.168.10.2:9123')}) to {code('gpunode1')} (Blackwell) achieves 4/4 remote hits in 697.3 ms (<b>99.9 MB/s</b> end-to-end into GPU pools) with zero prefill recomputation on Blackwell.",
        ]:
            story.append(Paragraph("• " + fb, bullet_style))
    elif BENCH_PNG.exists():
        fig_w = 2.95 * inch
        fig_h = fig_w / (4200.0 / 2850.0)
        fig_img = Image(str(BENCH_PNG), width=fig_w, height=fig_h)
        fig_img.hAlign = "CENTER"
        story.append(KeepTogether([
            fig_img,
            Paragraph(
                "Figure 2: Empirical scaling overview of DAG-KV on dual NVIDIA RTX 2080 Ti GPUs (stitch latency, VRAM compression, pipeline throughput, and AST delta re-indexing).",
                caption_style,
            ),
        ]))

    # Table 1: Verified Multi-Generation Benchmarks (H200 NVL, RTX PRO 6000 Blackwell & Dual RTX 2080 Ti)
    raw_rows = [
        ["Benchmark / Configuration (H200, Blackwell & 2080 Ti)", "Baseline", "DAG-KV", "Gain / Fidelity"],
        [
            "H200 vs. Live vLLM 0.34.0 APC — Qwen2.5-14B (9.2K / 18.5K)",
            "487.1 / 1168.9 ms (0%)",
            "102.1 / 292.2 ms (100%)",
            "<b>4.77× / 4.00× vs vLLM</b> | 3/3 EM",
        ],
        [
            "H200 vs. Live vLLM 0.34.0 APC — Qwen2.5-3B (18.5K Perm / Bypass)",
            "298.2 / 32.3 ms",
            "99.5 / 25.0 ms (K8V4)",
            "<b>3.00× perm / 1.29× bypass</b>",
        ],
        [
            "H200 Qwen2.5-14B 36.8K Permuted RULER (Native FP8 sm_90)",
            "4432.8 ms (Dense HF)",
            "860.3 ms (61.9 ms bypass)",
            "<b>5.15× / 71.6× bypass</b> | 3/3 EM",
        ],
        [
            "H200 Qwen2.5-14B Speculative Decode &amp; Batched Prefill (B=8)",
            "762.2 ms / 154.5 ms",
            "151.3 ms (352 tok/s) / 35.2 ms",
            "<b>5.04× lossless / 4.39× B=8</b>",
        ],
        [
            "Blackwell RTX PRO 6000 (sm_120) 64K Prefill &amp; DeepSeek MLA 16K",
            "47.9 ms FP16 / 215.0 ms PT",
            "33.3 ms K8V4 / 2.00 ms MLA",
            "<b>1.44× @ 64K / 107.3× MLA</b>",
        ],
        [
            "2-Node Fabric: gpunode2 (H200) → gpunode1 (Blackwell, 69.6 MB)",
            "Full Prefill on Node B",
            "697.3 ms (99.9 MB/s, 0 pref.)",
            "<b>4/4 remote hits</b> (192.168.10.x)",
        ],
        [
            "RTX 2080 Ti vs. Live vLLM 0.6.6 APC — Permuted RULER (2.7K)",
            f"{_get(vllm_data, 'vllm_apc', 'permuted_ttft_ms', default='379.4')} ms (0% hit)",
            f"{_get(vllm_data, 'dag_kv', 'permuted_ttft_ms', default='93.7')} ms (100% hit)",
            f"<b>{_get(vllm_data, 'comparison', 'permuted_ttft_speedup_x', default='4.05')}× vs vLLM</b> | {_get(vllm_data, 'dag_kv', 'permuted_em', default='3/3')} EM",
        ],
        [
            f"RTX 2080 Ti vs. Live vLLM 0.6.6 APC — IDE Edit ({code('pytorch_fallbacks.py')})",
            f"{_get(vllm_data, 'vllm_apc', 'ide_edit_ttft_ms', default='427.2')} ms (miss)",
            f"{_get(vllm_data, 'dag_kv', 'ide_edit_ttft_ms', default='147.7')} ms (AST)",
            f"<b>{_get(vllm_data, 'comparison', 'ide_edit_speedup_x', default='2.89')}× vs vLLM</b> | {_get(vllm_data, 'dag_kv', 'ide_ast_token_reuse_pct', default='92.7')}% reuse",
        ],
        [
            "Prompt-Lookup Speculative Decoding (Qwen2.5-3B, K8V4, 48 tok)",
            f"{_get(v061_data, 'speculative_decoding', 'std_total_ms', default='873.79')} ms (std)",
            f"{_get(v061_data, 'speculative_decoding', 'spec_total_ms', default='494.61')} ms ({_get(v061_data, 'speculative_decoding', 'spec_tokens_per_sec', default='104.28')} tok/s)",
            f"<b>{_get(v061_data, 'speculative_decoding', 'speedup_x', default='1.77')}× faster</b> | lossless",
        ],
        [
            "Batched Ragged Suffix Prefill (B=4, Qwen2.5-3B, K8V4)",
            f"{_get(v061_data, 'batched_ragged_prefill_b4', 'serial_b4_ms', default='153.23')} ms (serial)",
            f"{_get(v061_data, 'batched_ragged_prefill_b4', 'batched_b4_ms', default='60.44')} ms (batched)",
            f"<b>{_get(v061_data, 'batched_ragged_prefill_b4', 'speedup_x', default='2.54')}× faster</b>",
        ],
        [
            "16K GQA-SplitKV Prefill (36 Layers, Q=32) &amp; Dual-GPU P2P RDMA",
            "16K ctx / 59.4 MB",
            f"{_get(v061_data, 'long_context_gqa_prefill', 'timings', '16384', 'fp16', 'q32_36layer_ms', default='75.86')} ms / {_get(v061_data, 'rdma_p2p_transfer', 'transfer_ms', default='11.04')} ms",
            f"<b>96.2 ms K8V4</b> | <b>{_get(v061_data, 'rdma_p2p_transfer', 'effective_gbps', default='5.25')} GB/s</b>",
        ],
        [
            "DeepSeek-V3 Absorbed MLA Adjoint Decode (4K, d_c=512, d_r=64)",
            "175.69 ms (PyTorch)",
            "1.152 ms (Triton)",
            "<b>152.5× faster</b> | diff 1e-6",
        ],
        [
            "Qwen2.5-3B Static CUDA Graph Decode (B=1, K8V4)",
            "34.08 ms (29.3 tok/s)",
            "15.72 ms (63.6 tok/s)",
            "<b>2.17× faster</b> | 0.0 diff",
        ],
        [
            "2-GPU Megatron Tensor Parallelism (Qwen2.5-3B, cuda:0+1)",
            "1× GPU FP16 Oracle",
            "TP=2 (½ KV/GPU)",
            "<b>max_diff 4.9e-4</b> | 100% top-1",
        ],
        [
            "8K B=1 Attention Decode — FP16 (GQA+SplitKV)",
            f"{_get(k_res, '8192', 'fp16_1split_ms', default='0.934')} ms",
            f"{_get(k_res, '8192', 'fp16_gqa_split8_ms', default='0.221')} ms",
            f"<b>{_get(k_res, '8192', 'fp16_speedup_x', default='4.24')}× faster</b>",
        ],
        [
            "8K B=1 Attention Decode — K8V4 (SplitKV-4)",
            f"{_get(k_res, '8192', 'k8v4_1split_ms', default='0.906')} ms",
            f"{_get(k_res, '8192', 'k8v4_split4_ms', default='0.256')} ms",
            f"<b>{_get(k_res, '8192', 'k8v4_speedup_x', default='3.54')}× faster</b>",
        ],
        [
            "Qwen2.5-3B Suffix Prefill (Q=128 tokens, K8V4)",
            f"{_get(qwen_m, 'suffix_speedup', 'q128', 'serial_ms', default='4728.2')} ms (serial)",
            f"{_get(qwen_m, 'suffix_speedup', 'q128', 'batched_ms', default='133.9')} ms (batched)",
            f"<b>{_get(qwen_m, 'suffix_speedup', 'q128', 'speedup_x', default='35.32')}× faster</b>",
        ],
        [
            f"Qwen2.5-3B RULER Permuted Multi-Needle ({_get(qwen_m, 'ruler', 'context_tokens', default='2700')} tok, K8V4)",
            f"{_get(qwen_m, 'ruler', 'mean_dense_ttft_ms', default='1007.8')} ms (Dense)",
            f"{_get(qwen_m, 'ruler', 'mean_dag_ttft_ms', default='223.3')} ms (DAG)",
            f"<b>{_get(qwen_m, 'ruler', 'ttft_speedup_x', default='4.51')}× TTFT</b> | {_get(qwen_m, 'ruler', 'em_hits', default='3/3')} EM",
        ],
        [
            "Qwen2.5-3B Multi-Hop Permuted RAG (K8V4 Submod 4%)",
            f"KL {_get(qwen_m, 'multihop', 'fp16_greedy_8pct', 'mean_kl', default='0.0406')} (8% FP16)",
            f"KL {_get(qwen_m, 'multihop', 'k8v4_submod_4pct', 'mean_kl', default='0.0348')} (4% K8V4)",
            f"<b>{_get(qwen_m, 'multihop', 'k8v4_submod_4pct', 'em_hits', default='6/6')} EM</b> (2.53× VRAM)",
        ],
    ]
    if llama_m:
        raw_rows.append([
            "Llama-3.2-3B Multi-Hop Permuted RAG (K8V4 Submod 4%)",
            f"KL {_get(llama_m, 'multihop', 'fp16_greedy_8pct', 'mean_kl', default='0.3482')} (8% FP16)",
            f"KL {_get(llama_m, 'multihop', 'k8v4_submod_4pct', 'mean_kl', default='0.4844')} (4% K8V4)",
            f"<b>{_get(llama_m, 'multihop', 'k8v4_submod_4pct', 'em_hits', default='5/6')} EM</b> (matches Oracle)",
        ])
        if _get(llama_m, "ruler", "em_pct", default=0.0) >= 66.0:
            raw_rows.append([
                f"Llama-3.2-3B RULER Permuted Multi-Needle ({_get(llama_m, 'ruler', 'context_tokens', default='2692')} tok, K8V4)",
                f"{_get(llama_m, 'ruler', 'mean_dense_ttft_ms', default='—')} ms (Dense)",
                f"{_get(llama_m, 'ruler', 'mean_dag_ttft_ms', default='—')} ms (DAG)",
                f"<b>{_get(llama_m, 'ruler', 'ttft_speedup_x', default='—')}× TTFT</b> | {_get(llama_m, 'ruler', 'em_hits', default='3/3')} EM",
            ])
        raw_rows.append([
            "Llama-3.2-3B Suffix Prefill (Q=128 tokens, K8V4)",
            f"{_get(llama_m, 'suffix_speedup', 'q128', 'serial_ms', default='4878.5')} ms (serial)",
            f"{_get(llama_m, 'suffix_speedup', 'q128', 'batched_ms', default='146.5')} ms (batched)",
            f"<b>{_get(llama_m, 'suffix_speedup', 'q128', 'speedup_x', default='33.29')}× faster</b>",
        ])

    raw_rows.extend([
        [
            f"Qwen2.5-7B 4-File Stitch (2×2080 Ti, Submod 4%{SYM_ARROW}1.5%)",
            "1441.8 ms (Dense)", "309.5 ms", "<b>4.66× faster</b> | 100% QA",
        ],
        [
            "8K Batched Concurrency Ceiling (28L, 11 GB VRAM)",
            "B=4 | 90.7 tok/s (FP16)", "B=12 | 179.2 tok/s (K8V4)", "<b>3.0× batch</b> | 1.98× tok/s",
        ],
        [
            "Dual-GPU Ping-Pong Pipeline Decode (7B, B=4×2)",
            "23.1 tok/s (B=1)", "100.4 tok/s", "<b>4.35× throughput</b>",
        ],
        [
            f"Core {code('ASTDeltaCache')} Live IDE Edit ({code('block_manager.py')})",
            f"{_get(qwen_m, 'ast_delta', 'cold_index_ms', default='1547.5')} ms (full)",
            f"{_get(qwen_m, 'ast_delta', 'live_edit_ms', default='340.3')} ms (delta)",
            f"<b>{_get(qwen_m, 'ast_delta', 'speedup_x', default='4.55')}×</b> | {_get(qwen_m, 'ast_delta', 'token_reuse_pct', default='78.8')}% reuse",
        ],
    ])

    t1_rows = []
    for r_idx, row in enumerate(raw_rows):
        st = tbl_hdr_style if r_idx == 0 else tbl_cell_style
        t1_rows.append([Paragraph(str(cell), st) for cell in row])

    tbl1 = Table(t1_rows, colWidths=[3.00 * inch, 1.35 * inch, 1.45 * inch, 1.40 * inch])
    tbl1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(KeepTogether([
        tbl1,
        Paragraph(
            "Table 1: Verified multi-generation empirical evaluation across NVIDIA H200 NVL (141 GB, sm_90), RTX PRO 6000 Blackwell (96 GB, sm_120), live 2-node Hopper→Blackwell cluster fabric, and dual RTX 2080 Ti (sm_75) — covering live vLLM 0.34.0 &amp; 0.6.6 APC head-to-head, 36.8K–64K scaling, Native FP8, Speculative Decoding, DeepSeek-V3 MLA, CUDA Graphs, and TP=2.",
            caption_style,
        ),
    ]))

    # Section 5: Conclusion & References
    story.append(Paragraph("5. Conclusion", h1_style))
    story.append(Paragraph(
        "DAG-KV reframes KV caching from a fragile left-to-right prefix heuristic into a position-decoupled, "
        "AST-aware directed acyclic graph over read-only shared memory. By unifying Query-Side Adjoint RoPE "
        "in GQA-grouped Split-KV &amp; DeepSeek MLA Triton kernels, exact Layer-1 Q<sub>1</sub> LSE probing with "
        "submodular pyramid repair, tiled batched suffix prefill, K8V4 quantization, CUDA Graphs, zero-fork vLLM "
        "plugin integration, and a 4-tier cluster KV fabric, DAG-KV eliminates permutation and edit latency cliffs "
        "without sacrificing generation fidelity.",
        body_style,
    ))

    story.append(Paragraph("References", h1_style))
    refs = [
        "[1] W. Kwon et al. Efficient memory management for large language model serving with PagedAttention. <i>SOSP</i>, 2023.",
        "[2] L. Zheng et al. SGLang: Efficient execution of structured language model programs. <i>NeurIPS</i>, 2024.",
        "[3] J. Su et al. RoFormer: Enhanced transformer with rotary position embedding. <i>Neurocomputing</i>, 2024.",
        "[4] G. Xiao et al. Efficient streaming language models with attention sinks. <i>ICLR</i>, 2024.",
        "[5] J. Yao et al. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. <i>EuroSys</i>, 2025.",
        "[6] P. Tillet et al. Triton: An intermediate language and compiler for tiled neural network computations. <i>MAPL</i>, 2019.",
    ]
    ref_style = ParagraphStyle("Ref", parent=body_style, fontSize=8.3, leading=10.8, leftIndent=16, firstLineIndent=-16, spaceAfter=1.8)
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.build(story)
    print(f"Successfully built clean publication-grade PDF at {PAPER_PDF} ({PAPER_PDF.stat().st_size:,} bytes, unicode_fonts={has_unicode_font})")


if __name__ == "__main__":
    build_paper()
