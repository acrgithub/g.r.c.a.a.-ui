# Project: Local UI for fused MLX model (Streamlit)
# Path assumption: /Users/adamroth/MLX/fused_models/llama3-grc-mlx

# ──────────────────────────────────────────────────────────────────────────────
# File: app.py
# ──────────────────────────────────────────────────────────────────────────────
# Project: Local UI for fused MLX model (Streamlit)
# Model path: /Users/adamroth/MLX/fused_models/llama3-grc-mlx

# Project: Local UI for fused MLX model (Streamlit)
# Model path: /Users/adamroth/MLX/fused_models/llama3-grc-mlx

import io
import os
from typing import List

import streamlit as st
from mlx_lm import load, generate, stream_generate
from mlx_lm.sample_utils import make_sampler

# Optional parsers
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

try:
    import docx  # python-docx
except Exception:
    docx = None

MODEL_PATH = os.environ.get(
    "MLX_MODEL_PATH",
    "/Users/adamroth/MLX/fused_models/llama3-grc-mlx",
)

@st.cache_resource(show_spinner=True)
def get_model():
    model, tokenizer = load(MODEL_PATH)
    return model, tokenizer

def read_txt(file: io.BytesIO) -> str:
    try:
        return file.read().decode("utf-8", errors="ignore")
    except Exception:
        return file.read().decode(errors="ignore")

def read_pdf(file: io.BytesIO) -> str:
    if PdfReader is None:
        return "[PDF support not installed: pip install pypdf]"
    text = []
    try:
        pdf = PdfReader(file)
        for page in pdf.pages:
            text.append(page.extract_text() or "")
    except Exception as e:
        text.append(f"[Error reading PDF: {e}]")
    return "\n".join(text)

def read_docx(file: io.BytesIO) -> str:
    if docx is None:
        return "[DOCX support not installed: pip install python-docx]"
    try:
        d = docx.Document(file)
        return "\n".join(p.text for p in d.paragraphs)
    except Exception as e:
        return f"[Error reading DOCX: {e}]"

def extract_text_from_upload(filename: str, file_bytes: bytes) -> str:
    lower = filename.lower()
    bio = io.BytesIO(file_bytes)
    if lower.endswith(".txt"):
        return read_txt(bio)
    if lower.endswith(".pdf"):
        return read_pdf(bio)
    if lower.endswith(".docx"):
        return read_docx(bio)
    return read_txt(bio)

def chunk_text(s: str, max_chars: int = 1200) -> List[str]:
    s = s.strip()
    if not s:
        return []
    chunks = []
    start = 0
    while start < len(s):
        end = min(start + max_chars, len(s))
        cut = s.rfind("\n", start, end)
        if cut == -1:
            cut = s.rfind(". ", start, end)
        if cut == -1 or cut <= start + 200:
            cut = end
        chunks.append(s[start:cut].strip())
        start = cut
    return chunks

def build_context(uploaded_files, max_total_chars: int = 12000) -> str:
    collected = []
    total = 0
    for f in uploaded_files:
        bytes_data = f.getvalue()
        text = extract_text_from_upload(f.name, bytes_data)
        text = "\n".join(line.strip() for line in text.splitlines())
        for ch in chunk_text(text, max_chars=1200):
            if total + len(ch) > max_total_chars:
                collected.append("[Context truncated to fit prompt budget...]")
                return "\n\n".join(collected)
            collected.append(f"[File: {f.name}]\n{ch}")
            total += len(ch)
    return "\n\n".join(collected)

def build_prompt(user_prompt: str, context: str) -> str:
    system_preamble = (
        "You are a careful, citation-friendly Governance, Risk, and Compliance assistant for a US public university. "
        "When helpful, quote short passages from the provided documents. If something is unclear or missing, explain the limitation.\n\n"
    )
    prompt = (
         f"<SYSTEM>\n{system_preamble}</SYSTEM>\n\n"
         f"<CONTEXT>\n{context}\n</CONTEXT>\n\n"
         f"<USER>\n{user_prompt}\n</USER>\n\n"
         f"<ASSISTANT>"
    )
    return prompt

def truncate_on_stop(text: str, stops: List[str]) -> str:
    """Return text truncated at the earliest occurrence of any stop substring."""
    if not stops:
        return text
    cutpoints = [idx for s in stops if (idx := text.find(s)) != -1]
    return text[: min(cutpoints)] if cutpoints else text

st.set_page_config(page_title="MLX Local LLM UI", page_icon="🦙", layout="centered")
st.title("G.R.C.A.A. Governance, Risk, and Compliance AI Assistant")
# st.caption("Model: " + MODEL_PATH)

with st.sidebar:
    st.header("Generation settings")
    max_new_tokens = st.slider("Max new tokens", min_value=64, max_value=2048, value=512, step=64)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.2, step=0.05)
    top_p = st.slider("Top-p (nucleus)", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
    stop_seq = st.text_input("Stop sequences (comma-sep)", value="</ASSISTANT>")
    streaming = st.checkbox("Stream tokens", value=False)
    advanced = st.checkbox("Show advanced options", value=False)
    if advanced:
        st.markdown("Use environment variable **MLX_MODEL_PATH** to override model path.")

st.markdown(
    "The G.R.C.A.A. (Governance, Risk, and Compliance AI Assistant) is an intelligent, locally operated system designed to help universities and research institutions navigate the complex landscape of data security and regulatory compliance. Built on the principles of transparency and accountability, G.R.C.A.A. assists governance and compliance officers by analyzing policies, summarizing regulatory documents, identifying risk areas, and aligning institutional practices with frameworks such as NIST SP 800-171, HIPAA, FERPA, and CMMC. Rather than replacing human oversight, it acts as a digital co-pilot—transforming dense documentation into actionable insights, surfacing compliance gaps, and maintaining a traceable record of reasoning for audits. Its locally deployed architecture ensures that sensitive data remains under institutional control while providing the speed, adaptability, and analytical depth of a modern large language model fine-tuned for governance, risk, and compliance contexts."
)

uploaded_files = st.file_uploader(
    "Attach documents (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True
)
user_prompt = st.text_area("Prompt", placeholder="Ask a question or provide instructions…", height=160)

col1, col2 = st.columns([1, 1])
with col1:
    run = st.button("Run")
with col2:
    clear = st.button("Clear")

if clear:
    st.experimental_rerun()

if run and user_prompt.strip():
    with st.spinner("Loading model and generating…"):
        model, tokenizer = get_model()
        context = build_context(uploaded_files or [])
        prompt = build_prompt(user_prompt.strip(), context)

        # Prepare stop substrings for manual truncation
        stops = [s.strip() for s in stop_seq.split(",") if s.strip()]

        # Build a sampler for temperature/top-p (current MLX API)
        sampler = make_sampler(temp=temperature, top_p=top_p)

        if streaming:
            # Stream incremental tokens and stop when any substring appears
            placeholder = st.empty()
            collected = ""
            for chunk in stream_generate(
                model, tokenizer, prompt,
                max_tokens=max_new_tokens,
                sampler=sampler,
            ):
                collected += chunk.text
                # live stop check
                truncated = truncate_on_stop(collected, stops)
                placeholder.write(truncated)
                if truncated != collected:
                    collected = truncated
                    break
            output = collected
        else:
            # Non-streaming
            output = generate(
                model,
                tokenizer,
                prompt,
                max_tokens=max_new_tokens,
                sampler=sampler,
            )
            output = truncate_on_stop(output, stops)

    st.subheader("Response")
    st.write(output)

    st.download_button(
        label="Download response (.txt)",
        data=output,
        file_name="mlx_response.txt",
        mime="text/plain",
    )
