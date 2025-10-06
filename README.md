# G.R.C.A.A. — MLX Local UI

Local Streamlit UI for the fused MLX model **acroth/llama3-grc-mlx**.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download MLX weights from the Hugging Face Hub
export HF_MODEL_REPO="acroth/llama3-grc-mlx"
export MLX_MODEL_PATH="./models/llama3-grc-mlx"
python scripts/download_model.py

# Run the UI
streamlit run app.py
