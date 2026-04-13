#!/usr/bin/env python3
"""
PRESNER API - FastAPI wrapper for the PRESNER NER pipeline.
Provides endpoints to extract drug entities from pharmaceutical text.
"""

import os
import sys
import tempfile

# Set TensorFlow logging before any TF imports
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Add PRESNER_dir to path so its internal imports work
PRESNER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PRESNER_dir")
sys.path.insert(0, PRESNER_DIR)

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import pandas as pd
import json

app = FastAPI(
    title="PRESNER API",
    description="Named Entity Recognition for pharmaceutical prescriptions",
    version="1.0.0",
)


def _create_temp_tsv(texts: List[str]) -> str:
    """Create a temporary TSV file in the format PRESNER expects."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, dir="/tmp"
    ) as f:
        f.write("drug_name\tquantity\n")
        for t in texts:
            # Escape any tabs in the text
            clean = t.replace("\t", " ")
            f.write(f"{clean}\t\n")
        return f.name


def _df_to_results(result_df: pd.DataFrame) -> List[dict]:
    """Convert a PRESNER result DataFrame to a list of dicts."""
    results = []
    for _, row in result_df.iterrows():
        results.append({
            "text": row.get("TEXT", ""),
            "drug": row["DRUG"] if isinstance(row["DRUG"], list) else [],
            "dosage": row["DOSAGE"] if isinstance(row["DOSAGE"], list) else [],
            "form": row["FORM"] if isinstance(row["FORM"], list) else [],
            "route": row["ROUTE"] if isinstance(row["ROUTE"], list) else [],
            "strength": row["STRENGTH"] if isinstance(row["STRENGTH"], list) else [],
            "original_drug_name": str(row.get("TEXT_drug_name", "")),
        })
    return results


def _run_prediction(texts: List[str], method: str = "cbb") -> List[dict]:
    """
    Run PRESNER prediction by routing through the original PRESNER.predict().
    This ensures inspect.stack() path resolution works correctly for model loading.
    """
    tmp_path = _create_temp_tsv(texts)
    try:
        # Import PRESNER.predict — the function uses globals() to find
        # cbb/chembl/med7 methods, all of which resolve model paths
        # relative to PRESNER.py's directory via inspect.stack().
        from PRESNER import predict as presner_predict

        method_flags = {
            "cbb":    dict(cbb=True,  med7_trf=False, med7_lg=False, chembl=False),
            "chembl": dict(cbb=False, med7_trf=False, med7_lg=False, chembl=True),
            "full":   dict(cbb=True,  med7_trf=False, med7_lg=False, chembl=True),
        }
        flags = method_flags.get(method, method_flags["cbb"])

        result_df, spans = presner_predict(
            data_path=tmp_path,
            get_atc_systemic=False,
            **flags,
        )
        return _df_to_results(result_df)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    text: str
    method: str = "cbb"  # "cbb", "chembl", or "full" (cbb+chembl)


class BatchPredictRequest(BaseModel):
    texts: List[str]
    method: str = "cbb"


class EntityResult(BaseModel):
    text: str
    drug: list
    dosage: list
    form: list
    route: list
    strength: list
    original_drug_name: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/")
def root():
    return {"service": "PRESNER API", "status": "running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=List[EntityResult])
def predict_single(req: PredictRequest):
    """Extract drug entities from a single text string."""
    return _run_prediction([req.text], method=req.method)


@app.post("/predict-batch", response_model=List[EntityResult])
def predict_batch(req: BatchPredictRequest):
    """Extract drug entities from a batch of text strings."""
    return _run_prediction(req.texts, method=req.method)


@app.post("/predict-excel")
async def predict_excel(
    file: UploadFile = File(...),
    column: str = "Libelle",
    method: str = "cbb",
):
    """
    Upload an Excel file, process a specified column through PRESNER,
    and return the results as JSON. Results are also saved to /app/data/output/.
    """
    with tempfile.NamedTemporaryFile(
        suffix=".xlsx", delete=False, dir="/tmp"
    ) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_xlsx = tmp.name

    try:
        df = pd.read_excel(tmp_xlsx)
        # Strip leading/trailing spaces from column names
        df.columns = df.columns.str.strip()

        if column not in df.columns:
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"Column '{column}' not found. Available: {df.columns.tolist()}"
                },
            )

        texts = df[column].dropna().astype(str).tolist()
        texts = [t for t in texts if t.strip() and t.lower() != "nan"]

        results = _run_prediction(texts, method=method)

        # Save results
        output_dir = os.environ.get("OUTPUT_DIR", "/app/data/output")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "excel_results.json")
        with open(output_path, "w", encoding="utf-8") as out:
            json.dump(results, out, ensure_ascii=False, indent=2)

        results_df = pd.DataFrame(results)
        csv_path = os.path.join(output_dir, "excel_results.csv")
        results_df.to_csv(csv_path, index=False, encoding="utf-8")

        return {
            "total_processed": len(results),
            "output_json": output_path,
            "output_csv": csv_path,
            "results": results,
        }
    finally:
        os.unlink(tmp_xlsx)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
