import json
import time
import pandas as pd
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from vllm import LLM, SamplingParams
import glob
import re
import os
from vllm.sampling_params import StructuredOutputsParams
 
# BioMistral/BioMistral-7B
# khazarai/Bio-8B-it
# Qwen/Qwen3-8B
# google/medgemma-4b-it
# mlx-community/Bio-Medical-Llama-3-2-1B-CoT-012025
 
print("🚀 Loading vLLM Engine...")
llm = LLM(model="Qwen/Qwen3-8B",
          trust_remote_code=True,
          max_model_len=4096,
          gpu_memory_utilization=0.9,
          enforce_eager=True)
 
with open('data_formatted.jsonl', 'r') as file:
    data = [json.loads(line) for line in file]
 
 
# 1. DEFINE THE OUTPUT SCHEMA
# Even though we don't use Pydantic for parsing, we use it to tell vLLM what we want.
class QAPair(BaseModel):
    question: str
    answer: str
    reasoning: str = Field(description="Short explanation of why this is the answer")
 
# Get the JSON schema to pass to vLLM
json_schema = QAPair.model_json_schema()
 
# ==========================================
# PART A: BATCH GENERATION (The Candidate Producer)
# ==========================================
 
def generate_candidates(data: List[str], num_candidates=10) -> List[Dict]:
    prompts = []
    metadata = []
 
    # We added strict JSON instructions directly to the prompt instead of using vLLM's enforcer
    prompt_template = ""
Output your response STRICTLY as a valid JSON object with exactly these three keys:
{"question": "...", "answer": "...", "reasoning": "..."}
 
Context (Entities):
"""
    data = data[:num_candidates]
    
    # 1. Prepare Batch
    for i, sample in enumerate(data):
        prompts.append(prompt_template + ' '.join(sample['graphlet_text']))
        metadata.append({"graphlet_id": i, "context": sample['graphlet_text']})
 
    print(f"--- Generating {len(prompts)} candidates ---")
 
    # 2. Define Sampling Params (REMOVED STRUCTURED OUTPUTS)
    # By removing the structured_outputs parameter, vLLM will NOT try to compile any C code!
    sampling_params = SamplingParams(
        temperature=0.3, # Lowered temperature slightly to help the model output valid JSON naturally
        max_tokens=1024
    )
 
    # 3. Run Inference (Fast Batch)
    outputs = llm.generate(prompts, sampling_params)
 
    # 4. Process Results
    results = []
    for meta, output in zip(metadata, outputs):
        generated_text = output.outputs[0].text.strip()
        
        # Strip out any markdown code blocks the model might add (e.g., ```json ... ```)
        if generated_text.startswith("```json"):
            generated_text = generated_text[7:]
        if generated_text.endswith("```"):
            generated_text = generated_text[:-3]
            
        try:
            # Try to parse the model's text as JSON manually
            qa_json = json.loads(generated_text)
            
            results.append({
                **meta,
                **qa_json,
                "raw_output": generated_text,
                "valid_syntax": True
            })
        except Exception as e:
            print(f"Syntax Error (Model failed to output valid JSON): {e}")
            results.append({**meta, "valid_syntax": False, "error": str(e), "raw_output": generated_text})
            
    return results
 
 
 
# 2. Generate
raw_candidates = generate_candidates(data, num_candidates=10) # sampled down to 10
 
 
# 1. Create the directory if it doesn't exist
os.makedirs("outputs", exist_ok=True)
 
# 2. Find all files that match the pattern "prompt-*.csv"
existing_files = glob.glob("outputs/prompt_test/prompt-*.csv")
 
# Convert results to DataFrame
df = pd.DataFrame(raw_candidates)
 
# Generate a unique filename based on existing files
file_idx = len(existing_files) + 1
save_path = f"outputs/prompt_test/prompt-{file_idx}.csv"
 
# Save
df.to_csv(save_path, index=False)
print(f"✅ Saved {len(df)} candidates to {save_path}")
