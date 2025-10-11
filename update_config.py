from ast import mod
import json
from pathlib import Path
from pyexpat import model
import os
update_source = {
    "models": {
        # NPU
        "Qwen-2.5-7B-Instruct-NPU": "amd/Qwen2.5-7B-Instruct-awq-g128-int4-asym-bf16-onnx-ryzen-strix",
        "DeepSeek-R1-Distill-Llama-8B-NPU": "amd/DeepSeek-R1-Distill-Llama-8B-awq-g128-int4-asym-bf16-onnx-ryzen-strix",
        "Mistral-7B-v0.3-Instruct-NPU": "amd/Mistral-7B-Instruct-v0.3-awq-g128-int4-asym-bf16-onnx-ryzen-strix",
        "Phi-3.5-Mini-Instruct-NPU": "amd/Phi-3.5-mini-instruct-awq-g128-int4-asym-bf16-onnx-ryzen-strix",

        # Hybrid
        "qwen_hybrid": "amd/Qwen2.5-0.5B-Instruct-awq-g128-int4-asym-fp16-onnx-hybrid",
        "qwen_hybrid_3b": "amd/Qwen2.5-3B-Instruct-awq-uint4-asym-g128-lmhead-g32-fp16-onnx-hybrid",
        "llama_hybrid_8b": "amd/Llama-3.1-8B-Instruct-awq-asym-uint4-g128-lmhead-onnx-hybrid",
        "Llama-xLAM-2-8b-fc-r-Hybrid": "amd/Llama-xLAM-2-8b-fc-r-awq-g128-int4-asym-bfp16-onnx-hybrid",
        "phi_hybrid": "amd/Phi-3-mini-4k-instruct-awq-g128-int4-asym-fp16-onnx-hybrid",
        "gemma_hybrid": "amd/Gemma-2-2b-it-awq-g128-int4-asym-fp16-onnx-hybrid",
        "Qwen-2.5-7B-Instruct-Hybrid": "amd/Qwen2.5-7B-Instruct-awq-uint4-asym-g128-lmhead-g32-fp16-onnx-hybrid",
        "DeepSeek-R1-Distill-Llama-8B-Hybrid": "amd/DeepSeek-R1-Distill-Llama-8B-awq-asym-uint4-g128-lmhead-onnx-hybrid",
        "Mistral-7B-v0.3-Instruct-Hybrid": "amd/Mistral-7B-Instruct-v0.3-awq-g128-int4-asym-fp16-onnx-hybrid",

        # CPU
        "Qwen-1.5-7B-Chat-CPU": "amd/Qwen1.5-7B-Chat_uint4_asym_g128_float16_onnx_cpu",
        "DeepSeek-R1-Distill-Llama-8B-CPU": "amd/DeepSeek-R1-Distill-Llama-8B-awq-asym-uint4-g128-lmhead-onnx-cpu",
        "DeepSeek-R1-Distill-Qwen-7B-CPU": "amd/DeepSeek-R1-Distill-Llama-8B-awq-asym-uint4-g128-lmhead-onnx-cpu"
    }
}
def load_model_info(models_path: str):
    if not models_path:
        return update_source

    if not os.path.isfile(models_path):
        return {}

    try:
        # Convert to Path object for safer path handling
        base_config_path = Path(models_path)
        # Load base config
        with base_config_path.open("r", encoding="utf-8") as f:
            base_config = json.load(f)
            # Ensure 'models' section exists
            base_config.setdefault("models", {})
            return base_config 

    except (json.JSONDecodeError, IOError) as e:
        return update_source

def update_models(models_section: dict, update_source: dict):
    # Ensure models_section is a dictionary
    if not isinstance(models_section, dict):
        models_section = {}

    try:
        # Update models section with new entries or modifications
        for model_name, new_model_id in update_source.get("models", {}).items():

            if model_name not in models_section:
                # Add new entry
                models_section.update({model_name: {"lemonade-api": new_model_id}})


            if model_name in models_section:
                # Update existing entry
                if not models_section.get(model_name).get("lemonade-api", None):
                    models_section.update({model_name: {"lemonade-api": new_model_id}})
                else:
                    models_section[model_name]["lemonade-api"] = new_model_id

    except Exception as e:
        # Change to custom logging method if needed
        print("#"*70)
        print(f"Models section: {models_section}")
        print(f"model_name: {model_name}, new_model_id: {new_model_id}")
        print("#"*70)
        print(f"[ERROR] Failed to update models section: {e}")

    return models_section

def update_config(models_path: str, output_path: str):
        # Load base config and models section
        base_config = load_model_info(models_path)
        # Update models section
        print(base_config)
        models_section = update_models(base_config.get("models", {}), update_source)
        print(models_section)
        # Write updated models_section back to base_config for explicitness (not strictly necessary)
        base_config["models"] = models_section # Dictionaries are mutable so changes to models_section reflect in base_config

        output_path = Path(output_path)
        # Write updated config to file
        try:
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(base_config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            #Replace with custom logging logic if needed
            print(f"Failed to write config to path {output_path} with error {e}"
                  f"  Config: {base_config}")
            

        # Change to custom logging method if needed
        print(f"[INFO] Updated config written to {output_path.resolve()}")

if __name__ == "__main__":
    models_path = r".\config\lemonade_models.json" 
    output_path = r".\config\lemonade_config.json"
    update_config(models_path, output_path)
