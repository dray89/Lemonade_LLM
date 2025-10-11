import json
from re import A
from lemonade.api import from_pretrained
from openai import OpenAI
from huggingface_hub import hf_hub_download
from pathlib import Path
from typing import Optional
import os 

config_file_path = r"C:\Users\debra\video_business\ai_video_generator\config\lemonade_models.json"
    
class LemonadeApi:
    def __init__(self, config_file_path: str):
        '''Initialize the Lemonade API with a model and recipe.'''
        self.config_file_path = config_file_path
        self.config = self.load_config()
        self.genai_config_path = self.config.GENAI_CONFIG_PATH
        self.model_name = self.config.MODEL_NAME
        self.custom_params: Optional[dict] = self.config.MODEL_PARAMS if hasattr(self.config, 'MODEL_PARAMS') else {}

        self.genai_config = self.load_genai_config()
        self.model = self.load_model()

        self.prompt = self.load_prompt()
        self.response = None

    def load_prompt(self):

        prompt_file_path = self.config.get("PROMPT_FILE_PATH")

        if not prompt_file_path:
            #input custom logging logic here
            raise ValueError("Prompt file path is not set in the config.")

        if not os.path.isfile(prompt_file_path):
            #input custom logging logic here
            raise FileNotFoundError(f"Prompt file not found: {prompt_file_path}")

        try:
            # Convert to Path object for safer path handling
            prompt_file_path = Path(prompt_file_path)
            #Open the file
            with open(prompt_file_path, "r") as f:
                return f.read()
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Line No: 45 in lemonade_api.py:" 
                                    f"Unable to find file {prompt_file_path} with error: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error occurred when reading prompt file at {prompt_file_path}: {e}")

    def load_genai_config(self, model_path: str, 
                                genai_filename: str, 
                                local_dir: str, 
                                local_dir_use_symlinks: bool):

        try:
        # This resolves the exact path to the file inside the snapshot
            genai_config_path = hf_hub_download(repo_id=model_path, 
                                            filename=genai_filename, 
                                            local_dir=local_dir, 
                                            local_dir_use_symlinks=local_dir_use_symlinks)

            with open(genai_config_path, "r") as f:
                return json.load(f)
        except FileNotFoundError as e:
                raise FileNotFoundError(f"Line No: 65 in lemonade_api.py:" 
                                        f"Unable to find file {genai_config_path} with error: {e}")
    
    def load_config(self):
        '''Load the configuration from a JSON file.'''
        try:
            config = json.load(open(self.config_file_path, 'r'))
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Line No: 76 in lemonade_api.py:" 
                                    f"Unable to find file {self.config_file} with error: {e}")
        return config

    def compute_generation_budget(self, buffer=128):
        max_length = self.genai_config["search"]["max_length"]
        input_len = max(len(self.input_ids), self.input_ids.shape[-1] if isinstance(self.input_ids, dict) else max(len(self.input_ids), 1000))
        max_new_tokens = max(256, max_length - input_len - buffer)
        max_new_tokens = min(60000, max_new_tokens)  # Ensure it does not exceed a maximum value
        print(f"Max new tokens computed: {max_new_tokens} (Buffer: {buffer}, Max Length: {max_length}, Input Length: {input_len})")
        return max_new_tokens


    def get_all_model_names(self):
        """
        Return all model names under the top-level 'models' key.
        """
        if not self.config:
            self.load_config()
        models_section = self.config.get("models")
        if not isinstance(models_section, dict):
            raise ValueError("'models' key is missing or not a dict in config.")
        return list(models_section.keys())

    def get_model_paths(self, model):
        """
        Return all model paths under the top-level 'models' key.
        """
        models_section = self.config.get("models")
        lem_api = models_section.get(model).get("lemonade-api")
        self.model_path = lem_api
        return lem_api

    def pretrained(self):
        '''Load the pretrained model and tokenizer.'''
        self.load_config()
        self.load_genai_config()
        self.update_genai_config()
        self.model, self.tokenizer = from_pretrained(
                                        self.model_path, recipe = self.recipe
                                            )

    def initialize_tokenizer(self):
        self.input_ids = self.tokenizer(self.prompt, return_tensors=self.return_tensors).input_ids
        max_new_tokens = self.compute_generation_budget()  # Default budget
        self.max_new_tokens = max_new_tokens

    def generate_response(self):
        response = self.model.generate(self.input_ids, self.max_new_tokens)    
        self.response = self.tokenizer.decode(response[0])
        print(self.tokenizer.decode(response[0]))
        del self.model
        return self.response

    def list_server_models(self):
        """List models available in lemonade-server-dev.
         Model Name                           Downloaded    Details
        -----------------------------------  ------------  --------------
        DeepSeek-R1-Distill-Llama-8B-Hybrid  Yes           reasoning
        DeepSeek-R1-Distill-Llama-8B-NPU     Yes           -
        Llama-3.1-8B-Instruct-Hybrid         Yes           -
        Llama-3.2-1B-Instruct-Hybrid         Yes           -
        Llama-xLAM-2-8b-fc-r-Hybrid          Yes           -
        Mistral-7B-v0.3-Instruct-Hybrid      Yes           -
        Mistral-7B-v0.3-Instruct-NPU         Yes           -
        Phi-3.5-Mini-Instruct-NPU            Yes           -
        Qwen-2.5-7B-Instruct-Hybrid          Yes           -
        Qwen-2.5-7B-Instruct-NPU             Yes           -
        
        """
        try:
            result = subprocess.run(["lemonade-server-dev", "list"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                print(result.stdout)
            else:
                print(f"[ERROR] Failed to list models: {result.stderr}")
        except Exception as e:
            print(f"[ERROR] Could not access lemonade-server-dev: {e}")

if __name__ == "__main__":

    # Example usage
    
    model_name = "mistral_hybrid_7b"
    recipe = "oga-hybrid"
    
    api = LemonadeApi(model_name)
    failures = []
    successes = []
    for each in api.model_names:
        print("Processing model:", each)
        try:
            api.model_name = api.get_model_paths(each)
            print("Model path:", api.model_name)
            api.prompt = "What is the capital of France?"
            api.pretrained()
            api.generate_response()
            successes.append((each, api.response))
        except Exception as e:
            failures.append((each, str(e)))
            continue
    print("Successes:", successes)
    print("Failures:", failures)

        
