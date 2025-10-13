import json
from prompt_loader import PromptLoader
from pydantic_config_loader import LoadConfig
from lemonade.api import from_pretrained
from openai import OpenAI
from pathlib import Path
from typing import Optional, List, Dict, Union
import os 
from huggingface import HuggingFace

class LemonadeApi:
    def __init__(self, config_file_path: str | bytes | os.PathLike):
        '''Initialize the Lemonade API with a model and recipe.'''
        self.config_file_path: str | bytes | os.PathLike = config_file_path
        self.config: dict = LoadConfig(config_file_path=self.config_file_path).config

        self.prompts: List[Dict[str, str]] = PromptLoader(prompt_file_path=self.config.PROMPT_FILE_PATH).prompt_dict

        self.model_name: str = self.config.MODEL_NAME
        self.custom_params: Optional[dict] = self.config.MODEL_PARAMS if hasattr(self.config, 'MODEL_PARAMS') else {}
        
        self.hf_manager = HuggingFace(model_name=self.model_name)

        self.model = self.load_model()
        self.response: list = list()

    def compute_generation_budget(self, max_length_override: int = 60000, buffer:int =128):
        """
        Compute the maximum number of new tokens that can be generated.
        """
        if "search" not in self.genai_config:
            #insert logging error here to investigate abnormal genai_config structure
            return 2048  # Default value if 'search' key is missing

        search = self.genai_config.get("search")

        if "max_length" not in search:
            #insert logging error here to investigate abnormal genai_config structure
            return 2048  # Default value if 'max_length' is missing

        max_length = search.get("max_length")

        if not isinstance(self.input_ids, (list, dict)):
            #insert logging error here to investigate abnormal input_ids structure
            return 2048  # Default value if input_ids is not a list or dict

        if isinstance(self.input_ids, dict):
            input_len = max(len(self.input_ids), self.input_ids.shape[-1])
        else: 
            input_len = max(len(self.input_ids), 1000)

        max_new_tokens = max(0, max_length - input_len - buffer) # minimum of 256 new tokens 

        if max_new_tokens == 0:
            raise ValueError("Input length exceeds or equals max_length minus buffer. Cannot generate new tokens.")

        max_new_tokens = min(max_length_override, max_new_tokens)  # Ensure it does not exceed a maximum value
        
        #For debugging purposes, uncomment the next line
        print(f"Max new tokens computed: {max_new_tokens} (Buffer: {buffer}, Max Length: {max_length}, Input Length: {input_len})")
        
        return max_new_tokens

    def pretrained(self, model_path: str, recipe: str):
        '''Load the pretrained model and tokenizer.'''
        try:
            model, tokenizer = from_pretrained(
                                        model_path, recipe = recipe
                                            )
        except Exception as e:
            raise RuntimeError(f"Failed to load model from path {model_path} with recipe {recipe}: {e}")

        return model, tokenizer

    def generate_response(self, recipe, formatted_prompt, return_tensors):
        available_models = []
        model_path = self.get_hf_model_path()
        if not model_path:
            self.pull_model()
            models = self.available_server_models()

        model , tokenizer = self.pretrained(model_path, recipe)

        input_ids = tokenizer(formatted_prompt, return_tensors=return_tensors).input_ids

        max_new_tokens = self.compute_generation_budget()  # Default budget

        response = model.generate(input_ids, max_new_tokens)

        #For batch processing, iterate over each response
        self.response.append(tokenizer.decode(response[0]))

        # For debugging purposes, comment the next line
        print(self.response)

        # Critical or you will run into errors
        del model

        return self.response


if __name__ == "__main__":

    config_file_path = r"C:/Users/debra/lemonade_llm/config/config.py"

    # Example usage    
    failures = []
    successes = []

    available_server_models = LemonadeApi.available_server_models()

    api = LemonadeApi(config_file_path)

    for each in available_server_models:
        print("Processing model:", each)
        try:
            api.model_name = each
            print("Model path:", api.model_name)
            api.prompt = "What is the capital of France?"

            api.generate_response()
            successes.append((each, api.response))
        except Exception as e:
            failures.append((each, str(e)))
            continue
    print("Successes:", successes)
    print("Failures:", failures)

        
