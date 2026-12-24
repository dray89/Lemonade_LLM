import json
from huggingface_hub import model_info
from prompt_loader import PromptLoader
from pydantic_config_loader import LoadConfig
from lemonade.api import from_pretrained, get_system_info, get_device_info
from openai import OpenAI
from pathlib import Path
from typing import Optional, List, Dict, Union
import os 
from huggingface import HuggingFace
from lemonade_cli import LemonadeCLI
import pandas as pd

class LemonadeApi:
    def __init__(self, config_file_path: str | bytes | os.PathLike):
        '''Initialize the Lemonade API with a model and recipe.'''
        self.config_file_path: str | bytes | os.PathLike = config_file_path
        self.config: dict = LoadConfig(config_file_path=self.config_file_path).config
        self.model_info = self._get_model_info()
        self.prompts: List[Dict[str, str]] = PromptLoader(prompt_file_path=self.config.PROMPT_FILE_PATH).prompt_dict

        self.model_name: str = self.config.MODEL_NAME
        self.custom_params: Optional[dict] = self.config.MODEL_PARAMS if hasattr(self.config, 'MODEL_PARAMS') else {}
        
        self.hf_manager = HuggingFace(model_name=self.model_name)
        self.cli_manager = LemonadeCLI()
        
        self.response: list = []

    def _get_model_info(self):
        try:

            with open("./models/lemonade_models.json", 'r') as f:
                model_info = json.load(f)
            print(f"Loaded model info for models: {list(model_info.keys())}")
            return model_info

        except FileNotFoundError as e:
            raise FileNotFoundError(f"File lemonade_models.json not found: {e}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"File lemonade_models.json has been corrupted and will not load: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error occurred when reading lemonade_models.json: {e}")

    def _get_checkpoint(self):
        '''Get the model path from the lemonade_models.json file.'''
        model_info = self.model_info
        model_path = model_info.get(self.model_name, {}).get("Checkpoint", "")
        if not model_path:
            raise ValueError(f"Model path for {self.model_name} not found in lemonade_models.json")
        print(f"Retrieved checkpoint for model {self.model_name}: {model_path}")
        return model_path

    def _get_recipe(self):
        model_info = self.model_info

        recipe = model_info.get(self.model_name, {}).get("Recipe", "")
        if not recipe:
            return 

        #possible_recipes = ['hf-cpu', 'hf-dgpu', 'oga-cpu', 'oga-hybrid', 'oga-npu']
        print(f"Retrieved recipe for model {self.model_name}: {recipe}")
        return recipe

    def _check_model_compatibility(self, recipe: str):
        '''Check if the model is compatible with the current system.'''

        device_info = get_device_info()
        
        if not recipe:
            return 

        available = []
        for key, value in device_info.items():
            if type(value) is not dict:
                inner = value[0]
            else:
                inner = value

            if not "available" in list(inner.keys()):
                continue

            if inner.get("available") == True:
                available.append(key)
            else:
                continue

            print(f"Determining model compatibility.")
  
            if not "inference_engines" in list(inner.keys()):
                continue 

            for engine, value in inner['inference_engines'].items():

                if engine in recipe and value['available'] == True:
                    return True

                elif engine in recipe and value['available'] == False:
                    return value['error']
        

        return False

    def get_compatible_recipes(self):
        '''Get a list of compatible recipes for the current system.'''
        device_info = get_device_info()
        available_devices = []
        engines = []
        return_dict = {}
        
        for key in device_info:
            if not "available" in list(device_info[key].keys()):
                continue

            if device_info[key]['available'] == True:
                available_devices.append(key)

        for key in available_devices:
            if not "inference_engines" in list(device_info[key].keys()):
                continue 

            engines = []
            for engine, value in device_info[key]['inference_engines'].items():
                if value['available'] == True:
                    engines.append(engine)

            return_dict[key] = engines
        print(f"Compatible recipes for this system: {return_dict}")
        return return_dict

    def compute_generation_budget(self, max_length_override: int = 60000, buffer:int =128):
        """
        Compute the maximum number of new tokens that can be generated.
        """
        print("Computing generation budget...")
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

    def pretrained(self):
        '''Load the pretrained model and tokenizer.'''
        model_name = self.model_name

        model_exists = self.cli_manager.model_exists(model_name)
        if not model_exists:
            print(f"Model {model_name} does not exist in lemonade-server-dev. Available models are: {self.cli_manager.all_server_models()}")
            return False, False
        '''
        model_downloaded = self.cli_manager.model_downloaded(model_name)
        if not model_downloaded:
            self.cli_manager.pull_model(model_name)
        '''
        recipe = self._get_recipe()
        compatibility = self._check_model_compatibility(recipe)

        if isinstance(compatibility, str):
            raise RuntimeError(f"Your system does not meet the system requirements to run this model: {compatibility}"
                               f"Available recipes are:{self.get_compatible_recipes()}")

        elif compatibility == False:
            raise RuntimeError(f"Your system does not meet the system requirements to run this model with recipe {recipe}." 
                                f"Available recipes for your system are: {self.get_compatible_recipes()}") 
        
        checkpoint = self._get_checkpoint()

        try:
            print(f"Loading model {model_name} from checkpoint {checkpoint} with recipe {recipe}.")
            model, tokenizer = from_pretrained(
                                        checkpoint, recipe = recipe
                                            )
        except Exception as e:
            raise RuntimeError(f"Failed to load model from path {checkpoint} with recipe {recipe}: {e}")

        return model, tokenizer

    def format_prompt(self):
        '''Format the prompt with the input data.'''
        system_template = "[START SYSTEM MESSAGE] {system} [END SYSTEM MESSAGE]"
        prompt_template = "[START USER PROMPT] {user} [END USER PROMPT]"
        prompts = self.prompts

        if isinstance(prompts, str):
                return prompt_template.format(user = prompts)  # If the prompt is already a string, return it as is

        if not isinstance(prompts, list):
            prompts = [prompts]

        formatted_prompts = []

        for prompt in prompts:
            if isinstance(prompt, str):
                formatted_prompts.append(prompt_template.format(user = prompt))
                continue

            if not isinstance(prompt, dict):
                raise ValueError(f"Individual prompts must be a dictionary or a string. Received {prompt} of type {type(prompt)}")

            try:
                system = prompt.get("system_instruction", "")
                user = prompt.get("prompt", "")
                
                system = system_template.format(system=system)
                user = prompt_template.format(user=user)

                full_prompt = f"{system} {user} [START ASSISTANT RESPONSE]"
                formatted_prompts.append(full_prompt)

            except KeyError as e:
                raise KeyError(f"Missing key in input data for template formatting: {e}")
            except Exception as e:
                raise RuntimeError(f"Error formatting prompt: {e}")

        print(f"Formatted {len(formatted_prompts)} prompts.")
        return formatted_prompts

    def generate_response(self, return_tensors: Optional[str] = "pt"):

        formatted_prompts = self.format_prompt()
        
        i = 1
        for formatted_prompt in formatted_prompts:
            print("+"*80)
            print(f"Processing prompt {i}/{len(formatted_prompts)}")
            model , tokenizer = self.pretrained()
            if not model or not tokenizer:
                raise RuntimeError("Model or tokenizer could not be loaded.")
            print(f"Obtaining input_ids with prompt: {formatted_prompt}.")
            input_ids = tokenizer(formatted_prompt, return_tensors=return_tensors).input_ids
            
            max_new_tokens = self.compute_generation_budget()  # Default budget
            print(f"Calculated generation budget as {max_new_tokens} new tokens.")
            response = model.generate(input_ids, max_new_tokens)
            print(f"Generated response tokens: {response}")
            response = tokenizer.decode(response[0])
            print(f"Decoded response: {response}")
            #For batch processing, iterate over each response
            self.response.append({i: {"prompt": formatted_prompt, 
                                      "response": response}})

            # For debugging purposes, comment the next line
            print(response)
            i +=1
            print("+"*80)
            # Critical or you will run into errors
            del model
        
        self.write_response(output_file_path=self.config.OUTPUT_FILE_PATH)

        return self.response

    def write_response(self, output_file_path: str | bytes | os.PathLike):
        '''Write the response to a file.'''
        print(f"Writing response to file: {output_file_path}")
        if not self.response:
            raise ValueError("No response to write. Generate a response first.")
        try:
            with open(output_file_path, 'w') as f:
                json.dump(self.response, f, indent=4)

        except Exception as e:
            raise RuntimeError(f"Error writing response to file {output_file_path}: {e}")
        return True


if __name__ == "__main__":

    config_file_path = r"C:/Users/debra/lemonade_llm/config/config.py"

    # Example usage    

    api = LemonadeApi(config_file_path)

    response = api.generate_response()






        
