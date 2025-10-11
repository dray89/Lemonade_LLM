from lemonade_api import *
#from lemonade_llm.lemonade_api import LemonadeApi
import json
import os
from datetime import datetime
import re

class RunIdeaInference:
    def __init__(self):
        '''

        information on error: RuntimeError: Error loading onnx_custom_ops.dll not found which depends on libutf8_validity.dll which is missing. (Error 126: The specified module could not be found.):
        Make sure you are in the right directory. If you are not in the right directory, it will not be able to find the custom ops file. Check your directory settings. 

        information on error: 2025-08-17 17:27:51.0508784 [E:onnxruntime:onnxruntime-genai, sequential_executor.cc:572 onnxruntime::ExecuteKernel] Non-zero status code returned while running MatMulNBits node. Name:MatMulNBits_2_0 Status Message: Weights not loaded in MatMulNBits_2_0
                    It is a problem with iterating over script prompts. Need to del Model after each iteration.
        For more unique responses,
        Try: completion = client.chat.completions.create(
             model="Qwen2.5-7B-Instruct-Hybrid",
                messages=messages,
                 temperature=0.9,
                 top_p=0.95 )

                 if new_idea not in previous_ideas:
                    save(new_idea)
                else:
                    regenerate()
        
            You can hash ideas or use semantic similarity to catch near-duplicates.

            Rotate between Qwen, Mistral, and Phi-3.5 to get stylistic diversity. Each has a slightly different tone and phrasing
            
            or

                        from lemonade.api import from_pretrained

            model, tokenizer = from_pretrained("amd/Qwen2.5-7B-Instruct-awq-g128-int4-asym-bf16-onnx-ryzen-strix", recipe="oga-hybrid")

            response = model.generate(
                prompt="Give me a unique idea for a productivity video",
                temperature=0.9,
                top_p=0.95,
            )
            
        '''
        self.num_ideas = 3 # Number of ideas to generate
        self.pattern = r'"ideas"\s*:\s*\[(.*?)\]'
        self.type = "ideas"
        self.prompts_dir = r"C:\Users\debra\video_business\ai_video_generator\prompts"
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.prompt_input = self.get_prompt_input_for_today()
        self.topic = self.prompt_input.get("topic", "an unspecified topic")
        self.minutes = self.prompt_input.get("minutes", 15)
        self.word_count = self.prompt_input.get("word_count", self.minutes * 150)
        self.medium = self.prompt_input.get("medium", "YouTube")
        self.model_name = self.prompt_input.get("idea_model", "mistral_hybrid_7b")
        self.temperature = self.prompt_input.get("temperature", 0.7)
        self.top_p = self.prompt_input.get("top_p", 0.95)
        self.do_sample = self.prompt_input.get("do_sample", True)
        self.early_stopping = self.prompt_input.get("early_stopping", False)
        self.no_repeat_ngram_size = self.prompt_input.get("no_repeat_ngram_size", 2)
        self.num_beams = self.prompt_input.get("num_beams", 1)
        self.past_present_share_buffer = self.prompt_input.get("past_present_share_buffer", 0)
        #self.min_length = 250
        self.min_length = max(self.prompt_input.get("min_idea_length"), self.num_ideas*100*1.5) # Num ideas multiplied by 100 multiplied by 1.5. Set to 150% of the minimum length, which is 100 words
        self.repetition_penalty = self.prompt_input.get("repetition_penalty", 1.2)
        self.ideas_system_message = ideas_system_message()
        self.user_prompt = get_ideas_prompt(self.num_ideas, self.minutes, self.medium, self.topic)
        self.prompt = self.ideas_system_message + "\n" + self.user_prompt
        self.config_file = r"C:\Users\debra\video_business\ai_video_generator\config\lemonade_models.json"
        self.api = LemonadeApi(self.model_name, self.temperature, self.top_p, self.repetition_penalty, self.do_sample, self.early_stopping, self.no_repeat_ngram_size, self.num_beams, self.past_present_share_buffer, self.min_length)
        self.model_path = self.api.get_model_paths(self.model_name)
        self.idea_response = None
        self.out_dir = "./output/ideas/"
        self.response = None

    def get_prompt_input_for_today(self):
        folder = os.path.join(self.prompts_dir, self.today)
        filename = f"input_{self.today}.json"
        file_path = os.path.join(folder, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data


    def save_output(self, data, filename):
        file_path = os.path.join(self.out_dir, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, separators=(',', ':'))
            print("successfully saved output to", file_path)

    def generate_ideas(self):
        self.api.prompt = self.prompt
        self.api.pretrained()
        self.api.initialize_tokenizer()
        self.idea_response = self.api.generate_response()
        self.combined_ideas = self.combine_all_simple(self.idea_response, 1)
        print("Saving response output to:", self.out_dir, "/responses/")
        self.save_output(self.combined_ideas, f"responses/{self.timestamp}_{self.model_name}_script_ideas.json")
        self.save_output(self.prompt, f"prompts/{self.timestamp}_{self.model_name}_prompt.txt")

    def combine_all_simple(self, text, index):
        """Simple approach to combine all ideas from multiple JSON objects."""
    
        all_ideas = []
    
        # Use regex to find all "ideas" arrays
        pattern = self.pattern
        matches = re.findall(pattern, text, re.DOTALL)
        if len(matches) == 0:
            all_ideas.append(json.loads(str(text)))
        if len(matches) == 1:
            all_ideas.append({self.type: matches[0]})
        elif len(matches) > 1 and self.type != "ideas":
            all_ideas.append({self.type:matches[index:]})
        if self.type == "ideas":
            # If there are multiple matches, we need to parse each one
            # Start from the specified index
            
            for match in matches[index:]:
                # Split individual idea objects
                idea_pattern = r'\{[^}]+\}'
                ideas = re.findall(idea_pattern, match) #Should return list of strings
        
                for idea_str in ideas:
                    try:
                        # Add the braces back and parse
                        idea_obj = json.loads(idea_str)
                        all_ideas.append(idea_obj)
                    except json.JSONDecodeError:
                        continue
    
        return {self.type: all_ideas}

        
class RunScriptInference(RunIdeaInference):
    def __init__(self, input_dir, **kwargs):
        super().__init__(**kwargs)
        self.ideas_list = None
        self.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.pattern = r'"script"\s*:\s*"(.*?)"\s*(?:\}|$)'
        self.type = "scripts"
        self.title = None
        self.description = None
        self.input_dir = input_dir
        self.prompt_input = self.get_prompt_input_for_today()
        self.topic = self.prompt_input.get("topic", "an unspecified topic")
        self.minutes = self.prompt_input.get("minutes", 15)
        self.word_count = self.prompt_input.get("word_count", self.minutes * 150)
        self.medium = self.prompt_input.get("medium", "YouTube")
        self.model_name = self.prompt_input.get("script_model", "mistral_hybrid_7b")
        self.model_path = None
        self.min_length = self.word_count*1.5 # 1.5 tokens per word, so 2000 words is 3000 tokens
        self.api = None
        self.out_dir = "./output/scripts/"
        self.combined_scripts = None
        self.script_system_message = get_script_system_message(medium, word_count, minutes)

        self.script_prompt = get_script_prompt(medium, word_count, minutes)
        self.prompt = None
        self.script_prompts = []

        self.script_responses = []

    def generate_scripts(self):
        """Generate scripts based on the script prompts."""
        counter = 0
        for each in self.script_prompts:
            # For Mistral - Num Beams must be set to 1.
            #Increases the number of beams by 1 for each script prompt4
            self.api = LemonadeApi(self.model_name, self.temperature, self.top_p, self.repetition_penalty, self.do_sample, self.early_stopping, self.no_repeat_ngram_size, self.num_beams, self.past_present_share_buffer, self.min_length)
            print(f"[INFO] Getting model path for {self.model_name}")
            self.model_path = self.api.get_model_paths(self.model_name) #Finds model path from model_name in config
            print(f"running pretrained from api {self.api.model_path}{self.api.recipe}")
            self.api.pretrained() #Needs model path and recipe. Outputs tokenizer and model
            print(f"[INFO] Generating script for prompt: {each}")
            self.prompt = self.script_system_message + each #Sets new prompt for every iteration
            self.api.prompt = self.prompt
            print(f"[INFO] Initializing tokenizer {self.api.prompt}{self.api.return_tensors}")
            self.api.initialize_tokenizer() #Needs tokenizer from pretrained, prompt, and return_tensors from config. Outputs input_ids
            print(f"[INFO] Generating response for script prompt: Input Ids: {self.api.input_ids} Tokens: {self.api.max_new_tokens}")
            script_response = self.api.generate_response() #Uses model to generate response with input_ids and max new tokens. Decodes the response with the tokenizer.
            self.type = self.ideas_list[counter]["title"]
            script = self.combine_all_simple(script_response, 1)
            self.script_responses.append(script)
            counter += 1
            print(f"[INFO] Script generated", counter)
            
        print("Saving response output to:", self.out_dir, "/responses/")
        try:
            self.save_output({"scripts": self.script_responses}, f"responses/{self.timestamp}_{self.model_name}_scripts.json")
            self.save_output(self.prompt, f"prompts/{self.timestamp}_{self.model_name}_script_prompt.txt")
        except:
           pass
        return self.combined_scripts

    def generate_script_prompts(self, ideas):
        # Generate script prompts
        script_prompts = []
        if isinstance(ideas,dict) and "ideas" in ideas:
            ideas_list = ideas["ideas"] #Returns a list of dictionaries with keys "title" and "description"
            self.ideas_list = ideas_list
            if isinstance(ideas_list, str):
                print("found a string within the ideas key of a dictionary object instead of additional JSON objects")
                try:
                    ideas_dictionary = json.loads(ideas_list)
                except:
                    ideas_dictionary = ideas_list
            else:
                for idea in ideas_list:
                    script_prompts.append(self.script_prompt.format(idea["title"], idea["description"]))
        else:
            script_prompts.append(self.script_prompt + "\n" + str(ideas))
        self.save_output({"script_prompts":script_prompts}, filename=f"prompts/script_prompts_{self.timestamp}_{self.model_name}.json")
        self.script_prompts = script_prompts
        return script_prompts
    

    def combine_all_simple(self, text, index):
        pattern = self.pattern
        matches = re.findall(pattern, text, re.DOTALL)
        if len(matches) == 0:
            script = json.loads(str(text))
        if len(matches) == 1:
            script = {self.type: matches[0]}
        elif len(matches) > 1 and self.type != "ideas":
            script = {self.type:matches[index:]}
        return script

def main():
    """Main workflow function"""

    # Step 1: Generate ideas using RunIdeaInference
    print("=" * 50)
    print("STEP 1: GENERATING IDEAS")
    print("=" * 50)
    idea_generator = RunIdeaInference()
    idea_generator.generate_ideas()
    
    print("[INFO] Script idea generation completed.")
    response = idea_generator.combined_ideas
    print("combined ideas:", response)
    
    
    input_dir = idea_generator.out_dir
    
     # Step 2: Generate scripts using RunScriptInference
    print("\n" + "=" * 50)
    print("STEP 2: GENERATING SCRIPTS FROM IDEAS")
    print("=" * 50)
    script_generator = RunScriptInference(input_dir)
    script_generator.generate_script_prompts(response)
    script_generator.generate_scripts()
    return (script_generator.script_responses, script_generator.combined_scripts)

if __name__ == "__main__":
    main()