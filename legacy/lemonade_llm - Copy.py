'''
This module provides prompt generation using the Lemonade package.
Uses intelligent model selection from config file with shortcut names.
Supports all lemonade-server models with device-specific optimization.
'''

import os
import json
import sys
import re
import subprocess
import time
from datetime import datetime
from abc import abstractmethod
from pathlib import Path
from lemonade.api import from_pretrained

# Optional imports for server functionality
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# Default model configuration - based on lemonade-server-dev available models
DEFAULT_MODEL_CONFIG = {
    "models": {
        # Fix the model mapping - remove qwen_hybrid as it doesn't exist
        "models": {
        # Downloaded Models (Ready to use)
        "mistral_hybrid_7b": "Mistral-7B-v0.3-Instruct-Hybrid",
        "gpt_oss_120b": "gpt-oss-120b-GGUF",
        
        # NPU Models (Available for download)
        "qwen_npu_7b": "Qwen-2.5-7B-Instruct-NPU",
        "mistral_npu_7b": "Mistral-7B-v0.3-Instruct-NPU",
        "phi_npu": "Phi-3.5-Mini-Instruct-NPU",
        "deepseek_npu_8b": "DeepSeek-R1-Distill-Llama-8B-NPU",
        
        # CPU Models (Available for download)
        "qwen_cpu_7b": "Qwen-1.5-7B-Chat-CPU",
        "phi_cpu": "Phi-3-Mini-Instruct-CPU",
        "deepseek_cpu_8b": "DeepSeek-R1-Distill-Llama-8B-CPU",
        "deepseek_cpu_qwen_7b": "DeepSeek-R1-Distill-Qwen-7B-CPU",
        
        # Reasoning Models (GGUF - Available for download)
        "deepseek_qwen_8b": "DeepSeek-Qwen3-8B-GGUF",
        "qwen3_8b": "Qwen3-8B-GGUF",
        "qwen3_14b": "Qwen3-14B-GGUF",
        "qwen3_30b": "Qwen3-30B-A3B-Instruct-2507-GGUF",
        "qwen3_30b_a3b": "Qwen3-30B-A3B-GGUF",
        "gpt_oss_20b": "gpt-oss-20b-GGUF",
        "llama_scout_17b": "Llama-4-Scout-17B-16E-Instruct-GGUF",
        "glm_air": "GLM-4.5-Air-UD-Q4K-XL-GGUF",
        
        # Vision Models (Available for download)
        "qwen_vision_7b": "Qwen2.5-VL-7B-Instruct-GGUF",
        
        # Embedding Models (Available for download)
        "nomic_embed_v1": "nomic-embed-text-v1-GGUF",
        "nomic_embed_v2": "nomic-embed-text-v2-moe-GGUF",
        "bge_reranker": "bge-reranker-v2-m3-GGUF"
    },
    
    "device_preferences": {
        "npu": ["qwen_npu_7b", "deepseek_npu_8b", "mistral_npu_7b", "phi_npu"],
        "hybrid": ["llama_hybrid_1b", "mistral_hybrid_7b", "qwen_hybrid_7b", "deepseek_hybrid_8b", "llama_hybrid_8b", "llama_xlam_8b"],
        "cpu": ["qwen_cpu_7b", "deepseek_cpu_8b", "phi_cpu", "qwen_cpu_small"],
        "gguf": ["qwen3_8b", "qwen3_14b", "qwen3_30b", "deepseek_qwen_8b", "gpt_oss_120b"]
    },
    
    "downloaded_models": [
        "llama_hybrid_1b",
        "mistral_hybrid_7b", 
        "gpt_oss_120b"
    ]
}
}
class ModelConfigManager:
    """Manages model configuration from file and provides model selection logic."""
    
    def __init__(self, task_type, output_length=1000, device_preference="hybrid", config_path="./config/lemonade_models.json"):
        self.task_type = task_type
        self.output_length = output_length
        self.device_preference = device_preference
        self.config_path = config_path
        self.config = self.load_config()
        self.model_id = self.select_model()
        self.available_models = self.list_available_models()

        
    def load_config(self):
        """Load configuration from file or create default."""
        print(f"[DEBUG] Looking for config at: {os.path.abspath(self.config_path)}")
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                print(f"[INFO] Loaded model config from {self.config_path}")
                
                # Debug: check if we have the correct models
                if "qwen_hybrid" in config.get("models", {}):
                    print("[WARNING] Config contains old model names - deleting and recreating")
                    os.remove(self.config_path)
                    return self.load_config()  # Recursively call to recreate
                
                return config
            else:
                print(f"[INFO] Config file not found, creating new one at {self.config_path}")
                os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
                self.save_config(DEFAULT_MODEL_CONFIG)
                print(f"[INFO] Created default model config at {self.config_path}")
                return DEFAULT_MODEL_CONFIG
        except Exception as e:
            print(f"[WARNING] Failed to load config: {e}. Using default configuration.")
            return DEFAULT_MODEL_CONFIG
    
    def save_config(self, config=None):
        """Save current configuration to file."""
        if config is None:
            config = self.config
            
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Saved model config to {self.config_path}")
    
    def get_model_id(self, shortcut_name):
        """Get full model ID from shortcut name."""
        return self.config["models"].get(shortcut_name, shortcut_name)
    
    def select_model(self):
        """Select the best model based on task type, output length, and device."""
        task_config = self.config["task_assignments"].get(self.task_type, {})
        
        if self.task_type == "coding":
            shortcut_name = task_config.get("any")
        elif self.output_length < 1000:
            shortcut_name = task_config.get("short")
        else:
            shortcut_name = task_config.get("long")
        
        if not shortcut_name:
            device_models = self.config["device_preferences"].get(self.device_preference, [])
            if device_models:
                shortcut_name = device_models[0]
            else:
                shortcut_name = self.config["task_assignments"]["fallback"]
        
        model_id = self.get_model_id(shortcut_name)
        print(f"[INFO] Selected {shortcut_name} ({model_id}) for task:{self.task_type}, length:{self.output_length}, device:{self.device_preference}")
        return model_id
    
    def list_available_models(self):
        """List all available model shortcuts with download status."""
        print("\n=== Available Model Shortcuts ===")
        
        # Get download status from lemonade-server-dev
        downloaded_models = set()
        try:
            result = subprocess.run(["lemonade-server-dev", "list"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if "Yes" in line:
                        # Extract model name (first column)
                        model_name = line.split()[0]
                        downloaded_models.add(model_name)
        except:
            print("[WARNING] Could not check download status")
        return result.stdout 
        
        # Categorize models
        categories = {
            "Ready to Use (Downloaded)": [],
            "NPU Models (Ryzen Strix)": [],
            "Hybrid Models (NPU + CPU)": [],
            "CPU Models": [],
            "Reasoning Models (GGUF)": [],
            "Coding Models": []
        }
        
        for shortcut, model_id in self.config["models"].items():
            downloaded = model_id in downloaded_models
            status = "[READY]" if downloaded else "[NEEDS DOWNLOAD]"
            
            if downloaded:
                categories["Ready to Use (Downloaded)"].append((shortcut, model_id, status))
            elif "NPU" in model_id or "npu" in shortcut:
                categories["NPU Models (Ryzen Strix)"].append((shortcut, model_id, status))
            elif "Hybrid" in model_id or "hybrid" in shortcut:
                categories["Hybrid Models (NPU + CPU)"].append((shortcut, model_id, status))
            elif "CPU" in model_id or "cpu" in shortcut:
                categories["CPU Models"].append((shortcut, model_id, status))
            elif "GGUF" in model_id or "coder" in shortcut or "qwen3" in shortcut:
                if "coder" in shortcut or "devstral" in shortcut:
                    categories["Coding Models"].append((shortcut, model_id, status))
                else:
                    categories["Reasoning Models (GGUF)"].append((shortcut, model_id, status))
        
        for category, models in categories.items():
            if models:  # Only show categories that have models
                print(f"\n{category}:")
                for shortcut, model_id, status in models:
                    print(f"  {shortcut:<25} -> {model_id:<35} {status}")

def list_server_models():
    """List models available in lemonade-server-dev."""
    try:
        result = subprocess.run(["lemonade-server-dev", "list"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(result.stdout)
        else:
            print(f"[ERROR] Failed to list models: {result.stderr}")
    except Exception as e:
        print(f"[ERROR] Could not access lemonade-server-dev: {e}")
    

def check_model_downloaded(model_name):
    """Check if a model is downloaded in lemonade-server-dev."""
    try:
        result = subprocess.run(
            ["lemonade-server-dev", "list"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            # Parse the output to check if model is downloaded
            lines = result.stdout.strip().split('\n')
            for line in lines:
                if model_name in line and "Yes" in line:
                    return True
        return False
    except Exception as e:
        print(f"[WARNING] Could not check model status: {e}")
        return False

def download_model(model_name):
    """Download a model using lemonade-server-dev."""
    try:
        print(f"[INFO] Downloading model {model_name}...")
        
        # First check if the model exists in the server list
        list_result = subprocess.run(
            ["lemonade-server-dev", "list"],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if list_result.returncode == 0:
            # Check if model exists in the list
            if model_name not in list_result.stdout:
                print(f"[ERROR] Model {model_name} not found in lemonade-server-dev list")
                print(f"[INFO] Available models can be seen with: lemonade-server-dev list")
                return False
        
        result = subprocess.run(
            ["lemonade-server-dev", "pull", model_name],
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout for downloads
        )
        
        if result.returncode == 0:
            print(f"[INFO] Successfully downloaded {model_name}")
            return True
        else:
            print(f"[ERROR] Failed to download {model_name}: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"[ERROR] Download timeout for {model_name}")
        return False
    except Exception as e:
        print(f"[ERROR] Failed to download {model_name}: {e}")
        return False

def test_lemonade_command(model_id="Llama-3.2-1B-Instruct-Hybrid"):
    '''
     (choose from 'serve', 'status', 'stop', 'list', 'pull', 'delete', 'run')
    serve        Start server
    status       Check if server is running
    stop         Stop the server
    list         List recommended models and their download status
    pull         Install an LLM
    delete       Delete an LLM
    run          Chat with specified model (starts server if needed)
    '''
    """Test different lemonade-server-dev command formats to find the right one."""
    test_prompt = "Hello, how are you?"
    
    print(f"[INFO] Testing lemonade-server-dev command formats with {model_id}")
    
    # First check what commands are available
    try:
        result = subprocess.run(["lemonade-server-dev", "--help"], capture_output=True, text=True, timeout=10)
        print(f"[DEBUG] Available commands: {result.stdout[:500]}")
    except Exception as e:
        print(f"[DEBUG] Could not get help: {e}")
    

    # Since 'run' starts a server, let's try other approaches
    print("\n[INFO] Testing if lemonade-server-dev run is for starting a server...")
    
    # Try with properly quoted prompt
    try:
        cmd = ["lemonade-server-dev", "run", model_id]
        print(f"[DEBUG] Trying: {' '.join(cmd)} with stdin")
        result = subprocess.run(cmd, input=f'"{test_prompt}"', capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print(f"[SUCCESS] Quoted stdin worked: {result.stdout[:200]}")
            return "quoted_stdin"
        else:
            print(f"[DEBUG] Quoted stdin failed: {result.stderr[:200]}")
    except Exception as e:
        print(f"[DEBUG] Quoted stdin error: {e}")
    
    # Try server approach - start server and make HTTP request
    print("\n[INFO] Testing server approach...")
    try:
        # This would start a server - we'd need to make HTTP requests to it
        print(f"[INFO] lemonade-server-dev run {model_id} appears to start a server")
        print(f"[INFO] You might need to:")
        print(f"[INFO] 1. Start server: lemonade-server-dev run {model_id}")
        print(f"[INFO] 2. Make HTTP requests to localhost")
        return "server_mode"
    except Exception as e:
        print(f"[DEBUG] Server test error: {e}")
    
    return None

def run_model_simple(model_id, prompt, max_tokens=2000):
    """Simple fallback approach - try different CLI methods."""
    try:
        print(f"[INFO] Trying simple CLI approaches for {model_id}...")
        
        # Method 1: Try stdin with quoted prompt
        try:
            result = subprocess.run(
                ["lemonade-server-dev", "run", model_id],
                input=f'"{prompt}"',
                capture_output=True,
                text=True,
                timeout=60
            )
            if result.returncode == 0 and result.stdout.strip():
                print(f"[SUCCESS] Method 1 (quoted stdin) worked")
                return result.stdout.strip()
        except Exception as e:
            print(f"[DEBUG] Method 1 failed: {e}")
        
        # Method 2: Try with echo and pipe
        try:
            echo_process = subprocess.Popen(["echo", prompt], stdout=subprocess.PIPE, text=True)
            result = subprocess.run(
                ["lemonade-server-dev", "run", model_id],
                stdin=echo_process.stdout,
                capture_output=True,
                text=True,
                timeout=60
            )
            echo_process.stdout.close()
            if result.returncode == 0 and result.stdout.strip():
                print(f"[SUCCESS] Method 2 (echo pipe) worked")
                return result.stdout.strip()
        except Exception as e:
            print(f"[DEBUG] Method 2 failed: {e}")
        
        # Method 3: Check if there are other lemonade commands
        try:
            # Try 'lemonade' instead of 'lemonade-server-dev'
            result = subprocess.run(
                ["lemonade", "-i", model_id, "oga-load", "--device", "hybrid", "llm-prompt", "-p", prompt],
                capture_output=True,
                text=True,
                timeout=60
            )
            if result.returncode == 0 and result.stdout.strip():
                print(f"[SUCCESS] Method 3 (lemonade CLI) worked")
                return result.stdout.strip()
        except Exception as e:
            print(f"[DEBUG] Method 3 failed: {e}")
        
        return None
        
    except Exception as e:
        print(f"[ERROR] All simple methods failed: {e}")
        return None

def run_model(model_id, prompt, max_tokens=2000, device="hybrid", hf_token=None, hf_username=None):
    """Runs the selected model via lemonade-server-dev."""
    try:
        print(f"[INFO] Running inference with {model_id}...")
        
        # Check if model is downloaded, download if not
        if not check_model_downloaded(model_id):
            print(f"[INFO] Model {model_id} not downloaded. Downloading...")
            if not download_model(model_id):
                print(f"[ERROR] Could not download {model_id}")
                return None
        
        # First try simple CLI approaches
        simple_result = run_model_simple(model_id, prompt, max_tokens)
        if simple_result:
            return simple_result
        
        # If simple approaches fail, try server approach
        print(f"[INFO] Simple methods failed, trying server approach...")
        
        if not REQUESTS_AVAILABLE:
            print(f"[ERROR] requests library not available for server approach")
            print(f"[INFO] Install with: pip install requests")
            return None
        
        # Try to start server in background
        server_port = 8000
        server_url = f"http://localhost:{server_port}"
        
        print(f"[INFO] Attempting to start lemonade server for {model_id}...")
        
        # Start server process
        server_process = subprocess.Popen(
            ["lemonade-server-dev", "run", model_id, "--port", str(server_port), "--host", "localhost"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        # Wait a moment for server to start
        time.sleep(5)
        
        try:
            # Check if server is running
            response = requests.get(f"{server_url}/health", timeout=5)
            if response.status_code == 200:
                print(f"[INFO] Server started successfully")
                
                # Try to make inference request
                # Common API endpoints to try
                endpoints_to_try = [
                    "/v1/completions",
                    "/completions", 
                    "/generate",
                    "/inference",
                    "/chat/completions"
                ]
                
                for endpoint in endpoints_to_try:
                    try:
                        print(f"[DEBUG] Trying endpoint: {endpoint}")
                        
                        # Try OpenAI-style API
                        if "completions" in endpoint:
                            payload = {
                                "model": model_id,
                                "prompt": prompt,
                                "max_tokens": max_tokens,
                                "temperature": 0.7
                            }
                        else:
                            # Try generic payload
                            payload = {
                                "input": prompt,
                                "max_tokens": max_tokens
                            }
                        
                        response = requests.post(f"{server_url}{endpoint}", json=payload, timeout=60)
                        
                        if response.status_code == 200:
                            result = response.json()
                            print(f"[SUCCESS] Got response from {endpoint}")
                            
                            # Extract text from various possible response formats
                            if "choices" in result and len(result["choices"]) > 0:
                                return result["choices"][0].get("text", str(result))
                            elif "output" in result:
                                return result["output"]
                            elif "text" in result:
                                return result["text"]
                            else:
                                return str(result)
                        else:
                            print(f"[DEBUG] {endpoint} returned {response.status_code}: {response.text[:200]}")
                            
                    except Exception as e:
                        print(f"[DEBUG] {endpoint} failed: {e}")
                        continue
                
                print(f"[ERROR] No working API endpoint found")
                return None
                
            else:
                print(f"[ERROR] Server health check failed: {response.status_code}")
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Could not connect to server: {e}")
            return None
            
        finally:
            # Clean up server process
            try:
                server_process.terminate()
                server_process.wait(timeout=5)
            except:
                server_process.kill()
            
    except Exception as e:
        print(f"[ERROR] Failed to run model {model_id}: {e}")
        return None

class LemonadePromptGeneratorBase:
    """Base class for prompt generation using Lemonade package."""
    
    def __init__(self, prompts_dir="./prompts", script_prompts_dir="./script_prompts"):
        self.prompts_dir = prompts_dir
        self.script_prompts_dir = script_prompts_dir
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.timestamp = datetime.now().strftime("%I%p").lower()  # e.g., "8am", "2pm"
        self.used_models = {}  # Track which models were used for what
        self.prompt_input = self.get_prompt_input_for_today()
        self.topic = self.prompt_input.get("topic", "an unspecified topic")
        self.minutes = self.prompt_input.get("minutes", 15)
        self.word_count = self.prompt_input.get("word_count", self.minutes * 150)
        self.medium = self.prompt_input.get("medium", "YouTube")
        
        self.ideas_system_message = """
        You are a professional scriptwriter. When prompted for script ideas, respond ONLY with a JSON object in this format:
        {
          "ideas": [
            {
              "title": "AI and Climate Change",
              "description": "How machine learning is helping scientists predict and combat climate change."
            }
          ]
        }
        Each title must be SEO-optimized. Each description must be 1-2 sentences. Never produce more than 1 idea. 
        Do not include any preamble, postamble, or AI disclaimers in any responses under any circumstances. Do not include comments or extra text in the JSON.
        """
        
        self.ideas_prompt = f"3 Unique ideas for {self.minutes}-minute {self.medium} videos on {self.topic}."
        
        self.script_system_message = (
            f"You are a professional scriptwriter.\n"
            "When prompted for a script, output ONLY valid JSON in this exact format:\n"
            "{\n"
            '  "script": "SCRIPT CONTENT HERE"\n'
            "}\n"
            "Do not include any extra text, explanations, comments, or disclaimers.\n"
            "STYLE RULES:\n"
            "1. Vary sentence structure and length for rhythm - mix short, medium, and long sentences.\n"
            "2. Use bold, striking statements to spark interest throughout.\n"
            "3. NEVER USE generic openers like \"Welcome to...\" or \"Today we are going to talk about...\" anywhere in the script.\n"
            "4. NEVER USE generic closings like \"In conclusion\" or \"To summarize\".\n"
            "5. NEVER use parenthetical phrases.\n"
            "6. NEVER use contractions (e.g., use \"I am\" instead of \"I'm\").\n"
            f"7. Write in a confident, engaging tone that is suitable for {self.medium}.\n"
            "8. Do NOT use phrases like \"In this video\" or \"In this article\" or \"Welcome to\" at all in any place in the script.\n"
            "9. Label legends as a synonym of 'apocryphal' and ALWAYS include one sourced counterexample. Do not present unsourced anecdotes as fact.\n"
            "10. NEVER begin sentences with: Imagine, Picture, Envision, Now, Step into, Enter, Glance, Behold, Journey, Tapestry, Realm, Waltz, or Welcome to. Instead begin with facts when appropriate for the topic.\n"
            "11. Use at least 3 dates and 5 proper nouns per 1000 words."
            "12. Use at least 3 concrete quantities or measurements per 500 words when appropriate for the topic.\n"
            "13. Use at least 3 statistics, numbers, measurements, or concrete details per 500 words when appropriate for the topic.\n"
            "14. Use standalone sentences to mark cut-scenes and insert descriptions of scenes that is not narration depicting the topic where appropriate for video creation later.\n"
            "15. NEVER use em dashes or any kind of dashes. Those count as sentence interrupters, which are forbidden. Rewrite the sentence into multiple sentences if necessary to avoid em dashes. \n"
            "16. If you are presenting a historical or factual topic, never include unverified information and only speak to facts. If you present unverified information, always preced it with, 'Although unverified, I though it would be interesting to mention that ...' or some human-sounding variation for variety between scripts. Avoid bold lines in favor of striking, attention-grabbing facts."
            "17. The phrase Welcome to is forbidden in the script. Do not use it at all.\n"
            "HOOK REQUIREMENT:\n"
            "Begin with an original, attention-grabbing opener.\n"
            "Possible openers include: relevant quote, question, surprising fact, personal story, hypothetical scenario, bold claim, joke, metaphor, call to action, vivid imagery.\n"
            "Use a mix of these elements at the start and every ~5 minutes, when appropriate for the topic.\n"
            "ALWAYS include this call to action at the end of each script: 'Like, subscribe, or comment if you liked this video.' \n"
            "LENGTH:\n"
            f"Approximately {self.word_count} words, suitable for a {self.minutes}-minute video on/for {self.medium}."
        )

        self.script_prompt = (
            "Write a script."
            "Title: {0}\n"
            "Description: {1}\n"
            f"The script should be suitable for a {self.minutes}-minute video ({self.word_count} words)."
        )

        self.conversation_history = []
        
        os.makedirs("./output/ideas", exist_ok=True)
        os.makedirs("./output/scripts", exist_ok=True)
        os.makedirs(f"{self.script_prompts_dir}/messages", exist_ok=True)

    def get_prompt_input_for_today(self):
        folder = os.path.join(self.prompts_dir, self.today)
        prompt_input = {
            "topic": None,
            "minutes": 15,
            "word_count": 2250,
            "medium": "YouTube"
        }
        if os.path.isdir(folder):
            for filename in os.listdir(folder):
                if filename.endswith(".json"):
                    file_path = os.path.join(folder, filename)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            prompt_input.update({k: v for k, v in data.items() if k in prompt_input})
                    except (json.JSONDecodeError, OSError) as e:
                        print(f"[ERROR] Error reading {file_path}: {e}")
        return prompt_input

    def save_output(self, data, filename):
        """Save output to JSON file."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Successfully saved output to {filename}")

    def parse_response(self, match, wrapper_key):
        """Parse response from model output."""
        if isinstance(match, list):
            if len(match) > 1:
                data = json.loads(str(match[-1]))
                print("Loaded Json successfully")
            elif len(match) == 1:     
                data = json.loads(str({wrapper_key: match}))  
        elif isinstance(match, dict):
            data = str(match)
        elif isinstance(match, str):
            data = json.loads(match)
        else:
            data = str({wrapper_key: match})
        return data

    def format_input(self, prompt, system_message):
        """Format input for the model."""
        formatted_input = system_message + "\n" + prompt
        self.conversation_history.append({'prompt': formatted_input})
        return formatted_input

    def generate_script_prompts(self, ideas, model_used=None):
        """Generate script prompts from ideas."""
        script_prompts = []
        if isinstance(ideas, dict) and "ideas" in ideas:
            ideas_list = ideas["ideas"]
        else:
            ideas_list = ideas
            
        for idea in ideas_list:
            script_prompts.append(self.script_prompt.format(idea["title"], idea["description"]))
        
        # Use the enhanced save_output method
        filename = self.save_output(
            {"script_prompts": script_prompts}, 
            f"{self.script_prompts_dir}/script_prompts_{self.today}.json",
            model_used,  # Pass as positional argument
            "script_prompts"  # Pass as positional argument
        )
        return script_prompts

    def execute_workflow(self):
        """Template method defining the generation workflow."""
        try:
            print("1. Format ideas prompt")
            ideas_prompt = self.format_input(self.ideas_prompt, self.ideas_system_message)
        
            print("2. Generate ideas from formatted prompt")
            ideas_response = self.generate_ideas(ideas_prompt)
        
            print("3. Create script prompts from ideas")
            ideas_model = self.used_models.get("ideas", "Unknown")
            script_prompts = self.generate_script_prompts(ideas_response, model_used=ideas_model)

            print("4. Generate scripts")
            scripts = self.generate_scripts(script_prompts)
        
            print("5. Save script outputs")
            scripts_model = self.used_models.get("scripts", "Unknown")
            final_summary = {
                "scripts": scripts, 
                "models_used_summary": self.used_models,
                "generation_summary": {
                    "timestamp": self.timestamp,
                    "topic": self.topic,
                    "total_scripts": len(scripts),
                    "successful_scripts": len([s for s in scripts if not s.startswith("Error")])
                }
            }
            
            summary_filename = self.save_output(
                final_summary, 
                f"output/scripts/script_output_{self.today}.json",
                f"Summary_{scripts_model}",  # positional
                "workflow_summary"           # positional
            )
    
            print(f"[INFO] Workflow completed successfully.")
            print(f"[INFO] Models used: {self.used_models}")
            return {
                "ideas_prompt": ideas_prompt, 
                "ideas_response": ideas_response, 
                "script_prompts": script_prompts, 
                "scripts": scripts,
                "models_used": self.used_models,
                "files_created": [summary_filename]
            }

        except Exception as e:
            sys.stderr.write(f"[ERROR] Workflow execution failed: {e}\n")
            import traceback
            traceback.print_exc()
            return {"error": str(e)}


class LemonadePromptGenerator(LemonadePromptGeneratorBase):
    """Generates prompts and scripts using Lemonade package with intelligent model selection."""
    
    def __init__(self, device_preference="hybrid", max_length=2000, config_path="./config/lemonade_models.json", **kwargs):
        super().__init__(**kwargs)
        self.device_preference = device_preference
        self.max_length = max_length
        self.config_manager = ModelConfigManager(config_path)
        
        print(f"[INFO] Initializing Lemonade prompt generator")
        print(f"[INFO] Device preference: {device_preference}")
        print(f"[INFO] Max length: {max_length}")
        print(f"[INFO] Config file: {config_path}")
        
        self.config_manager.list_available_models()
        
        # Test lemonade-server-dev availability
        try:
            result = subprocess.run(
                ["lemonade-server-dev", "list"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            if result.returncode == 0:
                print("[INFO] lemonade-server-dev is available")
            else:
                print("[WARNING] lemonade-server-dev may not be properly configured")
        except Exception as e:
            print(f"[ERROR] Cannot access lemonade-server-dev: {e}")
            print("[INFO] Make sure lemonade-server-dev is properly installed and in PATH")

    def run_inference(self, prompt, task_type="narration", max_tokens=None):
        """Run inference using lemonade-server-dev with intelligent model selection."""
        if max_tokens is None:
            max_tokens = self.max_length
            
        model_id = self.config_manager.select_model(
            task_type=task_type, 
            output_length=max_tokens,
            device_preference=self.device_preference
        )
        
        # Track which model is being used for this task
        self.used_models[task_type] = model_id
        
        response = run_model(model_id, prompt, max_tokens, self.device_preference)
        
        if response:
            print(f"[INFO] Successfully generated response")
        else:
            print(f"[ERROR] Failed to generate response")
            
        return response, model_id

    def parse_json_from_response(self, response):
        """Parse JSON from model response."""
        match = re.findall(r'\{[^{}]*"ideas"[^{}]*\[[^\]]*\][^{}]*\}', response, re.DOTALL)
        if match:
            print(f"Found successful JSON match: {match}")
            return match
        return None

    def generate_ideas(self, full_prompt):
        """Generate ideas using Lemonade model."""
        print("[INFO] Generating ideas...")
        
        ideas_response, model_used = self.run_inference(full_prompt, task_type="ideas", max_tokens=500)
        
        if not ideas_response:
            print("[ERROR] No response from Lemonade model")
            return {"ideas": []}
        
        print("[DEBUG] Raw model output:", ideas_response)
        
        parsed_json = self.parse_json_from_response(ideas_response)
        
        if parsed_json:
            ideas_json = self.parse_response(parsed_json, wrapper_key='ideas')
        else:
            ideas_json = {"ideas": [{"title": "Generated Topic", "description": "Auto-generated description"}]}
        
        # Use positional arguments to avoid keyword argument issues
        filename = self.save_output(
            ideas_json, 
            f"./output/ideas/idea_output_{self.today}.json",
            model_used,  # positional
            "ideas"      # positional
        )
        return ideas_json

    def generate_scripts(self, script_prompts):
        """Generate scripts using Lemonade model."""
        print("[INFO] Generating scripts...")
        output = []
        models_used = []
        
        for i, script_prompt in enumerate(script_prompts):
            print(f"[INFO] Generating script {i+1}/{len(script_prompts)}")
            
            script_input = self.script_system_message + "\n" + script_prompt
            script_response, model_used = self.run_inference(script_input, task_type="scripts", max_tokens=4000)
            
            if script_response:
                print(f"[DEBUG] Script {i+1} generated successfully")
                output.append(script_response)
                models_used.append(model_used)
            else:
                sys.stderr.write(f"[ERROR] No script content returned for prompt: {script_prompt}\n")
                output.append(f"Error generating script for: {script_prompt}")
                models_used.append("Error")
        
        # Use the first successful model for the filename, or a summary
        primary_model = models_used[0] if models_used and models_used[0] != "Error" else "MultipleModels"
        
        # Use positional arguments
        filename = self.save_output(
            {"scripts": output, "models_used": models_used}, 
            f"output/scripts/script_output_{self.today}.json",
            primary_model,  # positional
            "scripts"       # positional
        )
        return output


def main():
    """Main function to run the Lemonade prompt generator."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Lemonade Prompt Generator with lemonade-server-dev")
    parser.add_argument("--device", "-d", default="hybrid", 
                       choices=["npu", "hybrid", "cpu", "gguf"],
                       help="Preferred device type (default: hybrid)")
    parser.add_argument("--config", "-c", default="./config/lemonade_models.json",
                       help="Path to model configuration file")
    parser.add_argument("--list-models", "-l", action="store_true",
                       help="List available model shortcuts and download status")
    parser.add_argument("--max-length", "-m", type=int, default=2000,
                       help="Maximum token length for generation")
    parser.add_argument("--download", help="Download a specific model by name")
    parser.add_argument("--list-server", action="store_true",
                       help="Show lemonade-server-dev model list")
    parser.add_argument("--test-command", action="store_true",
                       help="Test lemonade-server-dev command formats")
    
    args = parser.parse_args()
    
    print(f"[INFO] Starting Lemonade Prompt Generator")
    print(f"[INFO] Device preference: {args.device}")
    print(f"[INFO] Config file: {args.config}")
    
    config_manager = ModelConfigManager(args.config)
    
    if args.test_command:
        test_lemonade_command()
        return
    
    if args.list_server:
        print("\n=== lemonade-server-dev model list ===")
        try:
            result = subprocess.run(["lemonade-server-dev", "list"], timeout=10)
        except Exception as e:
            print(f"[ERROR] Could not run lemonade-server-dev list: {e}")
        return
    
    if args.list_models:
        config_manager.list_available_models()
        return
    
    if args.download:
        print(f"[INFO] Downloading model: {args.download}")
        if download_model(args.download):
            print(f"[SUCCESS] Model {args.download} downloaded successfully")
        else:
            print(f"[ERROR] Failed to download model {args.download}")
        return
    
    try:
        generator = LemonadePromptGenerator(
            device_preference=args.device,
            max_length=args.max_length,
            config_path=args.config
        )
        
        results = generator.execute_workflow()
        
        if "error" not in results:
            print("\n[SUCCESS] Lemonade workflow completed successfully!")
            print(f"Generated {len(results.get('scripts', []))} scripts")
        else:
            print(f"\n[ERROR] Workflow failed: {results['error']}")
            
    except Exception as e:
        print(f"[ERROR] Failed to run Lemonade generator: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()